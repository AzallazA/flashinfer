"""Static AST lint: guard UnifiedPrefillMGKernel IO empty-mbarrier waits to active producer warps.

In ``UnifiedPrefillMGKernel`` (``prefill_mg.py``), empty mbarriers
(``swa_empty_bar``, ``idx_empty_bar``, and GLM-Next's ``mbar_base + n_buf``)
are released by math warps as each tile is consumed, while only the active
producer IO warps arrive on the paired full mbarriers:

  - ``use_swa32_pipe`` SWA32 gather (``io_issue_gather_dsv41_swa32``) runs only
    on a single IO warp (``io_lane < Int32(32)``, ``swa_full_arrive_count = 1``).
  - DSV4.1 64-row SWA/Indexed gathers and GLM-Next gathers run on
    ``io_lane < Int32(active_lanes)`` (``min(bi, io_threads)`` = 64 lanes,
    2 warps).

If an idle IO warp (e.g. ``io_lane >= 32`` in ``use_swa32_pipe``, or
``io_lane >= 64`` when ``blk320=False`` / GLM-Next) executes
``cute.arch.mbarrier_wait`` on an empty mbarrier without participating in the
paired full-mbarrier arrival, math warps can consume 4+ tiles, wrap the
1-bit empty-mbarrier parity (``0 -> 1 -> 0``), and exit before the delayed
idle warp polls ``phase=0`` — leaving that warp permanently wedged in
``SYNCS.PHASECHK`` while the rest of the CTA has exited.

Similarly, in the ``use_swa32_pipe`` + ``has_extra`` handoff
(``num_extra_tiles > 1``), an Indexed IO warp that did not execute the SWA32
loop cannot poll ``swa_empty_bar`` directly (it could observe ``phase=0``
early on a ``phase=1`` wait and overwrite live SWA32 SMEM, or miss a wrap).
Only ``io_lane < Int32(32)`` may wait on ``swa_empty_bar``, followed by a
``cute.arch.barrier(barrier_id=1, ...)`` synchronizing active Indexed IO warps
before refilling Indexed slots ``0..1``.
"""

from __future__ import annotations

import ast
from pathlib import Path

from ._ast_helpers import call_attr_name as _call_attr_name, const_int as _const_int

REPO = Path(__file__).resolve().parents[4]
PREFILL_MG_REL = Path(
    "flashinfer/experimental/b12x/attention/_shared/mla/prefill_mg.py"
)


def _is_io_branch_test(test: ast.AST) -> bool:
    return isinstance(test, ast.Name) and test.id == "is_io"


def _is_const_expr_name(test: ast.AST, name: str) -> bool:
    if isinstance(test, ast.Name) and test.id == name:
        return True
    if (
        isinstance(test, ast.Call)
        and _call_attr_name(test) == "const_expr"
        and len(test.args) == 1
        and isinstance(test.args[0], ast.Name)
        and test.args[0].id == name
    ):
        return True
    return False


def _extract_int_bound(node: ast.AST) -> int | None:
    """Return literal int bound for ``32`` or ``Int32(32)``, else None."""
    val = _const_int(node)
    if val is not None:
        return val
    if (
        isinstance(node, ast.Call)
        and _call_attr_name(node) == "Int32"
        and len(node.args) == 1
    ):
        return _const_int(node.args[0])
    return None


def _io_lane_lt_bounds(test: ast.AST) -> list[tuple[str, int | None]]:
    """Extract all ``io_lane < <rhs>`` conjuncts from an ``if`` condition.

    Returns a list of ``(unparsed_rhs, literal_int_or_None)`` tuples for
    conjunctive (``and``) terms of the form ``io_lane < rhs``.
    """
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        out: list[tuple[str, int | None]] = []
        for v in test.values:
            out.extend(_io_lane_lt_bounds(v))
        return out
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Lt)
        and isinstance(test.left, ast.Name)
        and test.left.id == "io_lane"
    ):
        rhs = test.comparators[0]
        return [(ast.unparse(rhs), _extract_int_bound(rhs))]
    return []


_FORBIDDEN_WIDE_IO_BOUNDS = frozenset({"self.io_threads", "_PREFILL_IO_THREADS"})
_FORBIDDEN_SWA32_BARRIER_THREADS = frozenset(
    {"self.io_barrier_threads", "self.block_threads"}
)


def _is_io_only_barrier_id_1_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or _call_attr_name(node) != "barrier":
        return False
    has_bar_1 = False
    num_threads_node: ast.AST | None = None
    for kw in node.keywords:
        if kw.arg == "barrier_id" and _const_int(kw.value) == 1:
            has_bar_1 = True
        elif kw.arg == "number_of_threads":
            num_threads_node = kw.value
    if not has_bar_1 and node.args and _const_int(node.args[0]) == 1:
        has_bar_1 = True
    if not has_bar_1 or num_threads_node is None:
        return False
    if ast.unparse(num_threads_node) in _FORBIDDEN_SWA32_BARRIER_THREADS:
        return False
    bound = _extract_int_bound(num_threads_node)
    if bound is not None and bound > 64:
        return False
    return True


def _is_num_extra_gt_1(test: ast.AST) -> bool:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_is_num_extra_gt_1(v) for v in test.values)
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Gt)
        and isinstance(test.left, ast.Name)
        and test.left.id == "num_extra_tiles"
    ):
        return _extract_int_bound(test.comparators[0]) == 1
    return False


def scan_prefill_mg_io_mbarrier_guards(
    source: str, filename: str = "<string>"
) -> tuple[list[str], int]:
    """Scan ``UnifiedPrefillMGKernel._body`` IO branch for unguarded ``mbarrier_wait`` calls.

    Returns ``(violations, wait_count)``.
    """
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    target_cls: ast.ClassDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "UnifiedPrefillMGKernel":
            target_cls = node
            break
    if target_cls is None:
        return [f"{filename}: missing class UnifiedPrefillMGKernel"], 0

    body_fn: ast.FunctionDef | None = None
    for node in target_cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_body":
            body_fn = node
            break
    if body_fn is None:
        return [f"{filename}: missing UnifiedPrefillMGKernel._body"], 0

    io_if: ast.If | None = None
    for stmt in body_fn.body:
        if isinstance(stmt, ast.If) and _is_io_branch_test(stmt.test):
            io_if = stmt
            break
    if io_if is None:
        return [f"{filename}: missing `if is_io:` branch in _body"], 0

    wait_count = 0
    saw_swa32_has_extra_handoff = False

    def _walk_stmts(
        stmts: list[ast.stmt],
        *,
        lane_guards: tuple[tuple[str, int | None], ...],
        in_swa32: bool,
        in_has_extra: bool,
    ) -> None:
        nonlocal wait_count, saw_swa32_has_extra_handoff
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                extra_guards = tuple(_io_lane_lt_bounds(stmt.test))
                child_guards = lane_guards + extra_guards
                child_swa32 = in_swa32 or _is_const_expr_name(
                    stmt.test, "use_swa32_pipe"
                )
                child_has_extra = in_has_extra or _is_const_expr_name(
                    stmt.test, "has_extra"
                )

                # Check the use_swa32_pipe + has_extra + num_extra_tiles > 1 handoff:
                # must wait on swa_empty_bar under io_lane < 32 and follow with
                # barrier(barrier_id=1, ...) to synchronize active Indexed IO warps.
                if (
                    child_swa32
                    and child_has_extra
                    and _is_num_extra_gt_1(stmt.test)
                ):
                    saw_swa32_has_extra_handoff = True
                    wait_stmt_idx: int | None = None
                    bar1_stmt_idx: int | None = None
                    for idx, sub_stmt in enumerate(stmt.body):
                        for sub in ast.walk(sub_stmt):
                            if (
                                isinstance(sub, ast.Call)
                                and _call_attr_name(sub) == "mbarrier_wait"
                                and wait_stmt_idx is None
                            ):
                                wait_stmt_idx = idx
                            elif (
                                _is_io_only_barrier_id_1_call(sub)
                                and bar1_stmt_idx is None
                            ):
                                bar1_stmt_idx = idx
                    if wait_stmt_idx is not None and (
                        bar1_stmt_idx is None or not (wait_stmt_idx < bar1_stmt_idx)
                    ):
                        violations.append(
                            f"{filename}:{stmt.lineno}: use_swa32_pipe has_extra "
                            "num_extra_tiles > 1 handoff must follow its io_lane < 32 "
                            "swa_empty_bar wait with cute.arch.barrier(barrier_id=1, ...)"
                        )

                _walk_stmts(
                    stmt.body,
                    lane_guards=child_guards,
                    in_swa32=child_swa32,
                    in_has_extra=child_has_extra,
                )
                # Else / elif does NOT inherit the positive test's guards or flags.
                _walk_stmts(
                    stmt.orelse,
                    lane_guards=lane_guards,
                    in_swa32=in_swa32,
                    in_has_extra=in_has_extra,
                )
            elif isinstance(stmt, (ast.For, ast.While)):
                _walk_stmts(
                    stmt.body,
                    lane_guards=lane_guards,
                    in_swa32=in_swa32,
                    in_has_extra=in_has_extra,
                )
                _walk_stmts(
                    stmt.orelse,
                    lane_guards=lane_guards,
                    in_swa32=in_swa32,
                    in_has_extra=in_has_extra,
                )
            elif isinstance(stmt, ast.With):
                _walk_stmts(
                    stmt.body,
                    lane_guards=lane_guards,
                    in_swa32=in_swa32,
                    in_has_extra=in_has_extra,
                )
            else:
                for sub in ast.walk(stmt):
                    if (
                        isinstance(sub, ast.Call)
                        and _call_attr_name(sub) == "mbarrier_wait"
                    ):
                        wait_count += 1
                        if not lane_guards:
                            violations.append(
                                f"{filename}:{sub.lineno}: IO mbarrier_wait is not "
                                "nested inside an explicit `io_lane < ...` active-warp guard"
                            )
                        elif in_swa32:
                            has_warp0_guard = any(
                                bound == 32 for _, bound in lane_guards
                            )
                            if not has_warp0_guard:
                                guards_str = ", ".join(
                                    f"io_lane < {rhs}" for rhs, _ in lane_guards
                                )
                                violations.append(
                                    f"{filename}:{sub.lineno}: use_swa32_pipe IO "
                                    "mbarrier_wait must be guarded by `io_lane < Int32(32)` "
                                    f"(found: {guards_str})"
                                )
                        else:
                            has_narrow_guard = any(
                                (bound is not None and bound <= 64)
                                or (
                                    bound is None
                                    and not any(
                                        tok in rhs
                                        for tok in _FORBIDDEN_WIDE_IO_BOUNDS
                                    )
                                )
                                for rhs, bound in lane_guards
                            )
                            if not has_narrow_guard:
                                guards_str = ", ".join(
                                    f"io_lane < {rhs}" for rhs, _ in lane_guards
                                )
                                violations.append(
                                    f"{filename}:{sub.lineno}: IO mbarrier_wait guard "
                                    "is wider than the active producer warps "
                                    f"(found: {guards_str})"
                                )

    _walk_stmts(io_if.body, lane_guards=(), in_swa32=False, in_has_extra=False)
    if wait_count == 0:
        violations.append(
            f"{filename}: found 0 mbarrier_wait calls inside `if is_io:`"
        )
    if not saw_swa32_has_extra_handoff:
        violations.append(
            f"{filename}: missing expected use_swa32_pipe + has_extra handoff block"
        )
    return violations, wait_count


def test_prefill_mg_io_mbarrier_waits_are_active_warp_guarded() -> None:
    path = REPO / PREFILL_MG_REL
    violations, wait_count = scan_prefill_mg_io_mbarrier_guards(
        path.read_text(encoding="utf-8"), filename=PREFILL_MG_REL.as_posix()
    )
    assert not violations, (
        "UnifiedPrefillMGKernel IO empty-mbarrier waits must be restricted to "
        "active producer warps to prevent phase-wrap deadlocks:\n  "
        + "\n  ".join(violations)
    )
    # Guard against accidental vacuity if prefill_mg.py is refactored:
    # GLM-Next (1) + swa32 loop (1) + swa32 handoff (2) + 64-row SWA (2) + Indexed 3-stage (1) = 7.
    assert wait_count >= 7, f"expected >= 7 IO mbarrier_wait sites, found {wait_count}"


def test_scanner_rejects_idle_io_warp_mbarrier_wait_patterns() -> None:
    valid_src = """
class UnifiedPrefillMGKernel:
    def _body(self):
        if is_io:
            if cutlass.const_expr(is_glm_next_fp8):
                if io_lane < Int32(glm_active_lanes):
                    cute.arch.mbarrier_wait(empty_bar, phase=0)
            elif cutlass.const_expr(is_dsv41 and not dsv41_fp8_pv):
                if cutlass.const_expr(use_swa32_pipe):
                    if swa_sub_tiles > Int32(0):
                        if io_lane < Int32(32):
                            cute.arch.mbarrier_wait(swa_empty_bar, phase=0)
                        if cutlass.const_expr(has_extra):
                            if io_lane < Int32(dsv41_active_lanes) and num_extra_tiles > Int32(0):
                                if num_extra_tiles > Int32(1):
                                    if io_lane < Int32(32):
                                        cute.arch.mbarrier_wait(swa_empty_bar, phase=0)
                                    if cutlass.const_expr(dsv41_active_lanes > 32):
                                        cute.arch.barrier(barrier_id=1, number_of_threads=dsv41_active_lanes)
"""
    violations, count = scan_prefill_mg_io_mbarrier_guards(valid_src)
    assert not violations, violations
    assert count == 3

    # 1. Exact SM121 GB10 bug: io_active-only guard on use_swa32_pipe.
    bad_io_active = valid_src.replace(
        "if io_lane < Int32(32):", "if io_active:"
    )
    v1, _ = scan_prefill_mg_io_mbarrier_guards(bad_io_active)
    assert len(v1) >= 2

    # 2. Warp-9 bug under blk320=True: io_lane < Int32(64) on use_swa32_pipe.
    bad_warp9 = valid_src.replace(
        "if io_lane < Int32(32):", "if io_lane < Int32(64):"
    )
    v2, _ = scan_prefill_mg_io_mbarrier_guards(bad_warp9)
    assert len(v2) >= 2
    assert all("io_lane < Int32(32)" in msg for msg in v2)

    # 3. Missing barrier(barrier_id=1) in use_swa32_pipe has_extra handoff.
    bad_no_bar1 = valid_src.replace(
        "cute.arch.barrier(barrier_id=1, number_of_threads=dsv41_active_lanes)",
        "pass",
    )
    v3, _ = scan_prefill_mg_io_mbarrier_guards(bad_no_bar1)
    assert any("barrier(barrier_id=1" in msg for msg in v3)

    # 4. Unguarded GLM-Next mbarrier_wait.
    bad_glm = valid_src.replace(
        "if io_lane < Int32(glm_active_lanes):", "if loop_tiles > Int32(0):"
    )
    v4, _ = scan_prefill_mg_io_mbarrier_guards(bad_glm)
    assert any("active-warp guard" in msg for msg in v4)

    # 5. Overly wide IO bound (includes idle warps 10-11).
    bad_wide = valid_src.replace(
        "if io_lane < Int32(glm_active_lanes):", "if io_lane < Int32(128):"
    )
    v5, _ = scan_prefill_mg_io_mbarrier_guards(bad_wide)
    assert any("wider than the active producer warps" in msg for msg in v5)

    # 6. CTA-wide barrier(barrier_id=1, number_of_threads=self.io_barrier_threads)
    #    inside use_swa32_pipe has_extra handoff (would deadlock since math skips bar 1).
    bad_cta_bar1 = valid_src.replace(
        "number_of_threads=dsv41_active_lanes",
        "number_of_threads=self.io_barrier_threads",
    )
    v6, _ = scan_prefill_mg_io_mbarrier_guards(bad_cta_bar1)
    assert any("barrier(barrier_id=1" in msg for msg in v6)
