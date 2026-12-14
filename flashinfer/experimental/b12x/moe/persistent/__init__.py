# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SM120/SM121 CuTe DSL persistent W4A8 FFN/layer and TrellisMX layer megakernels.

Provides a ``PreparationSession`` ``Plan`` surface (``PersistentQuery``,
``PersistentConfig``, ``plan``, ``bind``, ``run``, and compiler-visible custom
ops) enforcing AOT/rank-invariant compilation alongside direct low-level
``compile_*`` / ``launch_*`` entry points for:
  - W4A8 persistent FFN (``w4a8_ffn``)
  - W4A8 full-tail / FFN-only persistent layer (``w4a8_layer``)
  - TrellisMX Pre-FFN and Post-FFN persistent layers (``trellismx_pre_ffn``,
    ``trellismx_post_ffn``) with Push-v2 PCIe collectives.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

# Lazy re-exports in api.py dispatch across these kernel modules.
__b12x_source_dependencies__ = (
    ".._shared.kernels.trellismx_persistent_layer",
    ".._shared.kernels.w4a8_persistent_ffn",
    ".._shared.kernels.w4a8_persistent_layer",
)

META = OpMeta(
    name="persistent",
    group="moe",
    api_style="planned",
    entry_points=(
        # PreparationSession Plan surface
        "Binding",
        "PERSISTENT_KINDS",
        "PersistentConfig",
        "PersistentQuery",
        "Plan",
        "bind",
        "clear_caches",
        "describe_p8_persistent_contract",
        "inbox_nbytes_for_query",
        "is_supported",
        "plan",
        "prepared_trellismx_ffn_out",
        "prepared_w4a8_ffn_out",
        "run",
        "supports",
        "workspace_nbytes_for_query",
        # W4A8 persistent FFN megakernel
        "PERSISTENT_FFN_HIDDEN",
        "PERSISTENT_FFN_MAX_ROWS",
        "PERSISTENT_FFN_SUPPORTED_INTERS",
        "resolve_regime_max_rows",
        "compile_w4a8_persistent_ffn",
        "launch_w4a8_persistent_ffn",
        "persistent_ffn_workspace_nbytes",
        # W4A8 full-tail persistent layer megakernel
        "LAYER_HIDDEN",
        "LAYER_MAX_ROWS",
        "LAYER_ROPE_DIM",
        "LAYER_SUPPORTED_INTERS",
        "LAYER_SUPPORTED_OA",
        "PUSH_V2_SUPPORTED_WORLD_SIZES",
        "allocate_persistent_layer_inbox",
        "compile_w4a8_persistent_layer",
        "default_oa_for_intermediate",
        "launch_w4a8_persistent_layer",
        "pack_peer_ptrs_tensor",
        "persistent_layer_inbox_nbytes",
        "persistent_layer_workspace_nbytes",
        "resolve_layer_max_rows",
        # TrellisMX Pre/Post-FFN persistent layer megakernels
        "TRELLISMX_SUPPORTED_INTERS",
        "TRELLISMX_SUPPORTED_OA",
        "TRELLISMX_SUPPORTED_WORLD_SIZES",
        "compile_trellismx_pre_ffn",
        "compile_trellismx_post_ffn",
        "default_trellismx_oa_for_intermediate",
        "launch_trellismx_pre_ffn",
        "launch_trellismx_post_ffn",
        "trellismx_persistent_layer_workspace_nbytes",
    ),
    dtypes=("bf16", "mxfp4", "mxfp8", "trellismx"),
    recipes=(
        "w4a8_mx",
        "trellismx_p8",
    ),
    provenance=Provenance(
        repo="https://github.com/local-inference-lab/flashinfer",
        commit="7ce043256d7fa1db9db1f01ef3fab66441af798a",
        paths=(
            "flashinfer/experimental/b12x/moe/persistent.py",
            "flashinfer/experimental/b12x/moe/_shared/kernels/w4a8_persistent_ffn.py",
            "flashinfer/experimental/b12x/moe/_shared/kernels/w4a8_persistent_layer.py",
            "flashinfer/experimental/b12x/moe/_shared/kernels/trellismx_persistent_layer.py",
        ),
    ),
    test_path="tests/experimental/b12x/moe/test_persistent_plan.py",
    since="1.5.0",
    notes=(
        "SM120/SM121 CuTe-DSL persistent W4A8 FFN/layer and TrellisMX Pre/Post-FFN "
        "megakernels with Push-v2 collectives and PreparationSession Plan support."
    ),
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        LAYER_HIDDEN,
        LAYER_MAX_ROWS,
        LAYER_ROPE_DIM,
        LAYER_SUPPORTED_INTERS,
        LAYER_SUPPORTED_OA,
        PERSISTENT_FFN_HIDDEN,
        PERSISTENT_FFN_MAX_ROWS,
        PERSISTENT_FFN_SUPPORTED_INTERS,
        PERSISTENT_KINDS,
        PUSH_V2_SUPPORTED_WORLD_SIZES,
        TRELLISMX_SUPPORTED_INTERS,
        TRELLISMX_SUPPORTED_OA,
        TRELLISMX_SUPPORTED_WORLD_SIZES,
        Binding,
        PersistentConfig,
        PersistentQuery,
        Plan,
        allocate_persistent_layer_inbox,
        bind,
        clear_caches,
        compile_trellismx_post_ffn,
        compile_trellismx_pre_ffn,
        compile_w4a8_persistent_ffn,
        compile_w4a8_persistent_layer,
        default_oa_for_intermediate,
        default_trellismx_oa_for_intermediate,
        describe_p8_persistent_contract,
        inbox_nbytes_for_query,
        is_supported,
        launch_trellismx_post_ffn,
        launch_trellismx_pre_ffn,
        launch_w4a8_persistent_ffn,
        launch_w4a8_persistent_layer,
        pack_peer_ptrs_tensor,
        persistent_ffn_workspace_nbytes,
        persistent_layer_inbox_nbytes,
        persistent_layer_workspace_nbytes,
        plan,
        prepared_trellismx_ffn_out,
        prepared_w4a8_ffn_out,
        resolve_layer_max_rows,
        resolve_regime_max_rows,
        run,
        supports,
        trellismx_persistent_layer_workspace_nbytes,
        workspace_nbytes_for_query,
    )

install_lazy_api(globals(), META)
