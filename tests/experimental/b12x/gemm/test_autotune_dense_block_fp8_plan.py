from __future__ import annotations

import torch

from b12x.gemm import block_fp8_linear as bfl
from b12x.preparation import DeviceIdentity


def test_block_fp8_preparation_contract_retains_real_compile_knobs() -> None:
    declaration = bfl.plan(
        bfl.Caps(
            device="cpu",
            max_tokens=8,
            in_features=128,
            out_features=256,
            output_dtype=torch.bfloat16,
        )
    )
    knobs = tuple(knob.name for knob in declaration.contract.knobs)
    assert knobs[:4] == ("backend", "tile_m", "tile_n", "tile_k")
    device = DeviceIdentity("nvidia", (12, 0), 148, "synthetic SM120")
    candidates = tuple(declaration.contract.choices(declaration.query, device))
    assert {(config.tile_m, config.tile_n) for _, config in candidates} == {
        (32, 64),
        (32, 128),
        (64, 64),
        (64, 128),
        (128, 128),
    }
