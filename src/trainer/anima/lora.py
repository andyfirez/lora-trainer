"""Anima LoRA targets and export in the original DiT key names (ComfyUI / Civitai layout).

Training runs on the diffusers module names; export renames them back to
``diffusion_model.blocks.N.<original name>.lora_A.weight`` / ``lora_B.weight``.
"""

from __future__ import annotations

import re

from torch import Tensor

# Full-matched by PEFT: self/cross attention, MLP and adaLN modulation of every block.
ANIMA_TRANSFORMER_TARGETS = (
    r"transformer_blocks\.\d+\."
    r"(attn[12]\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.0\.proj|ff\.net\.2|norm[123]\.linear_[12])"
)

_MODULE_NAMES = {
    "attn1.to_q": "self_attn.q_proj",
    "attn1.to_k": "self_attn.k_proj",
    "attn1.to_v": "self_attn.v_proj",
    "attn1.to_out.0": "self_attn.output_proj",
    "attn2.to_q": "cross_attn.q_proj",
    "attn2.to_k": "cross_attn.k_proj",
    "attn2.to_v": "cross_attn.v_proj",
    "attn2.to_out.0": "cross_attn.output_proj",
    "ff.net.0.proj": "mlp.layer1",
    "ff.net.2": "mlp.layer2",
    **{
        f"norm{index}.linear_{layer}": f"adaln_modulation_{name}.{layer}"
        for index, name in enumerate(("self_attn", "cross_attn", "mlp"), start=1)
        for layer in (1, 2)
    },
}

_DIFFUSERS_KEY = re.compile(
    r"transformer\.transformer_blocks\.(?P<block>\d+)\.(?P<module>.+)\.(?P<side>lora_[AB]\.weight)"
)


def to_comfy_keys(state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    """Rename ``export_flux_lora_state_dict`` output to Anima's original names."""
    renamed: dict[str, Tensor] = {}
    for key, value in state_dict.items():
        match = _DIFFUSERS_KEY.fullmatch(key)
        if match is None or match["module"] not in _MODULE_NAMES:
            raise ValueError(f"Unexpected Anima LoRA key: {key}")
        module = _MODULE_NAMES[match["module"]]
        renamed[f"diffusion_model.blocks.{match['block']}.{module}.{match['side']}"] = value
    return renamed
