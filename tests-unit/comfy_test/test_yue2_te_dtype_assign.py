"""Regression tests: YuE2 TE assign=True dtype normalization.

Upstream's YuE2 music-model support (b058ec65, v0.35-v0.37 cycle) added a new
text-encoder load path — YuE2TEModel.load_sd -> load_state_dict(assign=can_assign_sd)
(comfy/text_encoders/yue2.py) — which on DGX Spark unified memory is the
assign=True path (the fork sets can_assign_sd from should_assign_weights()). Like
every other encoder family's load_sd, it must pre-cast mixed checkpoint dtypes to
the constructed model dtype, or --bf16-text-enc is silently defeated and an fp32
checkpoint stays fp32 (2x TE residency + a per-op cast tax).
"""

import torch

import comfy.model_management  # noqa: F401 -- namespace pkg; import before monkeypatch
import comfy.memory_management  # noqa: F401 -- namespace pkg; import before monkeypatch
import comfy.ops
from comfy.text_encoders.yue2 import YuE2TEModel


class _StubYuE2TE(YuE2TEModel):
    """Subclasses the real TE so load_sd is the real method, but skips the
    full Llama2_ construction."""

    def __init__(self, dtype=torch.bfloat16, operations=comfy.ops.manual_cast):
        torch.nn.Module.__init__(self)
        self.model = torch.nn.Linear(4, 4, dtype=dtype)
        self.operations = operations


def _fp32_sd():
    return {
        "model.weight": torch.randn(4, 4, dtype=torch.float32),
        "model.bias": torch.randn(4, dtype=torch.float32),
    }


def test_load_sd_normalizes_mixed_dtype_to_model_dtype(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "UNIFIED_MEMORY", True)
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", False)

    model = _StubYuE2TE()
    model.can_assign_sd = True
    model.load_sd(_fp32_sd())

    assert model.model.weight.dtype == torch.bfloat16
    assert model.model.bias.dtype == torch.bfloat16


def test_quantized_ops_skip_normalization(monkeypatch):
    """mixed_precision_ops returns a manual_cast *subclass*; identity gate must skip it."""
    monkeypatch.setattr(comfy.model_management, "UNIFIED_MEMORY", True)
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", False)

    model = _StubYuE2TE(operations=comfy.ops.mixed_precision_ops({}, torch.bfloat16))
    model.can_assign_sd = True
    model.load_sd(_fp32_sd())

    assert model.model.weight.dtype == torch.float32


def test_assign_false_is_untouched(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "UNIFIED_MEMORY", True)
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", False)

    model = _StubYuE2TE()
    sd = _fp32_sd()
    model.load_sd(sd)  # no can_assign_sd -> assign=False copy path

    assert sd["model.weight"].dtype == torch.float32  # state dict not mutated
    assert model.model.weight.dtype == torch.bfloat16  # implicit copy-cast
