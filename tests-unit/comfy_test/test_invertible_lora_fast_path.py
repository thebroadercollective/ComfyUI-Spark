"""In-place LoRA fast path (ModelPatcher.patch_weight_to_device) and its inverse.

On unified memory purely additive patches are added to the live weight in place and
subtracted again on unpatch, instead of keeping a full copy. Both steps mutate the
parameter, so they must work whatever autograd state it and the caller are in:

- a leaf parameter with requires_grad=True, patched outside no_grad/inference_mode;
- an *inference tensor* (weights loaded during a prompt run under
  torch.inference_mode()), unpatched outside inference mode. main.py's worker loop
  is itself under inference_mode, but that is thread-local, so a custom node
  patching or unloading from its own thread is not.
"""

import pytest
import torch

import comfy.model_management  # noqa: F401 -- namespace pkg; import before monkeypatch
from comfy.model_patcher import ModelPatcher

CPU = torch.device("cpu")
KEY = "layer.weight"


def _patcher(monkeypatch, inference):
    monkeypatch.setattr(comfy.model_management, "UNIFIED_MEMORY", True)
    with torch.inference_mode(inference):
        model = torch.nn.Module()
        model.layer = torch.nn.Linear(4, 4, bias=False)
        # Exactly representable values, so add followed by subtract is lossless.
        model.layer.weight = torch.nn.Parameter(torch.arange(16.0).reshape(4, 4).clone(), requires_grad=not inference)
    patcher = ModelPatcher(model, CPU, CPU)
    patcher.add_patches({KEY: (torch.full((4, 4), 0.5),)})
    return patcher


@pytest.mark.parametrize("inference", [False, True], ids=["requires_grad", "inference_tensor"])
def test_patch_and_unpatch_in_place_outside_inference_mode(monkeypatch, inference):
    patcher = _patcher(monkeypatch, inference)
    weight = patcher.model.layer.weight
    original = weight.detach().clone()

    with torch.inference_mode(inference):
        patcher.patch_weight_to_device(KEY)
    assert patcher.backup[KEY].invertible, "must exercise the fast path"
    assert patcher.model.layer.weight is weight, "patched in place, not replaced"
    assert torch.equal(weight, original + 0.5)

    assert not torch.is_inference_mode_enabled()
    patcher.unpatch_model()
    assert torch.equal(patcher.model.layer.weight, original)
    assert not patcher.backup


def test_base_patcher_unpatches_a_clones_patch(monkeypatch):
    """backup is shared between clones but patches are not: the backup must carry its own."""
    base = _patcher(monkeypatch, inference=False)
    base.patches.clear()
    original = base.model.layer.weight.detach().clone()
    clone = base.clone()
    clone.add_patches({KEY: (torch.full((4, 4), 0.5),)})
    with torch.inference_mode():
        clone.patch_weight_to_device(KEY)
    assert torch.equal(base.model.layer.weight, original + 0.5)
    base.unpatch_model()
    assert torch.equal(base.model.layer.weight, original)
