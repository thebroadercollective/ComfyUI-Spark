"""Regression tests: state-dict metadata tensors may live on CUDA on unified memory.

On DGX Spark, load_torch_file(device=None) loads *every* tensor of a safetensors
file straight to CUDA — including non-weight metadata stored as uint8 tensors.
Any code calling `.numpy()` on such a tensor must `.cpu()` first (see the
unified-memory gotcha in CLAUDE.md). Two new sites arrived in the v0.37.0 sync:

- ComfyAttention._load_from_state_dict (c194dd00): per-block attention config
  JSON (`<prefix>config`) in MiniMax-H3 / Qwen Image 2.1 diffusion checkpoints.
- YuE2Tokenizer (b058ec65): `yue2_tokenizer_json` popped from the TE state dict.

Three more arrived in the v0.50.0 sync:

- the mixed-precision expert bank (comfy/ops.py): per-layer `comfy_quant` JSON.
- _MingRawTokenizer: `tokenizer_json` from the Ming-Image TE state dict.
- qwen35.te: `dflash.config` from a Qwen 3.5 checkpoint with bundled DFlash.
"""

import json

import pytest
import torch

import comfy.ops
import comfy.text_encoders.qwen35
from comfy.ldm.modules.attention import ComfyAttention
from comfy.text_encoders.ming_image import _MingRawTokenizer
from comfy.text_encoders.yue2 import YuE2Tokenizer
from comfy_extras import nodes_mediapipe

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _bytes_tensor(data: bytes, device):
    return torch.tensor(list(data), dtype=torch.uint8, device=device)


@cuda
def test_comfy_attention_config_on_cuda():
    config = {"attention": "comfy_kitchen_int8", "x": 1}
    module = ComfyAttention()
    sd = {"blk.config": _bytes_tensor(json.dumps(config).encode("utf-8"), "cuda")}
    module._load_from_state_dict(sd, "blk.", {}, True, [], [], [])
    assert module.config == config


TOKENIZER_JSON = json.dumps({
    "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
    "normalizer": None, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None,
    "decoder": None,
    "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "hello": 1}, "unk_token": "[UNK]"},
}).encode("utf-8")


@cuda
def test_yue2_tokenizer_json_on_cuda():
    tok = YuE2Tokenizer(tokenizer_data={"yue2_tokenizer_json": _bytes_tensor(TOKENIZER_JSON, "cuda")})
    assert tok.tokenizer.encode("hello").ids == [1]
    assert tok.tokenizer_json == TOKENIZER_JSON


@cuda
def test_ming_tokenizer_json_on_cuda():
    tok = _MingRawTokenizer(_bytes_tensor(TOKENIZER_JSON, "cuda"))
    assert tok.tokenizer.encode("hello").ids == [1]


@cuda
def test_qwen35_dflash_config_on_cuda():
    config = {"num_hidden_layers": 2}
    te = comfy.text_encoders.qwen35.te(dflash_config=_bytes_tensor(json.dumps(config).encode("utf-8"), "cuda"))
    assert issubclass(te, comfy.text_encoders.qwen35.Qwen35TEModel)


@cuda
def test_expert_bank_comfy_quant_on_cuda():
    experts, n_in, n_out = 2, 4, 3
    ops = comfy.ops.mixed_precision_ops({}, torch.bfloat16)
    bank = ops.MoEExperts(experts, n_in, n_out, bias=False, device="cuda", dtype=torch.bfloat16)
    sd = {
        "m.weight": torch.ones((experts, n_out, n_in), dtype=torch.int8, device="cuda"),
        "m.weight_scale": torch.ones((experts, n_out, 1), dtype=torch.float32, device="cuda"),
        "m.comfy_quant": _bytes_tensor(json.dumps({"format": "int8_tensorwise"}).encode("utf-8"), "cuda"),
    }
    bank._load_from_state_dict(sd, "m.", {}, True, [], [], [])
    assert bank.quant_format == "int8_tensorwise"
    assert bank.weight.shape == (experts * n_out, n_in)


@cuda
def test_mediapipe_canonical_data_on_cuda(monkeypatch):
    # Pre-existing site found by the v0.50.0 sync review; stop after the metadata is read.
    class _Stop(Exception):
        pass

    def stop(*args, **kwargs):
        raise _Stop

    monkeypatch.setattr(nodes_mediapipe, "FaceLandmarker", stop)
    parts = set(nodes_mediapipe._CONTOUR_PARTS) | {"irises", "nose"}
    sd = {f"topology.{p}": torch.zeros((1, 2), dtype=torch.int32, device="cuda") for p in parts}
    sd.update({k: torch.zeros(3, device="cuda") for k in nodes_mediapipe._CANONICAL_KEYS})
    with pytest.raises(_Stop):
        nodes_mediapipe.FaceLandmarkerModel(sd)
