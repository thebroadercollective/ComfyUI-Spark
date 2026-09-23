"""Regression tests: state-dict metadata tensors may live on CUDA on unified memory.

On DGX Spark, load_torch_file(device=None) loads *every* tensor of a safetensors
file straight to CUDA — including non-weight metadata stored as uint8 tensors.
Any code calling `.numpy()` on such a tensor must `.cpu()` first (see the
unified-memory gotcha in CLAUDE.md). Two new sites arrived in the v0.37.0 sync:

- ComfyAttention._load_from_state_dict (c194dd00): per-block attention config
  JSON (`<prefix>config`) in MiniMax-H3 / Qwen Image 2.1 diffusion checkpoints.
- YuE2Tokenizer (b058ec65): `yue2_tokenizer_json` popped from the TE state dict.
"""

import json

import pytest
import torch

from comfy.ldm.modules.attention import ComfyAttention
from comfy.text_encoders.yue2 import YuE2Tokenizer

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


@cuda
def test_yue2_tokenizer_json_on_cuda():
    tok_json = json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
        "normalizer": None, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "hello": 1}, "unk_token": "[UNK]"},
    }).encode("utf-8")
    tok = YuE2Tokenizer(tokenizer_data={"yue2_tokenizer_json": _bytes_tensor(tok_json, "cuda")})
    assert tok.tokenizer.encode("hello").ids == [1]
    assert tok.tokenizer_json == tok_json
