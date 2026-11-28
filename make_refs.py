"""Export GPT-2 small weights and reference outputs for the C++ port.

Usage:  python make_refs.py
Writes:
  gpt2_124M.bin  model weights (float32) with a small header
  ref_ops.bin    random inputs and PyTorch outputs for each operation
  ref_model.bin  a real prompt: its tokens, the embedding, every block's output, and the logits
"""
import struct

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

PROMPT = "Hello, I'm a language model, and today I will explain how attention works in a transformer."


def write_array(f, name, t):
    """One record: [int32 name_len][name][int32 ndim][int32 dims...][float32 data...]"""
    a = np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)
    f.write(struct.pack("i", len(name)) + name.encode())
    f.write(struct.pack("i", a.ndim) + struct.pack(f"{a.ndim}i", *a.shape))
    f.write(a.tobytes())


model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager").eval()
cfg, sd = model.config, model.state_dict()
C, L, NH, V, maxT = cfg.n_embd, cfg.n_layer, cfg.n_head, cfg.vocab_size, cfg.n_positions

# 1. Weights. Linear layers in HF GPT-2 are stored as [in, out], so y = x @ W + b.
assert sd["transformer.h.0.attn.c_attn.weight"].shape == (C, 3 * C), "unexpected weight layout"
LAYER_PARAMS = ["ln_1.weight", "ln_1.bias", "attn.c_attn.weight", "attn.c_attn.bias",
                "attn.c_proj.weight", "attn.c_proj.bias", "ln_2.weight", "ln_2.bias",
                "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias"]
with open("gpt2_124M.bin", "wb") as f:
    f.write(struct.pack("8i", 20261126, maxT, V, L, NH, C, 0, 0))  # 32-byte header
    tensors = [sd["transformer.wte.weight"], sd["transformer.wpe.weight"]]
    for i in range(L):  # layer by layer: all 12 tensors of layer 0, then layer 1, ...
        tensors += [sd[f"transformer.h.{i}.{p}"] for p in LAYER_PARAMS]
    tensors += [sd["transformer.ln_f.weight"], sd["transformer.ln_f.bias"]]
    for t in tensors:
        f.write(t.detach().numpy().astype(np.float32).tobytes())
    print(f"gpt2_124M.bin: {sum(t.numel() for t in tensors):,} parameters")

# 2. Per-operation tests with random inputs (small enough to debug by hand).
with open("ref_ops.bin", "wb") as f:
    torch.manual_seed(0)  # seed here: loading the model above may consume random numbers
    x, W, b = torch.randn(5, C), torch.randn(C, 3 * C) * 0.02, torch.randn(3 * C)
    for n, t in [("matmul.x", x), ("matmul.W", W), ("matmul.b", b), ("matmul.out", x @ W + b)]:
        write_array(f, n, t)

    x, g, bb = torch.randn(5, C) * 3 + 1, torch.randn(C), torch.randn(C)
    for n, t in [("layernorm.x", x), ("layernorm.g", g), ("layernorm.b", bb),
                 ("layernorm.out", F.layer_norm(x, (C,), g, bb, eps=1e-5))]:
        write_array(f, n, t)

    x = torch.linspace(-6, 6, 4096)
    write_array(f, "gelu.x", x)
    write_array(f, "gelu.out", F.gelu(x, approximate="tanh"))

    x = torch.randn(3, 50) * 50 + 1000  # large values: a naive exp() overflows
    write_array(f, "softmax.x", x)
    write_array(f, "softmax.out", torch.softmax(x, dim=-1))

    T = 7
    qkv = torch.randn(T, 3 * C)
    q, k, v = (t.view(T, NH, C // NH).transpose(0, 1) for t in qkv.split(C, dim=1))
    att = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # [NH, T, HS]
    write_array(f, "attention.qkv", qkv)
    write_array(f, "attention.out", att.transpose(0, 1).reshape(T, C))

    x, wte = torch.randn(3, C), torch.randn(1000, C) * 0.02
    for n, t in [("lm_head.x", x), ("lm_head.wte", wte), ("lm_head.out", x @ wte.T)]:
        write_array(f, n, t)

# 3. Whole-model test on a real prompt, recording every block's output with forward hooks.
tokens = tiktoken.get_encoding("gpt2").encode(PROMPT)
blocks = []
hooks = [blk.register_forward_hook(lambda m, i, o: blocks.append(o[0] if isinstance(o, tuple) else o))
         for blk in model.transformer.h]
idx = torch.tensor([tokens])
with torch.no_grad():
    embed = model.transformer.wte(idx) + model.transformer.wpe(torch.arange(len(tokens)))
    logits = model(idx).logits
for h in hooks:
    h.remove()
with open("ref_model.bin", "wb") as f:
    write_array(f, "tokens", torch.tensor(tokens, dtype=torch.float32))  # token ids < 2^24 are exact
    write_array(f, "embed", embed[0])
    for i, out in enumerate(blocks):
        write_array(f, f"block{i}", out[0])
    write_array(f, "logits", logits[0])
print(f"ref_model.bin: {len(tokens)} tokens, logits {tuple(logits[0].shape)}")
print("next token after the prompt:", repr(tiktoken.get_encoding("gpt2").decode([int(logits[0, -1].argmax())])))
