"""Exercise 2: GPT-2's forward pass in plain NumPy, checked against Hugging Face.

Fill in every function marked TODO, then run:  python gpt2_numpy.py
"""
import numpy as np
import tiktoken
import torch
from transformers import GPT2LMHeadModel

model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
w = {name: t.numpy() for name, t in model.state_dict().items()}  # weight name -> float32 array
C, NH, L = 768, 12, 12


def layernorm(x, g, b, eps=1e-5):
    """x: [T, C]. Normalize each row to mean 0 and variance 1, then scale by g and shift by b."""

    mean = x.mean(-1, keepdims = True)

    var = np.var(x, axis=1, keepdims=True)

    y = ((x - mean) / np.sqrt(var + eps)) * g + b

    return y


def gelu(x):
    """Tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))."""

    return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x ** 3)))


def softmax(x):
    """Softmax along the last axis. Subtract the row maximum first so exp() can't overflow."""
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


def attention(qkv):
    """qkv: [T, 3C] -> [T, C]. Causal self-attention with NH heads of size C // NH."""
    q, k, v = qkv[:, :C], qkv[:, C:C*2], qkv[:, C*2:]

    HS = C // NH
    T = qkv.shape[0]

    q = q.reshape(T, NH, HS).transpose(1, 0, 2)
    k = k.reshape(T, NH, HS).transpose(1, 0, 2)
    v = v.reshape(T, NH, HS).transpose(1, 0, 2)
    # NH, T, HS @ NH, HS, T -> NH, T, T
    # 12, T, 12 @ 12, 12, T -> 12, T, T
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(HS) # compute scores
    mask = np.tril(np.ones((T, T), dtype=bool)) # mask is so future tokens don't influence previous tokens
    scores = np.where(mask, scores, -np.inf) # set masked scores to zero (after softmax)
    out = softmax(scores) @ v # NH T HS
    return out.transpose(1, 0, 2).reshape(T, C) # T NH HS -> T C (combing heads)


def block(x, i):
    """One transformer block. x: [T, C] -> [T, C]. Weights: w[f"transformer.h.{i}.ln_1.weight"], ..."""

    prefix = f"transformer.h.{i}."

    h = layernorm(x, w[prefix + "ln_1.weight"], w[prefix + "ln_1.bias"])
    qkv = h @ w[prefix + "attn.c_attn.weight"] + w[prefix + "attn.c_attn.bias"]
    a = attention(qkv)
    x += (a @ w[prefix + "attn.c_proj.weight"] + w[prefix + "attn.c_proj.bias"])

    h = layernorm(x, w[prefix + "ln_2.weight"], w[prefix + "ln_2.bias"])
    g = gelu(h @ w[prefix + "mlp.c_fc.weight"] + w[prefix + "mlp.c_fc.bias"])
    x += g @ w[prefix + "mlp.c_proj.weight"] + w[prefix + "mlp.c_proj.bias"]

    return x


def forward(tokens):
    """tokens: list of ints -> logits [T, V]."""    
    T = len(tokens)
    x = w["transformer.wte.weight"][tokens] + w["transformer.wpe.weight"][:T] # [T, C]
    for i in range(L):
        x = block(x, i)
    x = layernorm(x, w["transformer.ln_f.weight"], w["transformer.ln_f.bias"])
    return x @ w["transformer.wte.weight"].T


tokens = tiktoken.get_encoding("gpt2").encode("Hello, I'm a language model,")
ours = forward(tokens)
with torch.no_grad():
    ref = model(torch.tensor([tokens])).logits[0].numpy()
print("max abs error vs PyTorch:", np.abs(ours - ref).max())
print("same next-token prediction at every position:", bool((ours.argmax(-1) == ref.argmax(-1)).all()))