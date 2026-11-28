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
    raise NotImplementedError  # TODO


def gelu(x):
    """Tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))."""
    raise NotImplementedError  # TODO


def softmax(x):
    """Softmax along the last axis. Subtract the row maximum first so exp() can't overflow."""
    raise NotImplementedError  # TODO


def attention(qkv):
    """qkv: [T, 3C] -> [T, C]. Causal self-attention with NH heads of size C // NH."""
    raise NotImplementedError  # TODO


def block(x, i):
    """One transformer block. x: [T, C] -> [T, C]. Weights: w[f"transformer.h.{i}.ln_1.weight"], ..."""
    raise NotImplementedError  # TODO


def forward(tokens):
    """tokens: list of ints -> logits [T, V]."""
    raise NotImplementedError  # TODO


tokens = tiktoken.get_encoding("gpt2").encode("Hello, I'm a language model,")
ours = forward(tokens)
with torch.no_grad():
    ref = model(torch.tensor([tokens])).logits[0].numpy()
print("max abs error vs PyTorch:", np.abs(ours - ref).max())
print("same next-token prediction at every position:", bool((ours.argmax(-1) == ref.argmax(-1)).all()))
