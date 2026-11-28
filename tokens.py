"""Convert between text and GPT-2 token ids.
  python tokens.py encode "Hello, I'm a language model,"   ->  15496 11 314 1101 257 3303 2746 11
  python tokens.py decode 15496 11 314 1101                ->  Hello, I'm
"""
import sys

import tiktoken

enc = tiktoken.get_encoding("gpt2")
if sys.argv[1] == "encode":
    print(*enc.encode(" ".join(sys.argv[2:])))
else:
    print(enc.decode([int(t) for t in sys.argv[2:]]))
