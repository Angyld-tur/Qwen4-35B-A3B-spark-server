#!/usr/bin/env python3
"""Turns a text file into the token file the engine test reads:  tools/tokens.py MODEL_DIR TEXT OUT.i32 [N]   (needs the packages numpy and tokenizers)"""
import sys
import numpy as np
from tokenizers import Tokenizer

model, text, out = sys.argv[1:4]
tk = Tokenizer.from_file(model + "/tokenizer.json")
tk.no_truncation()
ids = tk.encode(open(text).read(), add_special_tokens=False).ids[: int(sys.argv[4]) if len(sys.argv) > 4 else None]
np.array(ids, np.int32).tofile(out)
print(len(ids), "tokens")
