#!/usr/bin/env python3
"""Compares the residual streams of the engine with those of the reference, layer by layer (needs numpy):

    OUT=ref tools/reference.py MODEL_DIR TOKENS.i32 1024 none        x0.npy ... in ref/
    build/engine_test MODEL_DIR TOKENS.i32 layers eng                x0.bin ... in eng/   (TOKENS.i32 has to hold the same 1024 tokens)
    tools/compare_layers.py eng ref

Prints the relative difference |engine - reference| / |reference| over all tokens and for the median token.
"""
import sys
import numpy as np

eng, ref = sys.argv[1:3]
for layer in range(40):
    r = np.load(f"{ref}/x{layer}.npy").astype(np.float32)
    e = np.fromfile(f"{eng}/x{layer}.bin", np.float16).reshape(r.shape).astype(np.float32)
    d, n = np.linalg.norm(e - r, axis=1), np.linalg.norm(r, axis=1)
    print(f"layer {layer:2d}  all {np.linalg.norm(d) / np.linalg.norm(n):.4f}  median {np.median(d / n):.4f}")
