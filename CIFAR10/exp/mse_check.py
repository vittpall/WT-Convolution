#!/usr/bin/env python3
"""Prop. 2 check: coefficient MSE of offset-encoded amplitude readout vs shots, global vs block Haar,
on real CIFAR-10 maps (32x32 image channels). Prediction: MSE/coef = sum_k sum_i ||y'_k||^2 (1-p_i)/(4 S_b) / N."""
import os, sys, json, numpy as np, torchvision.datasets as dsets
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from layers import haar_matrix
rng = np.random.default_rng(0)
X = dsets.CIFAR10(os.path.join(HERE, '..', 'data'), False).data[:300].astype(float) / 255
maps = X.transpose(0, 3, 1, 2).reshape(-1, 32, 32); maps -= maps.mean((1, 2), keepdims=True)  # 900 maps
n, N = 32, 1024
res = {}
for L in (None, 3, 2, 1):
    b = n if L is None else 2 ** L; K = (n // b) ** 2
    Hb = haar_matrix(b); U = np.kron(Hb, Hb)
    blk = maps.reshape(-1, n // b, b, n // b, b).transpose(0, 1, 3, 2, 4).reshape(len(maps), K, b * b)
    y = blk @ U.T; c = np.linalg.norm(y, axis=-1, keepdims=True); yp = y + c
    nrm2 = (yp ** 2).sum(-1, keepdims=True); p = yp ** 2 / nrm2
    for S in (1e3, 1e4, 1e5, 1e6):
        Sb = max(1, int(S // K))
        yh = np.sqrt(rng.binomial(Sb, p) / Sb * nrm2) - c
        emp = ((yh - y) ** 2).mean(); pred = (nrm2 * (1 - p) / (4 * Sb)).sum(-1).sum(-1).mean() / N
        rough = N * (y ** 2).sum((1, 2)).mean() / (4 * S * K)
        res[f'{"global" if L is None else f"L{L}"}|{S:g}'] = dict(K=K, emp=emp, pred=pred, rough=rough)
        print(f'{"global" if L is None else f"L{L}":6s} K={K:3d} S={S:7g}  MSE emp {emp:.3e}  pred {pred:.3e}  N|y|^2/4SK {rough:.3e}  ratio emp/pred {emp/pred:.2f}')
json.dump(res, open(os.path.join(HERE, 'results', 'mse_check.json'), 'w'), indent=1)
