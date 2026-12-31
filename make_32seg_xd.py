"""
STRIDE pooled X3D (T=16, 192) per video -> Sultani 32-segment bags, z-scored with TRAIN statistics.
Writes <out_dir>/xd_train.npz and xd_test.npz (feats [N,32,D], labels, names) + x3d_stats.npz.

  python make_32seg_xd.py --train_list list/XD_X3D_Train.list --test_list list/XD_X3D_Test.list --out_dir cache_sultani
Label rule: stem ending in `_label_A` -> normal (0), else anomalous (1).
Why z-score and not L2: the pooled X3D vectors are nearly parallel, so L2-normalisation leaves
the regressor nothing to separate (loss stays at 1.0).
"""
import argparse, os
import numpy as np


def read_list(p):
    return [l.strip() for l in open(p) if l.strip()]


def to_32(f):                                   # f: [T,D] -> [32,D]
    T = len(f)
    b = np.round(np.linspace(0, T, 33)).astype(int)
    out = np.empty((32, f.shape[1]), np.float32)
    for i in range(32):
        s, e = b[i], b[i + 1]
        out[i] = f[min(s, T - 1)] if e <= s else f[s:e].mean(0)
    return out


def load(paths):
    feats, names, labels = [], [], []
    for p in paths:
        f = np.load(p).astype(np.float32)
        assert f.ndim == 2, f"{p}: expected [T,D], got {f.shape}"
        stem = os.path.splitext(os.path.basename(p))[0]
        feats.append(f); names.append(stem); labels.append(0.0 if stem.endswith("_label_A") else 1.0)
    return feats, names, np.array(labels, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_list", required=True)
    ap.add_argument("--test_list", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    trf, trn, trl = load(read_list(a.train_list))
    tef, ten, tel = load(read_list(a.test_list))
    allt = np.concatenate(trf, 0)
    mu, sd = allt.mean(0), allt.std(0) + 1e-6
    np.savez(os.path.join(a.out_dir, "x3d_stats.npz"), mu=mu, sd=sd)
    for tag, fs, ns, ls in (("train", trf, trn, trl), ("test", tef, ten, tel)):
        x = np.stack([to_32((f - mu) / sd) for f in fs]).astype(np.float32)
        np.savez(os.path.join(a.out_dir, f"xd_{tag}.npz"), feats=x, names=np.array(ns), labels=ls)
        print(f"{tag}: {len(ns)} videos ({int((ls==0).sum())} normal / {int((ls==1).sum())} anomalous) -> {x.shape}")


if __name__ == "__main__":
    main()