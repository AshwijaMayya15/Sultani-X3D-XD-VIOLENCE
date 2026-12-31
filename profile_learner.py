"""Efficiency of the Learner only (X3D features precomputed, shared by all baselines). One video = [32,D], batch 1.
Same JSON schema as efficiency_bench_mil_xd.py so full_report.py reads it.
  python profile_learner.py --model runs/sultani_x3d_headline/models/xd_sultani_0.pkl --in_features 192 --gpu_name "H100-47GB MIG" --out eff.json
(named profile_learner.py: profile.py would shadow Python's stdlib `profile`)"""
import argparse, json, os, time
import numpy as np
import torch
from learner import Learner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--in_features", type=int, default=192)
    ap.add_argument("--gpu_name", default="h100")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_warmup", type=int, default=50)
    ap.add_argument("--n_iters", type=int, default=300)
    a = ap.parse_args()
    net = Learner(a.in_features, 0.0).cuda()
    net.load_state_dict(torch.load(a.model, map_location="cuda:0")["model_state_dict"]); net.eval()
    x = torch.randn(32, a.in_features).cuda()
    params = sum(p.numel() for p in net.parameters()) / 1e6
    size = os.path.getsize(a.model) / 1024 ** 2
    gf = 32 * (a.in_features * 512 + 512 * 32 + 32) / 1e9          # mult-adds per video
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        net(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    t = []
    with torch.no_grad():
        for _ in range(a.n_warmup):
            net(x)
        for _ in range(a.n_iters):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            net(x)
            torch.cuda.synchronize(); t.append((time.perf_counter() - t0) * 1000)
    t = np.array(t)
    out = {"gpu": a.gpu_name, "checkpoint": os.path.basename(a.model), "input_shape": list(x.shape),
           "params_M": params, "gflops_mult_adds": gf, "gflops_source": "analytic (mult-adds)", "model_size_MB": size,
           "latency_ms_batch1": {"mean_ms": float(t.mean()), "std_ms": float(t.std()),
                                 "median_ms": float(np.median(t)), "n_iters": a.n_iters},
           "throughput_videos_per_sec": float(1000.0 / t.mean()), "peak_gpu_memory_MB": peak}
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()