"""
efficiency_bench_bnwvad_xd.py -- params / GFLOPs / size / batch-1 latency / FPS / peak mem
for the MIL-ranking baseline on XD. Dummy input = one video = (32 segments, feat_dim).
"""
import json, os, time
import numpy as np
import torch

from learner import Learner
from option_mil_x3d import parse_args


def gflops(net, x):
    try:
        from torchinfo import summary
        return summary(net, input_data=x, verbose=0).total_mult_adds / 1e9, "torchinfo (mult-adds)"
    except Exception as e1:
        try:
            from thop import profile
            return profile(net, inputs=(x,), verbose=False)[0] / 1e9, "thop (mult-adds)"
        except Exception as e2:
            return None, f"unavailable ({e1}; {e2})"


def main():
    a = parse_args()
    if not a.model_file or not a.gpu_name:
        raise ValueError("requires --model_file and --gpu_name")
    ckpt = os.path.join(a.model_path, a.model_file)
    net = Learner(input_dim=a.feat_dim, drop_p=0.0).cuda()
    net.load_state_dict(torch.load(ckpt, map_location="cuda:0")["model_state_dict"])
    net.eval()
    x = torch.randn(32, a.feat_dim).cuda()

    params = sum(p.numel() for p in net.parameters()) / 1e6
    size = os.path.getsize(ckpt) / 1024 ** 2
    gf, src = gflops(net, x)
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
    out = {"gpu": a.gpu_name, "checkpoint": a.model_file, "input_shape": list(x.shape),
           "params_M": params, "gflops_mult_adds": gf, "gflops_source": src, "model_size_MB": size,
           "latency_ms_batch1": {"mean_ms": float(t.mean()), "std_ms": float(t.std()),
                                 "median_ms": float(np.median(t)), "n_iters": a.n_iters},
           "throughput_videos_per_sec": float(1000.0 / t.mean()), "peak_gpu_memory_MB": peak}
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()