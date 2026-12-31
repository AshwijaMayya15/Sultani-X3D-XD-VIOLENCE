"""
export_best_seed_npz.py -- copy one seed's .npz from an eval_results dir into a shared export folder as <model_name>.npz
(contains video_labels / video_scores / names; tiny, so easy to gather across machines).

Seed choice:
  --seed N      exactly this seed
  (omitted)     the best seed by --metric among all seed_*.json in --eval_dir
--metric: roc_auc (default) | pr_auc | ap   -- read from the VIDEO-level block of each seed_N.json.
(STEAD stores a flat schema -> use export_best_seed_npz_stead.py for it.)

  python export_best_seed_npz.py --eval_dir runs/bnwvad_x3d_headline/eval_results --model_name BNWVAD --out_dir roc_export
  python export_best_seed_npz.py --eval_dir runs/bnwvad_x3d_headline/eval_results --model_name BNWVAD --metric pr_auc --out_dir pr_export
"""
import argparse, glob, json, os, shutil


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--model_name", required=True, help="legend label in the combined plots")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--metric", choices=["roc_auc", "pr_auc", "ap"], default="roc_auc")
    p.add_argument("--out_dir", default="roc_export")
    a = p.parse_args()

    def val(r):
        v = r["video_level"].get(a.metric)
        assert v is not None, f"'{a.metric}' missing in video_level of seed {r.get('seed')}"
        return v

    if a.seed is not None:
        path = os.path.join(a.eval_dir, f"seed_{a.seed}.json")
        assert os.path.exists(path), f"seed_{a.seed}.json not found in {a.eval_dir}"
        r = json.load(open(path)); seed = a.seed
        print(f"Using explicit seed {seed}  (video {a.metric} {val(r)*100:.2f})")
    else:
        files = sorted(glob.glob(os.path.join(a.eval_dir, "seed_*.json")))
        assert files, f"no seed_*.json in {a.eval_dir}"
        rows = [json.load(open(f)) for f in files]
        r = max(rows, key=val); seed = r["seed"]
        print(f"Best seed by video {a.metric}: {seed}  ({val(r)*100:.2f})")

    src = os.path.join(a.eval_dir, f"seed_{seed}.npz")
    assert os.path.exists(src), f"{src} not found"
    os.makedirs(a.out_dir, exist_ok=True)
    dst = os.path.join(a.out_dir, f"{a.model_name}.npz")
    shutil.copy(src, dst)
    print(f"Exported: {src} -> {dst}")


if __name__ == "__main__":
    main()