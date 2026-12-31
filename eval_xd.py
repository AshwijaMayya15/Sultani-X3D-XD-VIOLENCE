"""Video-level eval of one seed. Same JSON/npz schema as the other XD evals (frame_level = NaN). Youden from the VIDEO ROC."""
import argparse, json, os
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from learner import Learner
from video_metrics import frame_level_auc, youden_threshold, classification_metrics, per_category_fn

CODES = {"A": "Normal", "B1": "Fighting", "B2": "Shooting", "B4": "Riot",
         "B5": "Abuse", "B6": "CarAccident", "G": "Explosion"}


def xd_category(stem):
    codes = stem.rsplit("_label_", 1)[-1].split("-")
    if codes == ["A"]:
        return "Normal"
    for c in codes:
        if c != "0":
            return CODES.get(c, c)
    return "Unknown"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--model_file", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.model_file, map_location=dev)
    net = Learner(int(ck["feat_dim"]), 0.0).to(dev); net.load_state_dict(ck["model_state_dict"]); net.eval()
    z = np.load(os.path.join(a.cache_dir, "xd_test.npz"))
    x = torch.from_numpy(z["feats"]).to(dev)
    scores = net(x.view(-1, x.size(-1))).view(len(x), 32).max(1).values.cpu().numpy()
    names, labels = list(z["names"]), z["labels"].astype(float)

    vl = frame_level_auc(labels, scores)
    thr, j = youden_threshold(vl["fpr"], vl["tpr"], vl["roc_thresholds"])
    cats = np.array([xd_category(n) for n in names])
    p05 = (scores > a.thr).astype(int); py = (scores > thr).astype(int)
    nan = float("nan")
    res = {"seed": a.seed, "model_file": os.path.basename(a.model_file), "best_epoch": int(ck.get("epoch", -1)),
           "select_by": "video_pr",
           "frame_level": {"roc_auc": nan, "pr_auc": nan, "ap": nan},
           "youden": {"threshold": thr, "J": j},
           "video_level": {"roc_auc": vl["roc_auc"], "pr_auc": vl["pr_auc"],
                           "ap": float(average_precision_score(labels, scores)),
                           "threshold_0.5": classification_metrics(labels, p05),
                           "threshold_youden": classification_metrics(labels, py)},
           "per_category_fn": {"threshold_0.5": per_category_fn(names, cats, labels, p05),
                               "threshold_youden": per_category_fn(names, cats, labels, py)},
           "n_videos": int(len(names))}
    base = os.path.join(a.out_dir, f"seed_{a.seed}")
    json.dump(res, open(base + ".json", "w"), indent=2)
    np.savez(base + ".npz", names=np.array(names), categories=cats, video_labels=labels, video_scores=scores)
    print(json.dumps(res["video_level"], indent=2))


if __name__ == "__main__":
    main()