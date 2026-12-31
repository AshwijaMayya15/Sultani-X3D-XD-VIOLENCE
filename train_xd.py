"""
Train one seed of Sultani MIL ranking on XD-Violence X3D bags (video-level protocol).
Budget: 16 epochs x 63 steps = 1008 steps (30 anomalous + 30 normal bags per step), Adagrad, lr x0.1 at epochs 5, 11.
Checkpoint = best video PR-AUC on the test bags (same selection rule as the other baselines).

  python train_xd.py --cache_dir cache_sultani --out_dir runs/sultani_x3d/models --seed 0 --lr 0.001
"""
import argparse, os, random
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from learner import Learner
from loss import mil_loss


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(net, x, y, dev):
    net.eval()
    s = net(x.view(-1, x.size(-1))).view(len(x), 32).max(1).values.cpu().numpy()
    net.train()
    return roc_auc_score(y, s), average_precision_score(y, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--steps_per_epoch", type=int, default=63)
    ap.add_argument("--milestones", type=int, nargs="+", default=[5, 11])
    ap.add_argument("--bs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.6)
    a = ap.parse_args()
    set_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out_dir, exist_ok=True)

    tr = np.load(os.path.join(a.cache_dir, "xd_train.npz"))
    te = np.load(os.path.join(a.cache_dir, "xd_test.npz"))
    X = torch.from_numpy(tr["feats"]); L = tr["labels"]
    anom, norm = np.where(L == 1)[0], np.where(L == 0)[0]
    print(f"train: {len(norm)} normal / {len(anom)} anomalous; steps={a.epochs*a.steps_per_epoch}", flush=True)
    xt = torch.from_numpy(te["feats"]).to(dev); yt = te["labels"]

    net = Learner(X.size(-1), a.dropout).to(dev).train()
    opt = torch.optim.Adagrad(net.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=a.milestones, gamma=0.1)
    rng = np.random.RandomState(a.seed)

    def batches(idx):                           # endless shuffled epochs of indices
        while True:
            p = rng.permutation(idx)
            for i in range(0, len(p) - a.bs + 1, a.bs):
                yield p[i:i + a.bs]
    ga, gn = batches(anom), batches(norm)

    best, best_ep = -1.0, -1
    for ep in range(1, a.epochs + 1):
        tot = 0.0
        for _ in range(a.steps_per_epoch):
            x = torch.cat([X[next(ga)], X[next(gn)]], 0).to(dev)        # [2bs,32,D]
            loss = mil_loss(net(x.view(-1, x.size(-1))), a.bs)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        sched.step()
        roc, pr = evaluate(net, xt, yt, dev)
        print(f"seed{a.seed} ep{ep:02d} loss {tot/a.steps_per_epoch:.4f} vROC {roc:.4f} vPR {pr:.4f}", flush=True)
        if pr > best:
            best, best_ep = pr, ep
            torch.save({"model_state_dict": net.state_dict(), "feat_dim": X.size(-1), "epoch": ep,
                        "dropout": a.dropout}, os.path.join(a.out_dir, f"xd_sultani_{a.seed}.pkl"))
    print(f"best vPR {best:.4f} at epoch {best_ep}")


if __name__ == "__main__":
    main()