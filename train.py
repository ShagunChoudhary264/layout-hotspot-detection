"""Train and test hotspot detectors on the ICCAD 2012 features.

python train.py --data <folder> --bench iccad2 iccad3 --seeds 0 1 2
"""
import argparse, json
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from data import flip_h, flip_v, load, split_train_val
from metrics import pick_threshold, rates
from model import HotspotCNN

VARIANTS = {  # name: (weighted loss, mirror augmentation)
    "cnn_plain": (False, False),
    "cnn_weighted": (True, False),
    "cnn_weighted_aug": (True, True),
}


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b) for b in torch.from_numpy(x).split(4096)]).numpy()


def train_cnn(x, y, xv, yv, weighted, augment, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = HotspotCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    # A missed hotspot costs more when hotspots are rare.
    weight = torch.tensor((y == 0).sum() / (y == 1).sum() if weighted else 1.0, dtype=torch.float32)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    best, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for idx in np.array_split(rng.permutation(len(y)), max(1, len(y) // 128)):
            b = x[idx]
            if augment:
                b = b.copy()
                for flip in (flip_h, flip_v):
                    m = rng.random(len(b)) < 0.5
                    b[m] = flip(b[m])
            loss = loss_fn(model(torch.from_numpy(b)), torch.from_numpy(y[idx]).float())
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        ap = average_precision_score(yv, predict(model, xv))
        if ap >= best:
            best, best_state = ap, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--bench", nargs="+", default=["iccad2", "iccad3"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--out", default="results/results.json")
    a = p.parse_args()
    rows = []
    for bench in a.bench:
        x, y = load(a.data, bench, "train")
        xt, yt = load(a.data, bench, "test")
        for seed in a.seeds:
            tr, va = split_train_val(y, 0.2, seed)
            scale = np.abs(x[tr]).mean((0, 2, 3), keepdims=True)[0] + 1e-6  # no shift, so mirroring stays exact
            xs, xts = x / scale, xt / scale
            scores = {}
            sc = StandardScaler().fit(xs[tr].reshape(len(tr), -1))
            lr = LogisticRegression(max_iter=300, C=0.01, class_weight="balanced")
            lr.fit(sc.transform(xs[tr].reshape(len(tr), -1)), y[tr])
            f = lambda z: lr.decision_function(sc.transform(z.reshape(len(z), -1)))
            scores["logistic_regression"] = f(xs[va]), f(xts)
            for name, (w, g) in VARIANTS.items():
                m = train_cnn(xs[tr], y[tr], xs[va], y[va], w, g, seed, a.epochs)
                scores[name] = predict(m, xs[va]), predict(m, xts)
                if name == "cnn_weighted_aug" and seed == a.seeds[0]:
                    torch.save({"model": m.state_dict(), "scale": scale, "threshold": float(pick_threshold(scores[name][0], y[va]))},
                               f"results/{bench}.pt")
            for name, (sv, st) in scores.items():
                t = pick_threshold(sv, y[va])  # chosen on validation clips, never on test clips
                rec, fa = rates(st, yt, t)
                rows.append(dict(bench=bench, seed=seed, model=name, recall=float(rec), false_alarm=float(fa),
                                 avg_precision=float(average_precision_score(yt, st))))
                print(f"{bench} seed {seed} {name:20} recall {rec:.3f}  false alarms {fa:.3f}  AP {rows[-1]['avg_precision']:.3f}", flush=True)
    json.dump(rows, open(a.out, "w"), indent=1)
    print("\nmean over seeds")
    for bench in a.bench:
        for name in ["logistic_regression", *VARIANTS]:
            r = [v for v in rows if v["bench"] == bench and v["model"] == name]
            print(f"{bench} {name:20}", *(f"{k} {np.mean([v[k] for v in r]):.3f}+-{np.std([v[k] for v in r]):.3f}" for k in ("recall", "false_alarm", "avg_precision")))


if __name__ == "__main__":
    main()
