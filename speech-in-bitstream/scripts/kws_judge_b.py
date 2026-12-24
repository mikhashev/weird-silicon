"""Stage 3 keyword spotting, judge (B) of PREREG-kws section 5: multinomial logistic regression on the uint8 input.

Fits on train, chooses the ridge weight on the balanced validation subset. It never reads the test part.

Usage: python scripts/kws_judge_b.py --feats DIR --out DIR [--device cpu|cuda] [--gpu-frac 0.28]
"""
import argparse
import hashlib
import json
import sys
import os
import pathlib
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

SEED = 20261224
NCLASS = 12
NMEL, NFRAMES = 40, 98
NIN = NMEL * NFRAMES
NPARAM = NCLASS * NIN + NCLASS
assert NPARAM == 47052
LAMBDAS = [10.0 ** (-6 + 0.5 * i) for i in range(13)]
SOLVER = {"name": "torch.optim.LBFGS", "line_search": "strong_wolfe", "dtype": "float32", "init": "zeros",
          "lr": 1.0, "max_iter": 2000, "history_size": 100, "tolerance_grad": 1e-6, "tolerance_change": 1e-9}
LEASE = pathlib.Path.home() / ".dpc" / "state" / "card_lease.json"


def check_lease(path=LEASE):
    if not path.exists():
        print(f"note: no card lease file at {path}")
        return
    try:
        lease = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"refusing: cannot read the card lease {path}: {e}")
    if not lease.get("free"):
        raise SystemExit(f"refusing: the card is taken. holder: {lease.get('holder')}; holders: {lease.get('holders')}")


def fit(X, y, lam, nclass, solver=SOLVER):
    """X float32 (N, d) on the device, y int64. Class-balanced CE (mean of per-class means) + lam * sum(W^2)."""
    counts = torch.bincount(y, minlength=nclass)
    if int(counts.min()) == 0:
        raise ValueError(f"a class has no training clip: {counts.tolist()}")
    w = 1.0 / (nclass * counts.to(X.dtype))[y]
    W = torch.zeros((nclass, X.shape[1]), dtype=X.dtype, device=X.device, requires_grad=True)
    b = torch.zeros(nclass, dtype=X.dtype, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=solver["lr"], max_iter=solver["max_iter"],
                            history_size=solver["history_size"], tolerance_grad=solver["tolerance_grad"],
                            tolerance_change=solver["tolerance_change"], line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        ce = torch.nn.functional.cross_entropy(X @ W.t() + b, y, reduction="none")
        loss = (w * ce).sum() + lam * (W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    n_iter = int(opt.state[W]["n_iter"])
    loss = float(closure().detach())
    grad = max(float(W.grad.abs().max()), float(b.grad.abs().max()))
    info = {"n_iter": n_iter, "hit_max_iter": n_iter >= solver["max_iter"], "final_loss": loss, "final_grad_max": grad}
    return W.detach(), b.detach(), info


def balanced_accuracy(pred, y, nclass):
    per = [float((pred[y == c] == c).double().mean()) if bool((y == c).any()) else float("nan") for c in range(nclass)]
    return float(np.mean(per)), per


def choose(accs, lambdas):
    """Index of the highest accuracy; ties go to the larger lambda."""
    return max(range(len(lambdas)), key=lambda i: (round(accs[i], 12), lambdas[i]))


def select(Xtr, ytr, Xva, yva, nclass, lambdas=LAMBDAS, solver=SOLVER, log=print):
    rows, weights = [], []
    for lam in lambdas:
        t = time.time()
        W, b, info = fit(Xtr, ytr, lam, nclass, solver)
        pred = (Xva @ W.t() + b).argmax(1)  # ties: the first class in class order
        acc, per = balanced_accuracy(pred, yva, nclass)
        rows.append({"lambda": lam, "val_accuracy": acc, "per_class": per, "seconds": round(time.time() - t, 2), **info})
        weights.append((W.cpu().numpy(), b.cpu().numpy()))
        log(f"lambda {lam:.3g}: val {100 * acc:.2f} %, {info['n_iter']} iterations, grad max "
            f"{info['final_grad_max']:.2e}" + (" (hit max_iter)" if info["hit_max_iter"] else ""))
    best = choose([r["val_accuracy"] for r in rows], lambdas)
    return best, rows, weights[best]


def load_part(feats: pathlib.Path, part: str):
    x, y = np.load(feats / f"{part}_x.npy"), np.load(feats / f"{part}_y.npy")
    if x.dtype != np.uint8 or x.shape[1:] != (NMEL, NFRAMES) or len(x) != len(y):
        raise SystemExit(f"{part}: bad arrays {x.shape} {x.dtype} {y.shape}")
    sha = hashlib.sha256(x.tobytes()).hexdigest()
    meta = feats / f"{part}_meta.json"
    if meta.exists() and json.loads(meta.read_text(encoding="utf-8"))["x_sha256"] != sha:
        raise SystemExit(f"{part}: x does not match its meta file")
    return x, y, sha


def run(feats, out, device="cpu", gpu_frac=0.28, lambdas=LAMBDAS, solver=SOLVER, log=print):
    if device == "cuda":
        check_lease()
        torch.cuda.set_per_process_memory_fraction(gpu_frac, 0)
        device = "cuda:0"
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    feats, out = pathlib.Path(feats), pathlib.Path(out)
    data = {}
    for part in ("train", "val"):
        x, y, sha = load_part(feats, part)
        X = torch.from_numpy(x.reshape(len(x), NIN)).to(device).float().div_(255.0)
        data[part] = (X, torch.from_numpy(y).long().to(device), sha)
    Xtr, ytr, sha_tr = data["train"]
    Xva, yva, sha_va = data["val"]
    val_counts = torch.bincount(yva, minlength=NCLASS).tolist()
    if len(val_counts) != NCLASS or len(set(val_counts)) != 1 or val_counts[0] == 0:
        raise SystemExit(f"the validation subset is not balanced over 12 classes: {val_counts}")
    best, rows, (W, b) = select(Xtr, ytr, Xva, yva, NCLASS, lambdas, solver, log)
    assert W.size + b.size == NPARAM
    # the chosen lambda must have converged; if its solver hit max_iter, (B) is not a finished judge (Zcode #187)
    converged = not rows[best]["hit_max_iter"]
    res = {"converged": converged, "chosen_lambda": lambdas[best], "val_accuracy": rows[best]["val_accuracy"],
           "val_accuracy_per_class": rows[best]["per_class"], "grid": rows, "parameters": NPARAM,
           "input": "uint8 / 255, flattened as mel * 98 + frame; scores = W x + b",
           "loss": "mean over classes of the class mean cross-entropy + lambda * sum(W^2)",
           "solver": solver, "seed": SEED, "device": device, "torch": torch.__version__,
           "train_count": len(ytr), "val_count": len(yva), "train_x_sha256": sha_tr, "val_x_sha256": sha_va}
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "judge_b_W.npy", W)
    np.save(out / "judge_b_b.npy", b)
    (out / "judge_b.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    log(f"chosen lambda {res['chosen_lambda']:.3g}: val {100 * res['val_accuracy']:.2f} %, {NPARAM} parameters"
        + ("" if converged else " -- NOT CONVERGED (hit max_iter): not a usable judge"))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--gpu-frac", type=float, default=0.28)
    a = ap.parse_args()
    res = run(a.feats, a.out, a.device, a.gpu_frac)
    if not res["converged"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
