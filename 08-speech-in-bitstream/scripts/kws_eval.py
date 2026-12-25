"""Stage 3, the final step: the one reading of the test part (PREREG-kws sections 7 and 8). Refuses without
--open-test. Written and reviewed before any data is read.

Primary test (section 7): unit = speaker, on the balanced test subset without "silence" (11 speech classes x n).
Per speaker s: d_s = mean over the seeds of the network's accuracy on s's clips - (B)'s accuracy on them. Mean d =
the unweighted mean over the speakers with at least one clip. Sign-flip permutation over those speakers,
100,000 patterns, p = (1 + count) / (N + 1), p_better (count of permuted means >= observed) and p_worse (<=).
The network's answer is the highest exact integer score; a tie at the top is a wrong answer. Should (B) tie, the
class order decides (the first of the tied classes).

Outcome (section 8, decided before the data): Success if mean d >= +0.05 and p_better <= 0.05; Worse if mean d <=
-0.05 and p_worse <= 0.05; otherwise No difference / inconclusive ("Worse" is read with the network's tie share).

Reported beside it, not tested: balanced 12-class accuracy (with "silence": ~40 independent noise seconds, not
396), the unbalanced accuracy over the full testing list (11 classes), per-word accuracy, confusion matrices with
a "tie" column, tie share and the accuracy with ties broken by class order, (B)'s ridge weight and validation
accuracy, parameter count, and each run's validation accuracy without the 0..255 limits.

Rehearsal (Zcode team chat 243, Mike 272): --part val runs the same code on the validation part, so a bug cannot
waste the one reading of the test. Its output is labelled "rehearsal, not a result"; the validation part has no
separate full list, so it stands in for the full list too. On the CPU the thread count is a property of the machine,
so it comes from local.json ("cpu_threads"; here 28 of 32, the rest left to a training run on the card, Mike 274).

Usage: python scripts/kws_eval.py --feats DIR --runs R0/best.pt R1/best.pt R2/best.pt --judge DIR --out FILE --open-test
       python scripts/kws_eval.py --part val --device cpu --feats DIR --runs ... --judge DIR --out FILE   (rehearsal)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import kws_carrier as kc  # noqa: E402
import kws_graph  # noqa: E402

import conf  # noqa: E402  (registered numbers come from settings.json; the lease path from local.json)

CLASSES = conf.CLASSES
SILENCE = conf.SILENCE
_T = conf.S["test"]
N_PERM = _T["n_perm"]
PERM_SEED = _T["perm_seed"]
SUCCESS_D, ALPHA = _T["success_d"], _T["alpha"]


def net_scores(ck_path, x_u8, dev, batch=128):
    ck = torch.load(ck_path, map_location=dev)
    g = kws_graph.GRAPHS[ck["graph"]](seed=ck["seed"])
    model = kc.Carrier(g).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    for k, v in model.int_tables().items():      # the tables evaluated are the ones the run saved
        assert np.array_equal(v, ck["tables"][k].cpu().numpy()), f"{ck_path}: table {k} differs from the checkpoint"
    out = []
    with torch.no_grad():
        for i in range(0, len(x_u8), batch):
            xb = torch.from_numpy(x_u8[i:i + batch]).to(dev)
            out.append(model(kc.input_canvas(g, xb), mode="exact").cpu())
    return torch.cat(out).numpy(), kc.parameter_count(g), ck


def answers(scores):
    """(prediction by class order, tie flag): the first maximal class, and whether the maximum is shared."""
    top = scores.max(1, keepdims=True)
    return scores.argmax(1), (scores == top).sum(1) > 1


def confusion(y, pred, tie, n=len(CLASSES)):
    m = np.zeros((n, n + 1), np.int64)          # last column: ties
    for t, p, ti in zip(y, pred, tie):
        m[t, n if ti else p] += 1
    return m


def sign_flip(d, n_perm=N_PERM, seed=PERM_SEED, chunk=10_000):
    rng = np.random.default_rng(seed)
    obs = float(d.mean())
    ge = le = 0
    done = 0
    while done < n_perm:
        k = min(chunk, n_perm - done)
        s = rng.choice([-1.0, 1.0], size=(k, len(d)))
        m = (s * d[None, :]).mean(1)
        ge += int((m >= obs - 1e-12).sum())
        le += int((m <= obs + 1e-12).sum())
        done += k
    return obs, (1 + ge) / (n_perm + 1), (1 + le) / (n_perm + 1)


def outcome(mean_d, p_better, p_worse):
    if mean_d >= SUCCESS_D and p_better <= ALPHA:
        return "Success"
    if mean_d <= -SUCCESS_D and p_worse <= ALPHA:
        return "Worse"
    return "No difference / inconclusive"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", required=True, help="test_* and test_full_* arrays from kws_features.py (val_* for "
                                                    "the rehearsal)")
    ap.add_argument("--part", default="test", choices=["test", "val"], help="val: the rehearsal, not a result")
    ap.add_argument("--runs", nargs=3, required=True, help="the three seeds' best.pt")
    ap.add_argument("--judge", required=True, help="directory with judge_b_W.npy, judge_b_b.npy, judge_b.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--open-test", action="store_true")
    ap.add_argument("--threads", type=int, help="CPU threads with --device cpu (default: local.json cpu_threads)")
    a = ap.parse_args()
    rehearsal = a.part == "val"
    if rehearsal and a.open_test:
        raise SystemExit("refused: --open-test with --part val; the rehearsal never reads the test part")
    if not rehearsal and not a.open_test:
        raise SystemExit("refused: this reads the test part, once, in the final step; pass --open-test")
    if a.device == "cpu":
        torch.set_num_threads(a.threads or int(conf.local("cpu_threads")))
    if a.device == "cuda":
        holder = conf.card_holder()
        if holder:
            raise SystemExit(f"refused: the GPU card is held ({holder}); nothing was run")
        torch.cuda.set_per_process_memory_fraction(conf.S["train"]["gpu_frac"], 0)
    dev = torch.device(a.device)
    fd = pathlib.Path(a.feats)
    part, full = (a.part, a.part) if rehearsal else ("test", "test_full")
    x, y = np.load(fd / f"{part}_x.npy"), np.load(fd / f"{part}_y.npy")
    spk = np.load(fd / f"{part}_spk.npy", allow_pickle=False)
    xf, yf = np.load(fd / f"{full}_x.npy"), np.load(fd / f"{full}_y.npy")

    jd = pathlib.Path(a.judge)
    W, b = np.load(jd / "judge_b_W.npy"), np.load(jd / "judge_b_b.npy")
    jmeta = json.loads((jd / "judge_b.json").read_text(encoding="utf-8"))

    def judge(xx):
        return (xx.reshape(len(xx), -1).astype(np.float64) / 255.0) @ W.T.astype(np.float64) + b

    sb = judge(x)
    pb, tb = answers(sb)            # (B): ties broken by class order
    right_b = pb == y
    sbf = judge(xf)
    pbf, _ = answers(sbf)

    runs = []
    for r in a.runs:
        s, params, ck = net_scores(r, x, dev)
        sf, _, _ = net_scores(r, xf, dev)
        p, t = answers(s)
        pf, tf = answers(sf)
        res_path = pathlib.Path(r).parent / "result.json"
        noclip = json.loads(res_path.read_text(encoding="utf-8")).get("val_noclip_at_best") if res_path.exists() else None
        runs.append({"path": r, "pred": p, "tie": t, "right": (p == y) & ~t, "params": params,
                     "full_right": (pf == yf) & ~tf, "full_tie": tf, "full_pred": pf, "noclip_val": noclip})

    speech = y != SILENCE
    speakers = sorted(set(spk[speech].tolist()))
    d = []
    for sp in speakers:
        m = speech & (spk == sp)
        net = np.mean([r["right"][m].mean() for r in runs])
        d.append(net - right_b[m].mean())
    d = np.array(d)
    mean_d, p_better, p_worse = sign_flip(d)

    res = {
        "part": part,
        "rehearsal": ("validation part: a rehearsal of the code, not a result (the checkpoints were chosen on it; "
                      "the full list is the same part)") if rehearsal else None,
        "primary": {"speakers": len(speakers), "clips": int(speech.sum()), "mean_d": mean_d,
                    "p_better": p_better, "p_worse": p_worse, "n_perm": N_PERM, "perm_seed": PERM_SEED,
                    "outcome": outcome(mean_d, p_better, p_worse)},
        "network": [{
            "run": r["path"], "parameters_in_use": r["params"],
            "speech11_acc": float(r["right"][speech].mean()),
            "balanced12_acc": float(r["right"].mean()),
            "tie_share": float(r["tie"].mean()),
            "balanced12_acc_ties_by_class_order": float((r["pred"] == y).mean()),
            "full_list11_acc": float(r["full_right"].mean()),
            "full_list11_tie_share": float(r["full_tie"].mean()),
            "per_word": [float(r["right"][y == c].mean()) for c in range(len(CLASSES))],
            "confusion_with_tie_column": confusion(y, r["pred"], r["tie"]).tolist(),
            "val_without_0_255_limits": r["noclip_val"],
        } for r in runs],
        "judge_B": {"ridge_weight": jmeta.get("chosen_lambda", jmeta.get("lambda")),
                    "val_acc": jmeta.get("val_acc_chosen", jmeta.get("val_accuracy")),
                    "speech11_acc": float(right_b[speech].mean()), "balanced12_acc": float(right_b.mean()),
                    "full_list11_acc": float((pbf == yf).mean()), "ties": int(tb.sum()),
                    "per_word": [float(right_b[y == c].mean()) for c in range(len(CLASSES))],
                    "confusion": confusion(y, pb, np.zeros_like(tb)).tolist(), "parameters": int(W.size + b.size)},
        "labels": {"silence": "the test silence clips come from 39.9 s of noise, about 40 independent samples",
                   "ties": "a tie at the top is a wrong answer for the network; Worse is read with the tie share"},
        "classes": CLASSES,
    }
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    pr = res["primary"]
    if rehearsal:
        print("REHEARSAL on the validation part, not a result")
    print(f"speakers {pr['speakers']}, mean d {mean_d:+.4f}, p_better {p_better:.5f}, p_worse {p_worse:.5f} "
          f"-> {pr['outcome']}")
    for r in res["network"]:
        print(f"  net {r['run']}: speech {r['speech11_acc']:.4f}, 12-class {r['balanced12_acc']:.4f}, "
              f"ties {r['tie_share']:.4f}, full list {r['full_list11_acc']:.4f}")
    jb = res["judge_B"]
    print(f"  (B): speech {jb['speech11_acc']:.4f}, 12-class {jb['balanced12_acc']:.4f}, full list "
          f"{jb['full_list11_acc']:.4f}, ridge {jb['ridge_weight']}, val {jb['val_acc']}")


if __name__ == "__main__":
    main()
