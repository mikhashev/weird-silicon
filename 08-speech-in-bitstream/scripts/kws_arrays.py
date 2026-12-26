"""Stage 3 keyword spotting: the check of the training arrays before use, and the label audit (PREREG-kws dated
note 11; the outside review of 3d5a564).

kws_train.py and judge (B) (kws_judge_b.py) read train_* and val_* only through load_checked(). x must be the array
its meta file records, built from the committed manifest. y must be the very file the label audit checked against
that manifest (results/kws/labels.json), with one label per clip. kws_eval.py checks the val and test labels
against the manifest clip by clip itself.

The audit runs on train and val only. It reads no audio and no test clip; for train it reads the two list files of
the dataset (file names only), as the training features did.
  train  the order kws_features.py builds: the word clips of the hash list (its sha256 is in the manifest), sorted,
         without the clips of the validation and testing lists (their sha256 are in the manifest), then the
         manifest's training silence; class and speaker from the file name, as kws_manifest.py defines them
  val    the manifest's entries, then its silence
The y and spk of each part must equal that clip by clip, with as many rows as x, x as its meta file records it, and
the meta naming this manifest. Only then is labels.json written: the manifest's sha256 and the sha256 of the four
label files.

Usage: python scripts/kws_arrays.py --root DATASET_DIR --hashes HASH_LIST --feats DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import conf  # noqa: E402
import kws_manifest as M  # noqa: E402

MANIFEST = conf.results_dir("kws", "manifest.json")
LABELS = conf.results_dir("kws", "labels.json")
PARTS = ("train", "val")


def sha_array(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_checked(fd, part, manifest=MANIFEST, labels=LABELS, what="nothing was computed"):
    """x, y of one training part, refused unless both are the ones the meta file and the label audit record"""
    fd = pathlib.Path(fd)
    x, y = np.load(fd / f"{part}_x.npy"), np.load(fd / f"{part}_y.npy")
    mp, lp = fd / f"{part}_meta.json", pathlib.Path(labels)
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    pin = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else {}
    man_sha = M.sha_file(manifest)
    bad = []
    if not meta:
        bad.append("no meta file")
    elif meta.get("x_sha256") != sha_array(x):
        bad.append("x differs from the one its meta file records")
    elif meta.get("manifest_sha256") != man_sha:
        bad.append("built from another manifest")
    if not pin:
        bad.append(f"no label audit ({lp.name})")
    elif pin.get("manifest_sha256") != man_sha:
        bad.append("the labels were audited against another manifest")
    elif pin.get("files", {}).get(f"{part}_y.npy") != M.sha_file(fd / f"{part}_y.npy"):
        bad.append("y is not the file the label audit checked")
    if y.ndim != 1 or len(y) != len(x):
        bad.append(f"{len(y)} labels for {len(x)} clips")
    if bad:
        raise SystemExit(f"refused: {part} arrays: " + "; ".join(bad) + f"; {what}")
    return x, y


def expected(part, man, root, hash_list: bytes):
    """the classes and speakers of a part in the order its arrays were built, from the manifest's records"""
    if part == "train":
        if hashlib.sha256(hash_list).hexdigest() != man["hash_list"]["sha256"]:
            raise SystemExit("the hash list is not the one the manifest records")
        for name, want in man["list_files_sha256"].items():
            if M.sha_file(root / name) != want:
                raise SystemExit(f"{name} differs from the one the manifest records")
        paths = [line.split("  ", 1)[1] for line in hash_list.decode("utf-8").splitlines()]
        held = M.read_list(root / M.VAL_LIST) | M.read_list(root / M.TEST_LIST)
        words = [p for p in sorted(paths) if p.split("/", 1)[0] != M.NOISE_DIR and p not in held]
        y, spk = [M.class_of(p) for p in words], [M.speaker_of(p) for p in words]
    else:
        entries = man["parts"][part]["entries"]
        y, spk = [e["class"] for e in entries], [e["speaker"] for e in entries]
    silence = man["parts"][part].get("silence", [])
    return y + [e["class"] for e in silence], spk + [e["speaker"] for e in silence]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the dataset folder (its two list files are read)")
    ap.add_argument("--hashes", required=True, help="the hash list of kws_manifest.py")
    ap.add_argument("--feats", required=True, help="the folder with train_* and val_*")
    a = ap.parse_args()
    if LABELS.exists():
        raise SystemExit(f"refused: {LABELS.name} exists; the audit is recorded once")
    root, fd = pathlib.Path(a.root), pathlib.Path(a.feats)
    man_sha = M.sha_file(MANIFEST)
    man = json.loads(MANIFEST.read_bytes())
    hash_list = pathlib.Path(a.hashes).read_bytes()
    rec = {"manifest_sha256": man_sha, "hash_list_sha256": hashlib.sha256(hash_list).hexdigest(),
           "how": "scripts/kws_arrays.py (module docstring)", "parts": {}, "files": {}}
    ok = True
    for part in PARTS:
        x = np.load(fd / f"{part}_x.npy", mmap_mode="r")
        y, spk = np.load(fd / f"{part}_y.npy"), np.load(fd / f"{part}_spk.npy")
        meta = json.loads((fd / f"{part}_meta.json").read_text(encoding="utf-8"))
        ey, espk = expected(part, man, root, hash_list)
        counts = np.bincount(np.asarray(ey), minlength=len(conf.CLASSES)).tolist()
        r = {"clips_expected": len(ey), "x_rows": len(x), "y_rows": len(y), "spk_rows": len(spk),
             "y_equal": bool(len(y) == len(ey) and np.array_equal(y, np.asarray(ey, dtype=y.dtype))),
             "spk_equal": [str(s) for s in spk] == espk,
             "x_as_its_meta": meta.get("x_sha256") == sha_array(x),
             "meta_names_this_manifest": meta.get("manifest_sha256") == man_sha,
             "counts_per_class": dict(zip(conf.CLASSES, counts))}
        if part == "train":
            r["counts_as_manifest"] = r["counts_per_class"] == man["parts"]["train"]["counts_per_class"]
        good = (len(x) == len(ey) and all(v for k, v in r.items() if isinstance(v, bool)))
        ok = ok and good
        rec["parts"][part] = r
        for kind in ("y", "spk"):
            rec["files"][f"{part}_{kind}.npy"] = M.sha_file(fd / f"{part}_{kind}.npy")
        print(f"{part}: {len(ey)} clips expected, {len(x)} in x; y equal {r['y_equal']}, spk equal {r['spk_equal']}, "
              f"x as its meta {r['x_as_its_meta']}, meta names this manifest {r['meta_names_this_manifest']}"
              + (f", counts as the manifest {r['counts_as_manifest']}" if part == "train" else ""), flush=True)
    if not ok:
        print(json.dumps(rec, indent=1))
        raise SystemExit("the labels do not match the manifest: nothing was written; stop and tell the team")
    with open(LABELS, "x", encoding="utf-8") as f:
        f.write(json.dumps(rec, indent=1) + "\n")
    print(f"wrote {LABELS.name}: " + ", ".join(f"{k} {v}" for k, v in rec["files"].items()))


if __name__ == "__main__":
    main()
