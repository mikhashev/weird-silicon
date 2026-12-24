"""The one place that reads the stage 3 experiment's parameters and this machine's places (Mike, team chat 198;
his rule of team chat 234 on 2026-12-20: no machine paths and no scattered constants in code).

  settings.json   committed, next to scripts/: every parameter of the experiment.
  local.json      NOT committed (in .gitignore), next to settings.json: places on this machine. No defaults: a
                  missing file or key stops the script with the key's name. local.example.json lists the keys.

Paths inside the repository are found from this file's location, so no code names the experiment's folder.

  python scripts/conf.py check [DIR]  scans the committed code of this folder for machine places, folder names and
                                 the experiment's parameters written as literals outside settings.json; exit 1
                                 on any finding.
  python scripts/conf.py get KEY prints a local.json entry (for shell scripts).
"""
from __future__ import annotations

import io
import json
import pathlib
import re
import subprocess
import sys
import tokenize

EXP = pathlib.Path(__file__).resolve().parents[1]      # the experiment folder, whatever it is called
REPO = EXP.parent
S = json.loads((EXP / "settings.json").read_text(encoding="utf-8"))
CLASSES = S["data"]["targets"] + S["data"]["extra_classes"]
UNKNOWN, SILENCE = CLASSES.index("unknown"), CLASSES.index("silence")


def codec_dir() -> pathlib.Path:
    """upstream's H.264 codec, imported by the carrier and the step 3.0 checks."""
    return REPO / S["upstream"]["codec_dir"]


def results_dir(*parts) -> pathlib.Path:
    return EXP.joinpath("results", *parts)


def local(key: str) -> str:
    p = EXP / "local.json"
    if not p.exists():
        raise SystemExit(f"{p.name} is missing next to settings.json: copy local.example.json and fill in '{key}'")
    d = json.loads(p.read_text(encoding="utf-8"))
    if key not in d or d[key] in (None, ""):
        raise SystemExit(f"local.json has no '{key}': add it (see local.example.json); there is no default")
    return d[key]


def card_holder():
    """None when the GPU card is free; else who holds it. Reads the lease file named in local.json."""
    path = pathlib.Path(local("card_lease"))
    if not path.exists():
        raise SystemExit(f"the card lease file named in local.json does not exist: {path.name}")
    lease = json.loads(path.read_text(encoding="utf-8"))
    if lease.get("free"):
        return None
    return str(lease.get("holder") or lease.get("holders") or "held")


# ---------------------------------------------------------------------------------------------------------- check

MACHINE = re.compile(r"[A-Za-z]:[\\/]|/c/Users|Users[\\/]|Path\.home|expanduser|\.dpc\b|~/")  # check: pattern definition
EXEMPT = "# check: pattern definition"      # the only exemption: the lines that define the check's own patterns
CODE_SUFFIXES = {".py", ".sh", ".html", ".js"}
# scripts of the closed stages 1 and 2 keep their internal constants: they are the record of what ran
# (machine places and folder names are still checked in them)
STAGE3 = re.compile(r"^(kws_.*|test_kws_.*|test_regressions|conf)\.py$")


# the parameters whose copy as a literal in stage 3 code means a constant left outside settings.json: named by key
# path (no value is written twice); generic numbers (0.1, 128, ...) are not listed, they would match by accident
CHECK_KEYS = ("data.seed", "data.rate", "data.clip", "data.train_silence", "data.tarball_sha256",
              "features.hop", "features.n_frames", "features.fmax",
              "features.ref_power", "features.eps", "features.int16_scale",
              "judge_b.solver.max_iter", "judge_b.solver.tolerance_grad", "judge_b.solver.tolerance_change",
              "train.gpu_frac", "train.logit_scale_max", "train.eval_every", "train.steps_float",
              "test.n_perm", "test.success_d", "upstream.codec_dir")


def setting(path: str):
    v = S
    for k in path.split("."):
        v = v[k]
    return v


def registered_literals():
    vals = [setting(k) for k in CHECK_KEYS]
    nums = {v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)}
    strs = {v for v in vals if isinstance(v, str)}
    return nums, strs


def committed_files(target: pathlib.Path):
    """this folder: its committed files; any other folder (an old revision extracted for a regression test): all."""
    if target.resolve() != EXP:
        return [p for p in target.rglob("*") if p.is_file()]
    r = subprocess.run(["git", "-C", str(EXP), "ls-files", "-z", "--", "."], capture_output=True, check=True)
    return [EXP / p.decode("utf-8") for p in r.stdout.split(b"\0") if p]


def scan(path: pathlib.Path, names, nums, strs):
    """findings in one file: (line, kind, text)."""
    found = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for i, line in enumerate(text.splitlines(), 1):
        if EXEMPT in line:
            continue
        if MACHINE.search(line):
            found.append((i, "machine place", line.strip()[:100]))
        for n in names:
            if n in line:
                found.append((i, "folder name", line.strip()[:100]))
    if path.suffix == ".py" and STAGE3.match(path.name) and path.name != "conf.py":
        try:
            toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
        except (tokenize.TokenError, IndentationError):
            toks = []
        for t in toks:
            if t.type == tokenize.NUMBER:
                try:
                    v = float(t.string.replace("_", ""))
                except ValueError:
                    continue
                if any(v == float(n) for n in nums):
                    found.append((t.start[0], "parameter literal", t.line.strip()[:100]))
            elif t.type == tokenize.STRING:
                s = t.string.strip("\"'rbuf")
                if s in strs:
                    found.append((t.start[0], "parameter literal", t.line.strip()[:100]))
        # a copied class list: three or more class names as strings on one line
        for i, line in enumerate(text.splitlines(), 1):
            names_on_line = re.findall(r"[\"']([a-z]+)[\"']", line)
            if sum(1 for n in names_on_line if n in CLASSES) >= 3:
                found.append((i, "class list", line.strip()[:100]))
    return found


def check(target: pathlib.Path = EXP) -> int:
    nums, strs = registered_literals()
    names = {n for d in (EXP.name, target.name) for n in (d, re.sub(r"^\d+[a-z]?-", "", d))}   # with and without "06-"
    bad = 0
    for p in committed_files(target):
        if p.suffix not in CODE_SUFFIXES or not p.exists():
            continue
        for line, kind, txt in scan(p, names, nums, strs):
            print(f"{p.relative_to(target).as_posix()}:{line}: {kind}: {txt}")
            bad += 1
    print(f"{bad} finding(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "check":
        sys.exit(check(pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else EXP))
    if len(sys.argv) == 3 and sys.argv[1] == "get":
        print(local(sys.argv[2]))
        sys.exit(0)
    raise SystemExit(__doc__)
