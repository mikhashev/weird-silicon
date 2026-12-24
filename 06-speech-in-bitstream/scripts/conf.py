"""The one place that reads the stage 3 experiment's parameters and this machine's places (Mike, team chat 198;
his rule of team chat 234 on 2026-12-20: no machine paths and no scattered constants in code).

  settings.json   committed, next to scripts/: every parameter of the experiment.
  local.json      NOT committed (in .gitignore), next to settings.json: places on this machine. No defaults: a
                  missing file or key stops the script with the key's name. local.example.json lists the keys.

Paths inside the repository are found from this file's location, so no code names the experiment's folder.

  python scripts/conf.py check [DIR] [--staged]  scans the committed code of this folder for machine places, folder names and
                                 the experiment's parameters written as literals outside settings.json; exit 1
                                 on any finding.
  python scripts/conf.py get KEY prints a local.json entry (for shell scripts).
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
import subprocess
import sys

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
#
# What the check refuses (reviews: Zcode team chat 206, Anti 205):
#   machine place   a drive, a folder from the root (/home, /mnt, /Users ...), a UNC share, the home directory or a
#                   location variable read from the environment, the user's tilde, the DPC state folder
#   folder name     the experiment's folder, with or without its number
#   parameter       a number of settings.json written as a literal in stage 3 code, unless it is in GENERIC below;
#                   a count derived from settings (DERIVED); a string of settings.json (file names, the codec folder)
#   class list      a list, tuple or set with three or more class names, on one line or several; also in .json files
#   unreadable      a Python file that does not parse is a finding, never skipped
# The only exemption is the assignment of PLACE in this file (found by the parser, not by a comment marker).
# What it cannot see: values computed at run time (2026 * 10000 + 1224) and paths assembled from pieces; AGENTS.md.

PLACE = re.compile(
    r"(?<![\w$])[A-Za-z]:(?:\\\\|\\|/)(?!/)[\w.~-]+"
    r"|(?<![\w.:/}$)])/(?:home|Users|data|opt|srv|root|workspace|scratch|media|Volumes|mnt|c)/[\w.-]+"
    r"|\\\\[\w.$-]+\\"                                                   # a UNC share: \\server\
    r"|Path\.home\(|expanduser|expandvars|getcwd\(|\$\{?HOME\b|\$env:\w+"
    r"|%(?:USERPROFILE|LOCALAPPDATA|APPDATA|HOMEPATH|HOMEDRIVE|TEMP|TMP)%"
    r"|(?:environ|getenv)\W+(?:get\W+)?(?:HOME|USERPROFILE|LOCALAPPDATA|APPDATA|HOMEPATH|HOMEDRIVE|TEMP|TMP)\b"
    r"|(?<![\w/])~/[\w.]|\.dpc\b")

CODE_SUFFIXES = {".py", ".sh", ".html", ".js", ".json", ".ps1", ".bat"}
DATA_DIRS = ("results/", "data/", "phone/", "phone30/")          # recorded data, not code
NOT_CODE_JSON = {"settings.json", "local.example.json"}           # the parameters and the place-name template
# scripts of the closed stages 1 and 2 keep their internal constants: they are the record of what ran
# (machine places, folder names and class lists are still checked in them)
STAGE3 = re.compile(r"^(kws_.*|test_kws_.*|test_regressions|fingerprint_stage3|hook_.*)\.py$")
# numbers too common to mean a copied parameter: each with the reason it cannot be told apart
GENERIC = {
    0: "zero", 1: "one", 2: "two, halves", 3: "small count", 4: "small count", 5: "small count", 6: "small count",
    7: "small count", 8: "small count, bytes", 10: "decimal", 16: "a macroblock and an entry list: the H.264 spec",
    20: "a small round number (slice lengths, 1 << 20)", 64: "a power of two", 100: "percent", 128: "the middle of uint8 and the offset limit of the spec",
    0.5: "a half", 0.1: "a tenth", 0.01: "a hundredth",
}
DERIVED = {12: "the class count, len(conf.CLASSES)"}
GENERIC_STR = {"float32", "zeros", "strong_wolfe"}


def _leaves(d, out):
    for k, v in d.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict):
            _leaves(v, out)
        elif isinstance(v, list):
            out.extend(x for x in v if not isinstance(x, (list, dict)))
        else:
            out.append(v)
    return out


def registered_literals():
    vals = _leaves(S, [])
    nums = {float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)}
    nums -= {float(g) for g in GENERIC}
    n_in = S["features"]["n_mel"] * S["features"]["n_frames"]
    derived = dict(DERIVED)
    derived[n_in] = "n_mel * n_frames"
    derived[len(CLASSES) * n_in + len(CLASSES)] = "the parameter count of judge (B)"
    nums |= {float(k) for k in derived}
    words = set(S["hooks"]["commit_types"])                     # generic words, like the class names
    strs = {v for v in vals if isinstance(v, str) and v not in CLASSES and v not in GENERIC_STR and v not in words}
    return nums, strs


def tracked_files(target: pathlib.Path, staged: bool = False):
    """(relative path, text) of the files to check. This folder: its tracked files, read from the index when staged
    (what a commit would contain) or from the working tree; another folder (an old revision): every file."""
    if target.resolve() != EXP:
        for p in sorted(target.rglob("*")):
            if p.is_file():
                yield p.relative_to(target).as_posix(), p.read_text(encoding="utf-8", errors="replace")
        return
    # full names from the repository root, then this folder's prefix removed: inside a git hook GIT_DIR is set and
    # paths printed relative to the current folder would not be (the data folders were then checked as code)
    prefix = EXP.relative_to(REPO).as_posix() + "/"
    r = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "--full-name", "--", prefix], capture_output=True,
                       check=True)
    for full in (x.decode("utf-8") for x in r.stdout.split(b"\0") if x):
        if not full.startswith(prefix):
            continue
        rel = full[len(prefix):]
        if staged:
            b = subprocess.run(["git", "-C", str(REPO), "show", f":{full}"], capture_output=True)
            if b.returncode != 0:
                continue
            yield rel, b.stdout.decode("utf-8", errors="replace")
        elif (EXP / rel).exists():
            yield rel, (EXP / rel).read_text(encoding="utf-8", errors="replace")


def _place_lines(rel, tree):
    """line numbers of the PLACE assignment in conf.py: the only exemption."""
    if pathlib.PurePosixPath(rel).name != "conf.py" or tree is None:
        return set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PLACE" for t in node.targets):
            return set(range(node.lineno, node.end_lineno + 1))
    return set()


def _class_lists_py(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            names = [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
            if sum(1 for n in names if n in CLASSES) >= 3:
                yield node.lineno


def _class_lists_json(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _class_lists_json(v)
    elif isinstance(obj, list):
        if sum(1 for x in obj if isinstance(x, str) and x in CLASSES) >= 3:
            yield True
        for v in obj:
            yield from _class_lists_json(v)


def scan(rel: str, text: str, names, nums, strs):
    """findings in one file: (line, kind, text)."""
    found = []
    lines = text.splitlines()
    name = pathlib.PurePosixPath(rel).name
    tree = None
    if rel.endswith(".py"):
        try:
            tree = ast.parse(text)
        except SyntaxError as e:
            found.append((e.lineno or 0, "unreadable", f"does not parse: {e.msg}"))
    exempt = _place_lines(rel, tree)
    for i, line in enumerate(lines, 1):
        if i in exempt:
            continue
        if PLACE.search(line):
            found.append((i, "machine place", line.strip()[:100]))
        for n in names:
            if n in line:
                found.append((i, "folder name", line.strip()[:100]))
    if tree is not None:
        for ln in _class_lists_py(tree):
            found.append((ln, "class list", lines[ln - 1].strip()[:100]))
        if STAGE3.match(name):
            for node in ast.walk(tree):
                v = None
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
                    v = node.operand.value
                    v = -v if isinstance(v, (int, float)) and not isinstance(v, bool) else None
                elif isinstance(node, ast.Constant):
                    v = node.value
                if isinstance(v, bool) or v is None:
                    continue
                if isinstance(v, (int, float)) and float(v) in nums:
                    found.append((node.lineno, "parameter literal", lines[node.lineno - 1].strip()[:100]))
                elif isinstance(v, str) and v in strs:
                    found.append((node.lineno, "parameter literal", lines[node.lineno - 1].strip()[:100]))
    if rel.endswith(".json") and name not in NOT_CODE_JSON:
        try:
            if any(_class_lists_json(json.loads(text))):
                found.append((0, "class list", "a list of class names in a .json file"))
        except ValueError as e:
            found.append((0, "unreadable", f"not JSON: {e}"))
    return sorted(set(found))


def check(target: pathlib.Path = EXP, staged: bool = False) -> int:
    nums, strs = registered_literals()
    names = {n for d in (EXP.name, target.name) for n in (d, re.sub(r"^\d+[a-z]?-", "", d))}   # with and without "06-"
    bad = 0
    for rel, text in tracked_files(target, staged):
        if pathlib.PurePosixPath(rel).suffix not in CODE_SUFFIXES or rel.startswith(DATA_DIRS):
            continue
        for line, kind, txt in scan(rel, text, names, nums, strs):
            print(f"{rel}:{line}: {kind}: {txt}")
            bad += 1
    print(f"{bad} finding(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "check":
        args = sys.argv[2:]
        staged = "--staged" in args
        args = [a for a in args if a != "--staged"]
        sys.exit(check(pathlib.Path(args[0]).resolve() if args else EXP, staged))
    if len(sys.argv) == 3 and sys.argv[1] == "get":
        print(local(sys.argv[2]))
        sys.exit(0)
    raise SystemExit(__doc__)
