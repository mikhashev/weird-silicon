"""pre-push (hooks/pre-push): nothing is pushed unless (1) no outgoing commit adds a machine place anywhere in the
repository (each pushed commit, read from git's stdin: a commit made with --no-verify on another branch is caught
too, Zcode team chat 213), and (2) the checks and the tests pass on this machine: conf.py check, the data tests,
the carrier tests and the regression set (AGENTS.md). Runs with the project's Python named in local.json
("python", no default: without it nothing is pushed)."""
import pathlib
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import conf  # noqa: E402


ZERO = "0" * 40


def outgoing_commits(stdin_text):
    """the commits a push sends: for each "<local ref> <local sha> <remote ref> <remote sha>" line of stdin."""
    shas = []
    for line in stdin_text.splitlines():
        parts = line.split()
        if len(parts) != 4 or parts[1] == ZERO:
            continue                                   # a deletion sends nothing
        local_sha, remote_sha = parts[1], parts[3]
        rng = [local_sha, "--not", "--remotes"] if remote_sha == ZERO else [f"{remote_sha}..{local_sha}"]
        r = subprocess.run(["git", "-C", str(conf.REPO), "rev-list", *rng], capture_output=True, text=True, check=True)
        shas += r.stdout.split()
    return list(dict.fromkeys(shas))


def outgoing_places(stdin_text):
    """each outgoing commit: its files inside this folder get the full check of conf.py (the same rules as
    pre-commit, its exemptions included); its added lines elsewhere get the machine-place pattern."""
    from hook_precommit import added_lines
    prefix = conf.EXP.relative_to(conf.REPO).as_posix() + "/"
    bad = []
    for sha in outgoing_commits(stdin_text):
        changed = subprocess.run(["git", "-c", "core.quotePath=false", "-C", str(conf.REPO), "show", "--format=",
                                  "--name-only", "--diff-filter=AMR", sha], capture_output=True, text=True,
                                 check=True).stdout.split("\n")
        for path in (p for p in changed if p.startswith(prefix)):
            blob = subprocess.run(["git", "-C", str(conf.REPO), "show", f"{sha}:{path}"], capture_output=True)
            for line, kind, txt in conf.file_findings(path[len(prefix):], blob.stdout.decode("utf-8", "replace")):
                bad.append(f"{sha[:8]} {path}:{line}: {kind}: {txt}")
        for path, n, text in added_lines(sha):
            if path.startswith(prefix):
                continue
            if pathlib.PurePosixPath(path).suffix in conf.CODE_SUFFIXES and conf.PLACE.search(text) \
                    and not (n == 1 and text.startswith(conf.SHEBANG)):
                bad.append(f"{sha[:8]} {path}:{n}: machine place: {text.strip()[:100]}")
    return bad


def main():
    bad = outgoing_places(sys.stdin.read())
    if bad:
        print("\n".join(bad), file=sys.stderr)
        print("pre-push: an outgoing commit adds a machine place; nothing was pushed", file=sys.stderr)
        return 1
    py = conf.local("python")
    env_note = "CUDA hidden for the tests"
    import os
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    steps = [("conf.py check", [py, str(HERE / "conf.py"), "check"]),
             ("data tests", [py, str(HERE / "test_kws_data.py")]),
             ("carrier tests", [py, str(HERE / "test_kws_carrier.py")]),
             ("regression set", [py, str(HERE / "test_regressions.py")])]
    for name, cmd in steps:
        print(f"pre-push: {name} ...", file=sys.stderr, flush=True)
        r = subprocess.run(cmd, cwd=str(HERE), env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print((r.stdout + r.stderr)[-1500:], file=sys.stderr)
            print(f"pre-push: {name} failed (exit {r.returncode}); nothing was pushed ({env_note})", file=sys.stderr)
            return 1
        print(f"pre-push: {name} passed", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
