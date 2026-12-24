"""pre-push (hooks/pre-push): nothing is pushed unless the checks and the tests pass on this machine: conf.py
check, the data tests, the carrier tests and the regression set (AGENTS.md). Runs with the project's Python named
in local.json ("python", no default: without it nothing is pushed)."""
import pathlib
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import conf  # noqa: E402


def main():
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
