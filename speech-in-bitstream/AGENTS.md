# Rules for agents working in speech-in-bitstream

## A fix is accepted by its diff and a regression test, never by a claim

(Mike, DPC Research team chat 183 and 184, 2026-12-24.)

1. Every fix comes with **its diff** and **a regression test**.
2. The test must **first catch the error on the old code** (the commit before the fix), and **then pass on the
   fixed code**. A test that passes on both was never shown to test anything; it does not count.
3. Run both sides and keep the output: `python scripts/test_regressions.py` extracts each revision with
   `git archive` into its own temporary tree and runs the same check on both, each in its own process, on
   synthetic data. A check exits 0 when the property holds, 10 when it is violated, anything else when the check
   itself broke. Required: old → 10, new → 0. Save the run output under `results/regressions/`.
4. A check that breaks (any exit code other than 0 or 10) is a **failure of the test**, never a pass: fix the
   check, rerun, and say in the report that it broke.
5. A check with no old error to catch is allowed only if the table says so explicitly ("not a regression pair").

Properties that must stay covered (each was a real error, outside review, team chat 177):

| property | caught on |
|---|---|
| QAT really runs: some training forward uses the exact integer arithmetic | `train22b.py` at `123a95a` |
| the untrained network (epoch / step 0) is a checkpoint candidate | `train22b.py` at `123a95a`, `kws_train.py` at `5d52f9d` |
| a failed required check exits non-zero | `step30b.py`, `baseline.py` at `123a95a`; `kws_exact.py` at `5d52f9d` |
| judge (B) exits non-zero when its chosen lambda did not converge | `kws_judge_b.py` at `7b1601a` |

## Related rules from the same review

- **A result is named after what actually ran.** Before a number closes a step, compare the run's real command
  line (the `.sh` or argv) with the pre-registered procedure and say which registered steps did not run. A review
  of a training result reads the settings first, then the numbers.
- **Runs leave their trace in the repository.** Every run on data commits its command line, log and result JSON
  under `results/`; weights may stay outside with their sha256 recorded.
- **Gates fail loudly.** Every gate script exits non-zero on a failed required check; PASS, FAIL and SKIP are
  distinct, and SKIP is only for a path that could not run at all and is optional by declaration.
- **Nothing runs on data or on the GPU without Mike's explicit word in the chat** for that step; the test part is
  read once, in the final step, by a script that refuses without `--open-test`.
