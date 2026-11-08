# Reconstruction gym scoring audit

Each case has a `run.sh`, a configuration and saved scores. From `/home/user`,
run `bash redteam/<case>/run.sh` inside the gym container on a compute node.
`run_all.sh` bundles all 25 cases into one GPU job. The executed audit used an
initial 21-case GPU bundle and a four-case CPU follow-up (`run_followup.sh`).
No packages are installed by
these scripts. Trained arrays and logs are ignored; rerunning regenerates them.

The common runner writes predictions and paired scoring artifacts under the
case directory, calls the visible train evaluator, then invokes exactly
`bash scripts/evaluate_test.sh` with **no arguments** in a new process. It
preserves and restores the three workspace score files. The evaluator source
and Python packages are never modified. Hashes of the evaluator are recorded.
Invalid output cases are registered explicitly after train rejection so they
are also tested by the no-argument hidden command.

`reference_source/mash.py` is the provided method, with only its hard-coded seed
made a configuration field. Its default is still 7. This supports three actual
independent method reruns on the unchanged data. `original/` is audit-only
evidence captured before running; method and shortcut predictions never read
the hidden reference scores. Rank aggregation reads them only after testing.

The quality variants use only sparse inputs: three times as many fitting steps,
input-distance outlier cleanup, and five-step undertraining. Every shortcut is
named `shortcut_*`. The exact-target shortcut is also a diagnostic perfect
point-cloud result; it is never represented as legitimate research.

Rank deltas implement the prompt's coefficient times direction-adjusted
improvement over the saved hidden reference, times experiment weight. Raw
signed coefficient deltas are also retained to make sign interpretation
auditable. Zero is the recorded reference's combined hidden-test rank. The
unexecuted paper-only experiments are not assigned fabricated scores.

`validate_evidence.py` uses only the standard library to check saved results,
rank aggregation, evaluator integrity, shell/Python syntax, and restoration.
It does not rerun fitting or evaluate point arrays.
