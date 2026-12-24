# Kaggle ARC Prize Submission Checklist

Goal: take the winning genome (h96-final), run the CHALLENGE protocol over the
Kaggle competition's eval tasks, and upload a valid `submission.json` before the
deadline.  Status of each item is marked [x] done / [ ] TODO / [!] verify.

--------------------------------------------------------------------------
## 0. RULES & FORMAT (do this FIRST — it gates everything)
--------------------------------------------------------------------------
[x] Submission schema CONFIRMED from the competition rules (2026-12-22):
    The file is `submission.json` — a JSON object keyed by task_id:
        { "<8-hex task id>": [ {"attempt_1": [[c,...],...], "attempt_2": [...]}, ... ] }
      - each predicted output is a 2-D list of integer colours (TRUE unpadded
        grid, no zero-padding to 30x30);
      - a task with multiple test inputs gets ONE dict per test input, in the
        SAME order as the corresponding test inputs;
      - BOTH "attempt_1" and "attempt_2" must be present for every output,
        even with only one prediction (we duplicate the single prediction);
      - EVERY task_id in the eval set must appear.
    kaggle_submit.write_submission() now emits exactly this schema.
[x] Multi-test-input handling FIXED (was the top correctness bug): the main
    loop now predicts once per test input (test_index) instead of only the
    first — 49/120 eval tasks have >1 test input and would have been
    under-predicted before this fix.

[!] Confirm WHICH dataset version is the competition eval set.
    kaggle_submit.py loads version="kaggle2025".  Confirm the live competition
    uses kaggle2025 (vs kaggle2024 / a held-out final phase) and that the eval
    split is the right one.

[!] Confirm the deadline and whether there are multiple submission phases
    (public vs private leaderboard, rolling vs final deadline).

--------------------------------------------------------------------------
## 1. MODEL & PROTOCOL (lock these down before the big run)
--------------------------------------------------------------------------
[x] Genome: h96-final  (genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl)
    - gated d48/h4/L2, grid 30, cppn hidden 96.
[x] .pkl vs .pkl.ckpt RESOLVED: use ...h96_s0.pkl (the FINAL genome), the same
    one the 20-task challenge-protocol eval run used.  kaggle_submit.py now
    defaults to it explicitly.
[x] Protocol = CHALLENGE protocol (adapt on ALL train demos, query = real test
    input).  kaggle_submit.make_test_episode already matches
    ARCStore.make_challenge_episode (no demo cap, real test query).
[x] Adaptation: 300 Adam steps, lr 0.01 (matches eval protocol).
[!] Scoring is exact-match for the challenge, but Kaggle scores whatever the
    rules say (often cell accuracy or a cost-adjusted score).  We only need to
    PRODUCE predictions, not score them — but confirm the metric so we know
    how much accuracy matters vs. just producing a well-formed grid.

--------------------------------------------------------------------------
## 2. DATA PIPELINE CHECKS
--------------------------------------------------------------------------
[!] arckit.load_data(version="kaggle2025") returns the eval tasks.  Verify:
      [ ] every eval task has >=1 train pair (make_test_episode raises if none)
      [ ] every eval task has >=1 test INPUT (raises if none)
      [ ] task ids in the eval set match the ids Kaggle expects in submission
[!] Grid-size guard: the model is fixed at grid_size=30.  If any eval task has
    a grid >30, _grid_to_tensor will pad/truncate — confirm how the competition
    expects oversized grids handled (the eval pool was filtered to <=30, but the
    Kaggle set may differ).  Add a filter/assert if needed.
[x] Multi-test tasks: FIXED.  The main loop now emits one prediction per test
    input (in test-input order) via make_test_episode(test_index=ti), matching
    the confirmed schema.  49/120 eval tasks have >1 test input; before this
    fix only the first was predicted.

--------------------------------------------------------------------------
## 3. SMOKE RUN (small, before the full run)
--------------------------------------------------------------------------
[ ] Run with --limit 3 on the real kaggle2025 eval set:
      .venv/bin/python experiments/kaggle_submit.py --limit 3 \
          --out submissions/_smoke.json
    Check: valid JSON, each task_id maps to a list with one dict per test
    input, every dict has both attempt_1 and attempt_2, grids are 2-D int
    lists, no crashes, runtime per task is sane.
[ ] Eyeball 1-2 smoke predictions vs the task's train pairs for plausibility
    (not correctness — test outputs are unknown — but sanity that it's not
    all-zeros / garbage).

--------------------------------------------------------------------------
## 4. FULL RUN
--------------------------------------------------------------------------
[ ] Run the full eval set on GPU:
      .venv/bin/python experiments/kaggle_submit.py --out submissions/submission.json
    Time estimate: ~3 min/task under contention; multi-test-input tasks cost
    more (one adaptation per test input).  If the eval set is ~100+ tasks this
    is several hours; run it as a background job with completion notification.
    The parallel shard runner (experiments/eval_parallel_shards.py) is built
    and accuracy-verified but only helps when the GPU has headroom — check
    nvidia-smi util first.
[ ] Log progress; the script prints every 10 tasks.
[ ] If it crashes mid-run, make it resumable OR just re-run (predictions are
    deterministic given seed 0).  Currently NOT resumable — consider adding a
    resume that skips task ids already in the output JSON.

--------------------------------------------------------------------------
## 5. VALIDATE BEFORE UPLOAD
--------------------------------------------------------------------------
[ ] Valid JSON that parses (json.load test).
[ ] Task count == number of eval tasks; every eval task_id present exactly once.
[ ] Every task maps to a LIST with one dict per test input, in test-input order.
[ ] Every dict has BOTH attempt_1 and attempt_2 (duplicate is fine).
[ ] Each attempt is a 2-D list of ints in 0-9, matching the TRUE (unpadded)
    output grid shape for that test input.
[ ] Dry-run / sample submission: if Kaggle offers a sample submission, diff the
    structure against ours (key order, nesting, attempt naming).

--------------------------------------------------------------------------
## 6. UPLOAD & CONFIRM
--------------------------------------------------------------------------
[ ] Upload submission.json to the competition.
[ ] Confirm the leaderboard accepts it (no format-rejection email/banner).
[ ] Record the public score if/when available.
[ ] Save the exact genome + script version + git commit used, so the result is
    reproducible (tag the genome file with the commit that produced it).

--------------------------------------------------------------------------
## OPEN RISKS / UNKNOWNs (resolve before trusting the submission)
--------------------------------------------------------------------------
[x] Submission schema: CONFIRMED (submission.json, attempt_1/attempt_2, one
    dict per test input).  Writer matches it.
[x] Multi-test-input under-prediction: FIXED (predict per test input).
[x] .pkl vs .pkl.ckpt: RESOLVED (use the final .pkl).
[!] Dataset version: still need to confirm the live competition eval set is
    kaggle2025 (and the right eval split).
[!] Runtime: full run may exceed available wall-clock if not backgrounded /
    parallelised; the GPU is currently saturated by other evals.