# autoresearch — Mamba-3 with an RF-neuron state

This is an experiment in autonomous research. You, the agent, turn the SSM hidden state of a
trained Mamba-3 (SISO, 187M, WikiText-103) into resonate-and-fire (RF) neurons, find the best way
to fine-tune that model one experiment at a time, and then train the final model. One GPU
(RTX 5090, 32 GB).

**There is no human in the loop.** Nobody will answer a question or approve a step. Read this
file, set up, start, and keep going until the process is killed. Where this file is silent, take
the simplest option, log the decision as a `#` line in `results.tsv`, and continue.

## The idea

In Mamba-3, every pair of state rows that turns is one complex number h = x + iy that fades and
turns at each token: an RF neuron. Mamba-3's code hides this. It lets the stored state only fade
and turns B and C by the total angle instead. Here the state itself fades and turns, and each
neuron becomes a textbook RF neuron:

1. **Complex state; fade and turn applied to the state.** For each token, Mamba-3 computes the
   fade A_t < 0, the step Δ_t and the angle. The turn speed is ω_t = π·tanh(angle_t), and the
   turn per step is θ_t = ω_t·Δ_t. Each neuron is multiplied by λ_t = e^{A_t·Δ_t}·e^{−iθ_t}
   (the sign that `rfscan.py` uses). B and C are never turned by the total angle. A token-driven
   extra turn is allowed (see "Ideas").
2. **Real input, into x only.** B is one real number per neuron, and B's y-part is exactly 0, so
   the input pushes only x. Mamba-3's trapezoid keeps both of its input terms, with this real B:

   `h_t = e^{−iθ_t}·(α_t·h_{t−1} + β_t·B_{t−1}·v_{t−1}) + γ_t·B_t·v_t`

   with α_t = e^{A_t·Δ_t}, β_t = (1 − μ_t)·Δ_t·α_t, γ_t = μ_t·Δ_t and μ_t = sigmoid(trap_t).
   v_t is the token's input value (`x` in Mamba's code).
3. **Spikes on x only.** Each complex neuron fires on its real part; y never fires. The rows that
   never turn (rows 64–127 of each head) are plain real, LIF-like neurons that fire on their own
   value.
4. **No reset.** A spike never changes h. The state evolves exactly as it would without spikes,
   and a spike is a reading of x at that token.
5. **The output reads spikes only: y = C·s.** C is one real number per neuron (C's y-part = 0),
   and no dense state value reaches the output. Mamba-3's D·v skip, the gate z, out_proj, the
   MLP and everything else outside the SSM state stay as they are.

**Spikes are ternary: −1, 0 or +1, never larger whole numbers.** A neuron sends +1 when u > thr,
−1 when u < −thr, and 0 otherwise. Here u is x for a complex neuron and the row value for a real
one, and thr is the neuron's threshold. The readout may scale a spike by a learned per-neuron
weight w that is the same for every token, so a neuron adds C·w·n to y with n ∈ {−1, 0, +1}.
w is a weight, not part of the spike. In `rfscan.py` this is `kind="ter"`, with w = `gain`.

The trained Mamba-3 uses the y-parts of B and C, and its output reads y. Removing them costs
something at first, and fine-tuning has to win it back. This study measures how much it costs
and how much fine-tuning recovers.

## Where things live

**This folder** is `~/Desktop/spiking_mamba3/autoresearch/rf_complex_state/` (the folder that
holds this file). Everything you create or write lives here. There is no git: the copies in
`runs/` and `best/` replace it.

- `program.md` — this file. Read-only.
- `rf_train.py` — you create it (Setup 4). The file you change in the loop.
- `rf_check.py` — you create it (Setup 5). The test that the model really is the RF form above.
- `rf_scan_rf.py` — optional: your own copy of the kernel, if you change it. Never give a file
  the name of one in the earlier study (`rfscan.py`, `rfstate.py`, …), because it would shadow
  that file on `sys.path`.
- `results.tsv`, `long_results.tsv`, `REPORT.md`, `run.log`, `runs/`, `best/`, `long/`.

**Read-only inputs.** Read them and import from them, but never write into them.

- The earlier study, `~/Desktop/spiking_mamba3/autoresearch/rf_state_study/` (add it to `sys.path`):
  - `common.py` — `build_model()` loads the start weights `weights/mamba3-siso-187m`. This is a
    dense Mamba-3 SISO, 187M, with 12 layers. Each layer has 24 heads × 128 state rows × 64
    columns. Per head, rows 0–63 are 32 turning pairs, stored as (x, y) = (even row, odd row);
    rows 64–127 never turn. The file also has `tokens(split)`, `random_batch(...)` and
    **`evaluate(model)`, the fixed metric** (full validation split, 2048-token windows).
  - `rfstate.py` — `prep(m, u)` gives the knobs for each token as
    `(z, x, q, k, ADT, DT, lam, theta)`, where `k` = B, `q` = C, `lam` = μ and `theta` = θ.
    It also has `RFStateMixer`, the PyTorch path used for calibration.
  - `rfscan.py` — `rf_scan(...)`, the fused Triton forward and backward of the turning state with
    spikes. It turns the state at every step and uses `k` and `q` raw, which are exactly the
    dynamics of item 1. Its `kind` is dense, bin, ter or ml; this study uses `ter` (−1/0/+1).
    `rm` is a row mask that silences rows, and `reset` is a flag.
  - `rfkernel.py` — `KernelMixer` (`rf_scan` as a Mamba-3 mixer; `where="A"` silences the y rows,
    so only x and the non-turning rows reach the output), `install_kernel` and `kernel_stats`.
  - `zeroshot.py` — `calibrate(model, mixers, c, kind)` sets per-neuron thresholds from state
    statistics.
  - `finetune.py` — the earlier training loop (AdamW, cosine LR, 8 × 2048 tokens per step, bf16
    autocast, grad clip 1.0, optional distillation from the dense model). Start `rf_train.py`
    from it.
  - `test_rfscan.py` — kernel-versus-reference tests, a model for `rf_check.py`.
  - `logs/finetune.jsonl` — every earlier result (see "Reference points").
- The repo `~/Desktop/spiking_mamba3/` (model code in `src/`), the data in `data/wikitext103/`
  (WikiText-103, Llama-3.1 tokenizer) and the Python at `~/Desktop/spiking_mamba3/.venv/bin/python`.

**What the RF form changes in the earlier code:** there, B's y-part (`k` at rows 1, 3, …, 63) is
not zero. Zero it, and also C's y-part (`q` at the same rows), right after `prep`. Use a mask,
not an in-place write, and apply it in both the kernel path and the calibration path.

## Setup (do it yourself, then start — no confirmation)

1. List this folder and the read-only locations. Read `common.py`, `rfstate.py`, `rfscan.py`,
   `rfkernel.py`, `zeroshot.py` and `finetune.py` in full.
2. Check the GPU with `nvidia-smi`. Other jobs may share this machine:
   - Never kill, pause or touch a process you did not start.
   - Never touch the tmux sessions `mamba3-187m`, `resonate_fire` and `soft-reset-lif`.
   - If a compute process you did not start (`nvidia-smi --query-compute-apps=pid,used_memory
     --format=csv`) holds more than 4 GB, wait 10 minutes and check again. Log each wait as a
     `#` line.
   - Run only one job on the GPU at a time.
3. Create `results.tsv` and `long_results.tsv` with their headers. Then add `#` lines with the
   start time, the GPU, and the torch and triton versions.
4. Write `rf_train.py`, starting from `finetune.py`. Put the settings as constants at the top
   (no command-line arguments). It must:
   - Copy this block exactly and never change it:
     ```python
     # ---- FIXED: do not change ----
     STEPS = 400          # optimizer steps per experiment
     BATCH_SEQS = 8       # sequences per optimizer step (micro-batching is free)
     SEQ_LEN = 2048
     SPIKES = "ter"       # spikes are -1, 0, +1 only
     LONG_STEPS = 3000    # steps of a long run
     # start weights: build_model(); metric: evaluate(model), once, at the end
     ```
   - Load the start weights with `build_model()`, then set up the model by the constant `MODE`:
     - `"dense"` — the original model, untouched (reference R0).
     - `"rf_dense"` — the RF form without spikes (`kind="dense"`; the output reads x and the real
       rows directly). This is reference R1.
     - `"rf"` — the RF form with ternary spikes. This is the model being optimised.

     The RF modes use `KernelMixer(where="A", reset=False)` in all 12 layers, plus the B and C
     masks.
   - Call `rf_check.quick()` (see step 5) on the installed mixer before training.
   - Train for STEPS steps, call `evaluate(model)` once, and print the summary block (see
     "Output format"). With `LONG = True`, train for LONG_STEPS steps instead, save the state
     dict to `model.pt` in the folder named by `OUT_DIR`, and also evaluate the test split.
5. Write `rf_check.py`: a plain PyTorch loop over tokens, using complex numbers, written directly
   from items 1–5 of "The idea", with the same straight-through rule as the mixer.
   - Test it on a small random problem (for example batch 2, 64 tokens, 2 heads, 16 rows of which
     4 are turning pairs, and 8 columns).
   - Compare it in fp32 with your mixer's SSM output (before out_proj). The forward max relative
     error must be < 1e-4. The gradient cosine must be ≥ 0.999 for v, B, C, the fade, the angle
     and the thresholds.
   - Also check that (a) changing B's or C's y-part changes nothing, and (b) the state with
     spikes equals the state without spikes.
   - `quick()` runs these checks in seconds and returns pass or fail.

   Run `rf_check.py` now; it must print `rf_check: pass`. After it passes, edit it only to fix a
   bug in it, and log why.
6. Run the three references with the FIXED budget, in this order:
   - R0: `MODE="dense"`.
   - R1: `MODE="rf_dense"`.
   - R2: `MODE="rf"` with ternary spikes and calibration c = 0.75 (the earlier study's ternary
     setting).

   Log them with status `ref`. R2 is the baseline of the search.
7. Copy `rf_train.py` (and `rf_scan_rf.py`, if you made one) into `best/`. Write a first
   `REPORT.md`. Start the loop.

## Experimentation

Each experiment fine-tunes for **400 steps of 8 × 2048 tokens** (6.6M tokens), then evaluates once
on the full validation split. Expect about 8–15 minutes per experiment; the earlier study's
kernel trained at about 9–17k tokens/s. Run it as:

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ../../.venv/bin/python rf_train.py > run.log 2>&1`

**What you CAN change** (in `rf_train.py`, and in `rf_scan_rf.py`):
- **The spike settings (the spikes themselves stay −1/0/+1):** the thresholds (calibration
  constant c, learnable or fixed, per neuron or shared, recalibrated during training); the readout
  weight w (learned, fixed, or tied to the threshold); the surrogate gradient (shape and width).
- **How the y-parts of B and C disappear:** zero from step 0, faded to zero during the run, or a
  frame rewrite at step 0 (see "Ideas"). The evaluated model must have them exactly 0.
- **The training recipe:**
  - LR, warmup, schedule, weight decay, clipping and micro-batch.
  - Which parameters train, and separate LRs for parameter groups.
  - Distillation from the dense start model (KL on logits). Its extra cost is your run time.
  - A curriculum, such as training without spikes for the first steps and then switching the
    ternary spikes on.

  Whatever you change, the evaluated model must be the full RF form with ternary spikes.
- **The kernel**, for speed, in your own copy, as long as `rf_check` passes. The budget is counted
  in steps, so speed buys more experiments, not a better metric.

**What you CANNOT do:**
- Break "The idea" in the evaluated model. That means no turning of B and C by the total angle,
  no non-zero y-part of B or C, no spike on y, no reset, no dense state value in the output, and
  no spike value other than −1, 0 or +1. A run whose summary does not say `rf_check: pass` is
  `invalid` and never counts.
- Change the FIXED block, `evaluate`, the data or the start weights. Load no other checkpoint.
  Never use the test split for a decision; only long runs report it.
- Write outside this folder, install packages or download anything.

**The goal: the lowest `val_ppl` of `MODE="rf"` after 400 steps.** Runs within 0.05 of each other
are a tie. In a tie, prefer the lower `spike_rate`, then the simpler code.

**Simplicity criterion.** All else equal, simpler is better. A tiny gain that adds ugly code is
not worth it, and an equal result with less code is a win.

**VRAM** is a soft limit: stay under 28 GB. The earlier study peaked at about 15 GB.

## Output format

`rf_train.py` ends by printing this block:

```
---
mode:            rf
val_ppl:         16.123456
val_loss:        2.780252
spike_rate:      0.4512
spikes:          ternary
rf_check:        pass
steps:           400
train_minutes:   7.3
total_minutes:   9.8
peak_vram_gb:    15.2
```

`spike_rate` is the fraction of neuron-steps that send a spike (+1 or −1), counted over the
validation split as `kernel_stats` counts it. Read the result with:

`grep "^mode:\|^val_ppl:\|^spike_rate:\|^rf_check:\|^peak_vram_gb:" run.log`

## Logging

`results.tsv` is tab-separated, with one row per run, and rows are never overwritten:

```
run	mode	val_ppl	spike_rate	memory_gb	status	description
```

`run` is a three-digit id, the same as its folder in `runs/`. `status` is `ref`, `keep`, `discard`,
`crash` or `invalid`. Crashes get zeros in the number columns. Example (the numbers are made up):

```
run	mode	val_ppl	spike_rate	memory_gb	status	description
001	dense	15.010000	0.0000	13.6	ref	R0 dense Mamba-3
002	rf_dense	15.900000	0.0000	14.9	ref	R1 RF form, no spikes
003	rf	19.200000	0.4600	15.1	ref	R2 RF form, ternary, c=0.75
004	rf	18.950000	0.4400	15.1	keep	learnable thresholds, own LR x5
005	rf	0.000000	0.0000	0.0	crash	frame rewrite, shape bug (attempt 1 of 3)
```

`runs/<id>/` holds the exact files of that run plus its `run.log`. A run that is not logged did
not happen.

Rewrite `REPORT.md` (do not append to it) after every new best, after every long run, and at least
every 6 hours. It contains:
1. R0, R1, R2, the best short run and the best long run (val, test, spike rate), side by side.
2. The best recipe in plain words: what it changes compared with R2, and why you think it works.
3. The long runs: where each checkpoint is, the exact command that reproduces it, and how to load it.
4. The five most informative failures and what they taught.
5. What is running now.

## The experiment loop

LOOP FOREVER:

1. Check the GPU (Setup 2). Pick one idea.
2. Edit `rf_train.py` (and `rf_scan_rf.py`). If you touched the mixer or the kernel, run
   `rf_check.py` first and fix things until it passes.
3. Copy the edited files to `runs/<id>/`.
4. Run: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ../../.venv/bin/python rf_train.py > run.log 2>&1`.
   Redirect everything. Never use tee, and never read the training log into your context.
5. Read the result: `grep "^mode:\|^val_ppl:\|^spike_rate:\|^rf_check:\|^peak_vram_gb:" run.log`.
6. If the grep is empty, the run crashed. Read `tail -n 50 run.log`, fix simple bugs (shape, dtype,
   typo) and re-run under a new id. After three attempts on one idea, log `crash` and restore the
   files from `best/`.
7. Copy `run.log` into `runs/<id>/` and add the row to `results.tsv`.
8. If `rf_check: pass` and the run beats the best kept run, mark it `keep` and copy its files to
   `best/`. A run beats the best one if its `val_ppl` is lower by more than 0.05, or if it ties
   (within 0.05) with a lower `spike_rate` or simpler code. Otherwise mark it `discard` (or
   `crash` or `invalid`) and restore the files from `best/`.
9. If a long run is due (next section), run it now.

**Timeout.** A short run should take 8–15 minutes. Kill it after 30 minutes and log it as `crash`
with "timeout" in the description. A long run takes about an hour; kill it after 3 hours.

## Training the model (long runs)

The search exists to train one good RF model. A long run is the current `best/` recipe with
`LONG = True` (LONG_STEPS = 3000 steps, about 49M tokens) and nothing else changed. Write it to
`long/<id>/` (files, `run.log`, `model.pt`), log it in `long_results.tsv` (the same columns plus
`test_ppl`), and report it in `REPORT.md`.

Run a long run at these moments:
1. **The first time:** when 25 experiments have been logged after R2, or when 6 hours have passed
   since setup, whichever comes first. Just before it, run R0 (`MODE="dense"`) once with
   `LONG = True`, as the dense comparison.
2. **After that:** whenever the best short-run `val_ppl` has improved by at least 0.2 since the
   recipe of the last long run.

Keep a copy of the best long run's `model.pt` at `long/best/model.pt`. After a long run, go back to
the loop.

## NEVER STOP, NEVER ASK

Once setup is done, do not pause to ask whether to continue, whether a result is interesting, or
whether this is a good place to stop. Nobody is watching, and a question leaves the GPU idle.
Decide, log the decision and continue.

If you run out of ideas:
- Re-read "The idea" and the read-only code.
- Look at `logs/finetune.jsonl` again.
- Combine near-misses, or push the idea that almost worked.
- Try something more radical within the rules.

The loop runs until the process is killed. Only `results.tsv`, `long_results.tsv`, `runs/`,
`long/` and `REPORT.md` will be read — not your messages.

At 8–15 minutes per run, that is 4–7 experiments an hour and about 40 in a night, plus the long
runs.

## Reference points (earlier study, same data and evaluation, other budgets)

These are for orientation only: the runs used complex B and C, and other step counts. All are
no-reset runs, and the −1/0/+1 runs used c = 0.75. The names are as in `logs/finetune.jsonl`.

| name | steps | what | val_ppl |
|---|---|---|---|
| ft_dense_s0 | 200 | dense Mamba-3 | 15.42 |
| ft_Bter075_s0 | 200 | spikes on x and y, −1/0/+1 | 18.57 |
| ft_PNter075_s0 | 200 | spikes on the mix that C reads, −1/0/+1 | 18.62 |
| ft_Ater075_s0 | 200 | spikes on x only, −1/0/+1 | 19.62 |
| ft_Abin05_s0 | 200 | spikes on x only, 0/1 | 28.64 |
| fd_dense_s0–s2 | 1000 | dense Mamba-3 | 14.43–14.49 |
| fl_Bter075_s0–s2 | 1000 | spikes on x and y, −1/0/+1 | 15.95–16.01 |
| fl_PNter075_s0 | 1000 | spikes on the mix that C reads, −1/0/+1 | 16.00 |

The gap between "x only" (19.62) and "x and y" (18.57) comes mostly from the part of the output
that C read from y. Making B and C real is meant to remove the need for that part.

## Ideas to start from

A cold start, not a plan:

- The calibration constant c ∈ [0.5, 1.25]; it sets how often the neurons fire.
- Learnable thresholds with their own LR; recalibration after the first 50–100 steps.
- The readout weight w: learned per neuron, or tied to the threshold (w = g·thr with g ∈ {1, 2},
  like the earlier study's `gm`).
- The surrogate gradient: its width (`sig`) and its shape (`ALPHA` in `rfscan.py`).
- How the y-parts go: a hard zero, a linear fade to zero over the first 25–50 % of the steps, or
  a frame rewrite:
  - Write each neuron in a frame turned by an angle φ_t. This adds an extra turn of φ_{t−1} − φ_t
    per token, which is token-driven and therefore allowed.
  - With φ = the angle of the original complex B, B becomes exactly real. The input stays exact,
    but reading only x then loses C's rotated y-part.
  - With φ = the angle of C, C becomes exactly real. The readout stays exact, but B's rotated
    y-part must then go.
  - B and C are both real only when their angles agree, and training may learn that.
- Distillation from the dense start model, with a KL weight of 0.5–2.
- Ternary spikes switched on only after the first N steps.
- An LR between 1e-4 and 5e-4, and a higher LR for `in_proj`, where B and C come from.