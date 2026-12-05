# autoresearch — From an RF-neuron state to a fully spiking Mamba-3 with token-driven timesteps

This is an experiment in autonomous research on one GPU (RTX 5090, 32 GB). You, the agent, take a
trained Mamba-3 (SISO, 187M, WikiText-103) through four stages. Each stage makes more of the network
spiking, measures what that costs, and hands its best model to the next stage:

| stage | what becomes spiking | neuron | question |
|---|---|---|---|
| 1 | the SSM state: 100 % RF neurons, against 50 % | RF, spikes −1/0/+1 on x | Is an all-RF state better than the half-RF state? |
| 2 | + B and C | PLIF, 1 timestep | What do spiking B and C cost? |
| 3 | + the inputs of in_proj, out_proj and the MLP | PLIF, 1 timestep | What does a fully spiking network cost? |
| 4 | the number of PLIF timesteps per token comes from the token | PLIF, 1 to T_MAX timesteps | Do more timesteps for hard tokens beat the same average spent evenly? |

**The final goal:** a fully spiking network that gives hard tokens more PLIF timesteps (more precise
values, a better prediction) and gives easy tokens and fillers fewer.

**There is no human in the loop.** Nobody will answer a question or approve a step. Read this file,
set up, start, and keep going until the process is killed. Where this file is silent, take the
simplest option, log the decision as a `#` line in `results.tsv`, and continue.

## Words used in this file

- **RF neuron (the state).** Its exact rules are in the next section, "The RF neuron — exact
  rules". Follow them literally, in every stage.
- **PLIF neuron with T timesteps.** A parametric leaky integrate-and-fire neuron
  (`PLIFRate` in `~/Desktop/spiking_mamba3/src/spiking_mamba3.py`, a SpikingJelly
  `ParametricLIFNode`):
  - for each token, its membrane starts at 0;
  - it sees the token's value T times, sends 0 or 1 at each timestep, and passes on its spike count
    divided by T;
  - **with T = 1 it is a step function**: it sends 1 when its input divided by τ passes the
    threshold, and 0 otherwise. The time constant τ only matters from T = 2 on.
- **The sites** (where a neuron sits in a block):
  - **B**: the B values that write into the state, one per head and row, after B's norm and per-head
    bias (`k` in `rfstate.prep`);
  - **C**: the C values that read the state's spikes (`q` in `rfstate.prep`);
  - **IN**: the input of `in_proj` (the block's normalized input);
  - **OUT**: the input of `out_proj` (after the gate);
  - **MLP**: the inputs of the MLP's two linear layers.
- **What stays float in every stage:** the embeddings, the LM head, the norms, the residual stream,
  the math that turns in_proj's output into Δ, A and the angle, the gate, the D·v skip, and the RF
  neurons' membrane (the state).
- **Spike rate.** For RF neurons: the fraction of neuron-steps that send +1 or −1. For PLIF neurons:
  the fraction of neuron-timesteps that send 1. Report every site separately.
- **Mean T.** The average number of PLIF timesteps per token (1 in stages 1–3).

## The RF neuron — exact rules (follow them literally)

The SSM state of every layer is made of RF neurons. These rules hold in every stage. Stages 2–4 only
change where B, C and the other inputs of the block come from. They never change these rules.

**1. The layout of one head.**

- The state of one head is a table of 128 rows × 64 columns, kept in fp32. A column is one of the
  head's 64 input channels. v_t[col] is that channel's input value at token t (`x` in Mamba's code).
- **ROPE = 0.5:**
  - rows 0–63 hold 32 pairs, and pair k is (x row, y row) = (row 2k, row 2k+1). Each pair × column
    is one RF neuron, with two numbers, x and y;
  - rows 64–127 are fade-only neurons, with one number u per row × column.
- **ROPE = 1.0:** rows 0–127 hold 64 pairs, (row 2k, row 2k+1). There are no fade-only rows.
- At the first token of a sequence, every x, y and u is 0, and there is no previous input.

**2. The numbers each token gives** (from in_proj, as `rfstate.prep` computes them). For head h and
token t:

- **Δ_t > 0** (the step) and **A_t < 0** (the fade rate): one of each per head.
- **α_t = exp(A_t·Δ_t)**: the fade, meaning how much of the state is kept.
- **μ_t = sigmoid(trap_t)**, **β_t = (1 − μ_t)·Δ_t·α_t** and **γ_t = μ_t·Δ_t**: the weights of the
  previous and the current input (Mamba-3's trapezoid rule).
- **θ_t[k] = Δ_t·π·tanh(angle_t[k])**: the turn of pair k in this step. There is one angle per pair
  per token, shared by all heads and all 64 columns. Each head scales it by its own Δ_t.
- **B_t[row] and C_t[row]**: one real number per head and row.
  - **For every pair, B and C of the y row are exactly 0.** Use a mask; never just train them toward 0.
    So the input enters only x, and the output reads only x.
  - In stage 1, B and C are the real values from `prep` (with the y-row mask). From stage 2 on, they
    are the PLIF outputs (0 or 1, times a fixed per-row scale if one is used), still with the y-row
    mask.

**3. The update of one pair neuron** (row pair k, column col) at token t. Let in_t = B_t[x row]·v_t[col]
be the current input, and in_{t−1} the previous token's input (0 at the first token).

```
p   =  α_t·x_{t−1} + β_t·in_{t−1}             # fade x, then add the previous input to x
q   =  α_t·y_{t−1}                            # fade y (y never gets input)
x_t =  cos θ_t·p + sin θ_t·q + γ_t·in_t       # turn, then add the current input to x
y_t = −sin θ_t·p + cos θ_t·q                  # turn
```

- This is the complex update h_t = e^{−iθ_t}·(α_t·h_{t−1} + β_t·in_{t−1}) + γ_t·in_t, with
  h = x + iy. The sign e^{−iθ} is the one `rfscan.py` uses.
- The fade and the turn act on the state itself, at every token.
- The previous input is turned together with the state. The current input is added after the turn.

**4. The update of one fade-only neuron** (ROPE = 0.5, rows 64–127), with in_t = B_t[row]·v_t[col]:

```
u_t = α_t·u_{t−1} + β_t·in_{t−1} + γ_t·in_t   # no turn
```

**5. The spike.** Each neuron has a threshold thr > 0.

```
s_t = +1 if x_t > thr,  −1 if x_t < −thr,  0 otherwise     # pair neuron: from x only
s_t = +1 if u_t > thr,  −1 if u_t < −thr,  0 otherwise     # fade-only neuron
```

- y is never checked, however large it is.
- The spike is only ever −1, 0 or +1.
- In training, the forward pass uses exactly this rule. The backward pass uses a surrogate gradient
  (as `rfscan.py` does).

**6. No reset.**

- A spike never changes x, y or u. The state evolves exactly as it would with no spikes. A spike is
  only a reading of x (or u) at that token.
- The state carries over from token to token: it is the memory.

**7. The output.** For head h and column col:

```
out_t[col] = sum over the x rows and the fade-only rows of  C_t[row]·w[row, col]·s_t[row, col]
```

- w is a learned weight per neuron, the same for every token. It scales a spike; it is not part of
  it.
- y rows never reach the output (their C is 0). No dense state value (x, y or u) reaches the output.
- Then, unchanged from Mamba-3: add D·v_t, multiply by the gate silu(z_t), then apply out_proj.

**8. Worked example: your code must reproduce it** (in fp64, to 1e-6). One pair neuron and one
fade-only row, one column, three tokens, thr = 0.5 and w = 1. Both neurons get the same B, v and C.

| token | A·Δ | Δ | tanh(angle) | μ | B | v | C |
|---|---|---|---|---|---|---|---|
| 1 | −0.1 | 0.5 | 0.50 | 0.5 | 2.4 | 1.0 | 0.8 |
| 2 | −0.2 | 0.4 | 0.75 | 0.5 | 0.5 | −1.0 | 0.8 |
| 3 | −0.1 | 0.5 | 0.90 | 0.5 | 1.0 | 0.0 | 1.0 |

| token | α | β | γ | θ | p | q | x | y | s (pair) | out (pair) | u | s (fade-only) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.904837 | 0.226209 | 0.250000 | 45.0° | 0.000000 | 0.000000 | 0.600000 | 0.000000 | +1 | +0.800000 | 0.600000 | +1 |
| 2 | 0.818731 | 0.163746 | 0.200000 | 54.0° | 0.884229 | 0.000000 | 0.419737 | −0.715356 | 0 | 0.000000 | 0.784229 | +1 |
| 3 | 0.904837 | 0.226209 | 0.250000 | 81.0° | 0.266689 | −0.647281 | −0.597593 | −0.364663 | −1 | −1.000000 | 0.596495 | +1 |

Token 2 shows rule 5 at work: |y| = 0.715 is above the threshold, but only x (0.420) is checked, so
the pair neuron stays silent.

**9. Mistakes that break the RF neuron (never do these):**

1. Turning B and C by the total angle so far (the trick in Mamba-3's code) instead of turning the
   state.
2. Adding the current input before the turn, or adding any input to y.
3. A non-zero B or C on a y row.
4. A spike from y, from the size |h|, or from the angle of h.
5. Any reset: subtracting the threshold after a spike, setting x, y or u to 0 after a spike, or
   clearing the state at each token.
6. Letting x, y or u reach the output directly (C·x instead of C·w·s).
7. The straight-line step 1 + (A + iω)·Δ instead of the exact exp, or a turn of ω instead of ω·Δ
   per step.
8. Spike values other than −1, 0 and +1.
9. A different angle for each column. The angle belongs to the pair: the 64 columns and all heads
   share it, scaled by each head's Δ.
10. Forgetting that at ROPE = 0.5 the fade-only rows also spike and also reach the output.

## Where things live

**This folder** is `~/Desktop/spiking_mamba3/autoresearch/rf_full_spiking/` (the folder that holds
this file). Everything you create lives here. There is no git: the copies in `runs/`, `best/` and
`long/` replace it.

- `program.md` — this file. Read-only.
- `fs_train.py` — you create it. One file for every stage. The constants `STAGE`, `SITES`, `ROPE` and
  `T_MODE` choose what is built.
- `fs_check.py` — you create it: the correctness tests.
- `results.tsv`, `long_results.tsv`, `REPORT.md`, `run.log`, `runs/`, `best/`, `long/`.

**Read-only inputs.** Read them and import from them, but never write into them.

- `../rf_state_study/`:
  - `common.py` — `build_model()` (the pretrained dense start model), `tokens()`, `random_batch()`,
    and **`evaluate(model)`, the fixed metric** (full validation split, 2048-token windows);
  - `rfstate.py`, `rfscan.py`, `rfkernel.py`, `zeroshot.py`, `finetune.py`.
- `../rf_complex_state/` (the study of the 50 % RF state, stopped on 5 Dec at 12:02 after 240
  short and 6 long runs):
  - `REPORT.md` — **read sections 1–3 first**. They give the recipe that works and the lessons
    learned.
  - `best/rf_train.py` — the best 400-step recipe (run 235: val_ppl 16.083, spike rate 0.211);
  - `long/037/` — the best long run (val 14.510, test 14.150, spike rate 0.256), with its
    `rf_train.py` and `model.pt`;
  - `long/030/model.pt` — the dense model after 3000 steps (val 13.819, test 13.425);
  - `rf_check.py` — the test that the state really is the RF form.
- `~/Desktop/spiking_mamba3/src/spiking_mamba3.py` — `PLIFRate`, `SpikingLinear`, `plif_layers`,
  `start_spike_count` and `spike_rates`.
- The data in `~/Desktop/spiking_mamba3/data/wikitext103/`, and the Python at
  `~/Desktop/spiking_mamba3/.venv/bin/python` (SpikingJelly is installed there).

Never give a file the name of a read-only module, because it would shadow that module on `sys.path`.

## FIXED (never change)

Copy this block into `fs_train.py` exactly:

```python
# ---- FIXED: do not change ----
STEPS = 400          # optimizer steps per short experiment
BATCH_SEQS = 8       # sequences per optimizer step (micro-batching is free)
SEQ_LEN = 2048
LONG_STEPS = 3000    # optimizer steps per long run
RF_SPIKES = "ter"    # RF neurons send -1, 0, +1 only
PLIF_SPIKES = "bin"  # PLIF neurons send 0 or 1 per timestep
# metric: evaluate(model) from rf_state_study/common.py, once, at the end
```

## How the stages chain

- **Stage 1 starts from the pretrained dense model** (`build_model()`), as rf_complex_state did.
- **Each later stage starts from the previous stage's long checkpoint** (`long/stage<k−1>/model.pt`):
  - a short experiment fine-tunes it for STEPS = 400 steps and evaluates once;
  - the stage's long run fine-tunes it for LONG_STEPS = 3000 steps, and the result becomes
    `long/stage<k>/model.pt`, the next stage's start.
- **Every stage has a reference R_k**: its start checkpoint, fine-tuned for 400 more steps with no new
  spiking site. The **cost of a site** is val_ppl (with the site) − val_ppl (R_k). This separates the
  effect of the spikes from the effect of more training.
- **Dense control chain.** At the end of each stage, continue the dense model (`long/030` for stage
  1, then your own dense checkpoints) for 3000 more steps with the dense recipe of run 030 (about 14
  minutes). Every stage's long result then has a dense model trained for the same total number of
  steps beside it.
- **A stage's search ends** when its budget is spent or when 8 short runs in a row have brought no
  improvement, whichever comes first. Then do its long run and move on.
- **Never get stuck in a stage.** If a stage's best short run is far worse than its reference, still
  spend the budget on the ideas, do the long run, report the cost and move on. A bad number is still a
  result.
- **Noise** between seeds is about 0.1 ppl (rf_complex_state, three seeds). Differences under 0.1 are
  ties. Confirm with a second seed any decision that rests on a difference under 0.2.

## Setup (do it yourself, then start — no confirmation)

1. List this folder and the read-only locations. Read the read-only files above in full (for
   rf_complex_state: `REPORT.md`, `best/rf_train.py`, `long/037/rf_train.py`, `rf_check.py`).
2. Check the GPU with `nvidia-smi`:
   - Never kill, pause or touch a process you did not start. Never touch the tmux sessions
     `spiking_RF_state`, `mamba3-187m`, `resonate_fire` and `soft-reset-lif`.
   - If a compute process you did not start holds more than 4 GB, wait 10 minutes and check again.
     Log each wait as a `#` line.
   - Run only one job on the GPU at a time.
3. Create `results.tsv` and `long_results.tsv` with their headers. Then add `#` lines with the start
   time, the GPU, and the torch, triton and SpikingJelly versions.
4. Write `fs_train.py`, starting from `../rf_complex_state/best/rf_train.py`. Put the settings as
   constants at the top (no command-line arguments), with the FIXED block unchanged.
5. Write `fs_check.py`. It must test:
   - **the worked example** of "The RF neuron — exact rules" (rule 8): a plain loop that follows
     rules 3–7 line by line reproduces every number of its table, in fp64, to 1e-6;
   - **the RF state** with `ROPE = 0.5` and with `ROPE = 1.0`: your mixer's SSM output (before
     out_proj) matches that plain loop on a small random problem (for example batch 2, 64 tokens,
     2 heads, 16 rows, 8 columns), with forward max relative error < 1e-4 and gradient cosine
     ≥ 0.999 for v, B, C, the fade, the angle and the thresholds;
   - **no reset**: the state with spikes equals the state without spikes;
   - **PLIF with T = 1**: the output equals a step function of the input (1 when input/τ ≥ threshold),
     and the surrogate gradient is finite and non-zero near the threshold;
   - **PLIF with a different T per token** (stage 4): computing T_MAX timesteps and keeping each
     token's first T_t gives exactly the same output as a loop that runs each token for its own T_t;
   - **every active site is really spiking**: B and C take only the values 0 and 1 (times a fixed
     per-row scale, if one is used); the inputs of in_proj, out_proj and the MLP are spike counts / T;
     the RF spikes are −1, 0 or +1;
   - **B's and C's y-rows are exactly 0** after the PLIF.

   `quick()` runs these checks in seconds. Run `fs_check.py`; it must print `fs_check: pass`. After
   it passes, edit it only to fix a bug in it, and log why.
6. Start Stage 1.

## Stage 1 — the RF state: 100 % against 50 % RF neurons

**50 % (`ROPE = 0.5`)** is the design of rf_complex_state. Per head, rows 0–63 are 32 turning pairs
and rows 64–127 only fade: 2,048 RF neurons and 4,096 fade-only neurons, 6,144 neurons in all.

**100 % (`ROPE = 1.0`)** turns all 128 rows: 64 pairs per head, 4,096 RF neurons and no fade-only
rows. There are fewer neurons than at 50 %, because half the rows become the hidden y partners.

**How to build the 100 % model from the pretrained (50 %) weights:**

1. Build the model with `rope_fraction = 1.0`. Its `in_proj` has 32 more output rows (the 32 new
   angles). Copy every other weight unchanged.
2. Rows 64–127 become 32 new pairs, stored as (x, y) = (even row, odd row), like rows 0–63. The even
   rows keep their trained B and C. The odd rows become y rows: B_y = C_y = 0, so their trained B and C
   values are dropped.
3. Give the 32 new angle rows a non-zero start: copy the 32 trained angle rows with small noise, or
   use Mamba-3's own init for that projection. Log which.

   **Never start them at zero.** With θ = 0, a pair's y stays 0 and x does not change with θ to first
   order, so no gradient reaches the turn and it never learns to turn.
4. `prep`, the mixers and the kernel must handle 64 pairs (`num_rope_angles = 64`). `fs_check` must
   pass with `ROPE = 1.0`.

**Runs:**

1. **R1_50**: recipe 235 (`../rf_complex_state/best/rf_train.py`) with `ROPE = 0.5`, 400 steps. It
   must reproduce 16.08 within 0.1. If it does not, find out why before going on, and log it.
2. **R1_100**: the same recipe with `ROPE = 1.0`.
3. **Search on 100 %** (budget: 25 short runs): the new-angle init, the learning rates of the angle
   rows and the new pairs, the threshold calibration, and every knob of rf_complex_state's recipe.
4. **Two long runs**, both 3000 steps from the pretrained model:
   - the best 100 % recipe;
   - recipe 235 at 50 %. This is rf_complex_state's open question: its long run 241 was stopped.
5. **Choose the stage-1 winner** by long-run val_ppl. Within 0.05, take the one with fewer spikes.
   Copy its `model.pt` to `long/stage1/model.pt`, and log the choice and why. Only the winner goes on.
6. Run the dense control step.

## Stage 2 — spiking B and C (PLIF, one timestep)

- **Start:** `long/stage1/model.pt`.
- **Site B:** the B values that enter each head's state write pass through a PLIF with T = 1, so B is
  0 or 1 for each head, row and token. **Site C:** the same for C. The y-rows of B and C stay exactly
  0. The RF spikes are still read as out = Σ C·w·s.
- **What this means in plain words:** writing into the state becomes "copy Δ·v into the rows whose B
  fired", and reading becomes "add ±w for the rows whose C fired". Nothing is multiplied by B or C any
  more.
- A learned per-row scale on a B or C spike, the same for every token, is allowed. It is a weight,
  not part of the spike. Log runs with and without it.
- **Runs:**
  1. R2 (no new site, 400 steps);
  2. B only;
  3. C only;
  4. B + C;
  5. the search on B + C (budget: 20 short runs);
  6. the long run (3000 steps from `long/stage1/model.pt`), giving `long/stage2/model.pt`;
  7. the dense control step.

## Stage 3 — spiking projections: the whole network

- **Start:** `long/stage2/model.pt`.
- **Sites:** IN, OUT and MLP, each through a PLIF with T = 1. Use `SpikingLinear` from
  `src/spiking_mamba3.py` with one step.
- **Runs:**
  1. R3 (no new site, 400 steps);
  2. + IN;
  3. + IN + OUT;
  4. + IN + OUT + MLP;
  5. the search on all three (budget: 20 short runs);
  6. the long run, giving `long/stage3/model.pt`;
  7. the dense control step.
- After stage 3, every linear layer inside the blocks receives spikes. List in `REPORT.md` exactly
  what is still float (see "Words used in this file").

## Stage 4 — timesteps chosen by the token (PLIF neurons only)

- **Start:** `long/stage3/model.pt`.
- **The idea.** Each token t gets a number of PLIF timesteps T_t, from 1 to T_MAX (start with
  T_MAX = 4):
  - every PLIF neuron of the layer (sites B, C, IN, OUT and MLP) runs T_t timesteps for that token: it
    sees the token's value T_t times and passes on its spike count divided by T_t;
  - **the RF state, the scan and everything else still run once per token;**
  - hard tokens should get more timesteps (a more precise value), and easy tokens and fillers should
    get 1.
- **Where T_t comes from:** a small learned head.
  - Default: one head per layer, a linear map from the block's normalized input to T_MAX scores, so it
    can use the context.
  - Also test: one head for the whole network, on the token's embedding only (the token's identity).
- **Training:**
  - Soft over the choices: choice k gives each PLIF's output averaged over its first k timesteps, and
    the head's probabilities mix these outputs.
  - Add a compute penalty λ × (expected T).
  - Compute T_MAX timesteps for every token and keep each token's first T_t, so training stays
    parallel.
  - Straight-through hard choices and Gumbel-softmax are allowed alternatives. Log which you use.
- **Evaluation uses a hard choice per token** (the head's top choice). The evaluated model must run
  each token with exactly its own T_t. Mean T is measured at evaluation.
- **Runs:**
  1. **Even spending.** Every token gets the same T: 1, 2, 3 and 4. That is four short runs, which
     give val_ppl against mean T: the even-spending curve.
  2. **Token-driven T**, with λ set so that mean T lands near 1.5, 2 and 3.
  3. **The test of the final goal:**
     - at the same mean T (within 0.1), token-driven T must give a lower val_ppl than the
       even-spending curve (interpolate between its points);
     - T_t must grow with how hard the token is: the Spearman correlation between T_t and the dense
       model's loss on that token must be positive. Use the per-token loss of the dense control
       checkpoint of stage 3 on the validation split, computed once and stored.
  4. **Two long runs:** the best token-driven setting (giving `long/stage4/model.pt`), and even
     spending at the same mean T, for a fair comparison.
  5. Then keep improving (see "NEVER STOP, NEVER ASK").
- **Report for stage 4:**
  - the curve of val_ppl against mean T, for even spending and for token-driven T;
  - the histogram of T_t;
  - mean T for punctuation and frequent filler tokens against the other tokens;
  - 20 example tokens with high T and 20 with low T, with their context;
  - the Spearman correlation;
  - the spike rate of every site.

## What you CAN change

- **In every stage:** LR and the learning rates of each group of weights, warmup, schedule, weight
  decay, clipping, micro-batch, which weights train, the threshold calibration, learnable thresholds,
  the RF readout weight w, the surrogate gradient (shape and width), and a curriculum that switches
  the stage's spikes on gradually during training.
- **PLIF:** the initial τ, the threshold, the reset within the T timesteps (hard or by subtracting
  the threshold), a fixed per-channel scale on the spike, and the init of the weights in front of
  it.
- **Stage 4:** the head (input, size, init, one per layer or one shared), λ, T_MAX (up to 8), and the
  training method.
- **The kernel**, for speed, in your own copy, as long as `fs_check` passes.

## What you CANNOT do

- Change the FIXED block, `evaluate`, the data or the start weights. The stage chain above is the only
  allowed way to start from another checkpoint.
- Break any rule of "The RF neuron — exact rules". Its list of mistakes (rule 9) is a list of
  things you must never do.
- Send other spike values: RF neurons send only −1, 0 or +1, and PLIF neurons send only 0 or 1 at each
  timestep.
- Evaluate a model with one of its stage's sites switched off. A curriculum is fine, but at
  evaluation every site of the stage must spike.
- In stage 4, let T_t change anything other than the PLIF neurons, or evaluate with soft mixing.
- Use the test split for any decision. Only long runs report it.
- Write outside this folder, install packages or download anything.

**The goal of each stage's search:** the lowest val_ppl after 400 steps, with all of the stage's
sites spiking. Within 0.05, prefer the lower spike rate, then the simpler code. In stage 4, the goal
is the lowest val_ppl at a given mean T.

**Simplicity criterion.** All else equal, simpler is better. A tiny gain that adds ugly code is not
worth it, and an equal result with less code is a win.

**VRAM** is a soft limit: stay under 28 GB.

## Output format

`fs_train.py` ends by printing this block:

```
---
stage:           2
sites:           state,B,C
rope:            1.0
val_ppl:         17.123456
val_loss:        2.840444
spike_rate:      state=0.21 B=0.34 C=0.29
mean_T:          1.00
fs_check:        pass
steps:           400
train_minutes:   9.8
total_minutes:   12.1
peak_vram_gb:    17.2
```

The numbers are made up. Read the result with:

`grep "^stage:\|^sites:\|^val_ppl:\|^spike_rate:\|^mean_T:\|^fs_check:\|^peak_vram_gb:" run.log`

## Logging

`results.tsv` is tab-separated, with one row per run. Rows are never overwritten.

```
run	stage	sites	rope	mean_T	val_ppl	spike_rate	memory_gb	status	description
```

- `run` is a three-digit id, the same as its folder in `runs/`, which holds the exact files of that
  run and its `run.log`.
- `status` is `ref`, `keep`, `discard`, `crash` or `invalid` (`fs_check` failed). Crashes get zeros in
  the number columns.
- A run that is not logged did not happen.

`long_results.tsv` has the same columns plus `test_ppl` and `total_steps` (the steps since the
pretrained model). Long runs live in `long/<id>/` (files, `run.log`, `model.pt`). Each stage's chosen
checkpoint is copied to `long/stage<k>/model.pt`, and the dense control checkpoints go to
`long/dense<k>/model.pt`.

Rewrite `REPORT.md` (do not append to it) at the end of every stage, after every long run, and at
least every 6 hours. It contains:

1. **The stage table:** stage, what spikes, val_ppl, test_ppl, spike rate per site, mean T, and the
   dense model at the same total steps.
2. **The cost of every site** (the ladders of stages 2 and 3), against R_k.
3. Stage 1: 100 % against 50 %, and the reason for the choice.
4. Stage 4: the curve, the Spearman correlation, the histogram and the examples.
5. The best recipe of each stage in plain words, and the exact commands that reproduce each long run
   and load its `model.pt`.
6. The five most informative failures, and what they taught.
7. What is running now, and in which stage.

## The experiment loop

Within a stage, LOOP:

1. Check the GPU (Setup 2). Pick one idea.
2. Edit `fs_train.py` (and your kernel copy). If you touched a neuron, a site or the kernel, run
   `fs_check.py` first and fix things until it passes.
3. Copy the edited files to `runs/<id>/`.
4. Run: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ../../.venv/bin/python fs_train.py > run.log 2>&1`.
   Redirect everything. Never use tee, and never read the training log into your context.
5. Read the result with the grep above.
6. If the grep is empty, the run crashed. Read `tail -n 50 run.log`, fix simple bugs (shape, dtype,
   typo) and re-run under a new id. After three attempts on one idea, log `crash` and restore the
   files from `best/`.
7. Copy `run.log` into `runs/<id>/` and add the row to `results.tsv`.
8. If `fs_check: pass` and the run beats the stage's best kept run (lower val_ppl by more than 0.05,
   or a tie with fewer spikes or simpler code), mark it `keep` and copy its files to `best/`.
   Otherwise mark it `discard` (or `crash` or `invalid`) and restore the files from `best/`.
9. When the stage's search ends, do its long run and the dense control step, rewrite `REPORT.md`,
   and start the next stage.

**Timeouts.** A short run should take 8–20 minutes; kill it after 40 minutes and log `crash` with
"timeout" in the description. A long run takes about an hour (longer in stage 4); kill it after 4
hours.

## NEVER STOP, NEVER ASK

Once setup is done, do not pause to ask whether to continue, whether a result is interesting, or
whether this is a good place to stop. Nobody is watching, and a question leaves the GPU idle. Decide,
log the decision and continue.

After stage 4's long runs, keep improving stage 4:

- other heads and penalties, and a larger T_MAX;
- lowering the spike rate at the same val_ppl;
- a second seed for the key comparisons;
- a long run whenever the best token-driven short run improves by at least 0.2 at the same mean T.

If you run out of ideas, re-read this file, `../rf_complex_state/REPORT.md` and your own
`REPORT.md`, combine near-misses, or try something more radical within the rules.

The loop runs until the process is killed. Only `results.tsv`, `long_results.tsv`, `runs/`, `long/`
and `REPORT.md` will be read — not your messages.

## Reference points (rf_complex_state: same data, same evaluation)

| run | what | steps | val_ppl | test_ppl | spike rate |
|---|---|---|---|---|---|
| 001 | dense Mamba-3 | 400 | 14.995 | — | 0 |
| 235 | 50 % RF state, best short recipe | 400 | 16.083 | — | 0.211 |
| 030 | dense Mamba-3 | 3000 | 13.819 | 13.425 | 0 |
| 037 | 50 % RF state, best long run | 3000 | 14.510 | 14.150 | 0.256 |

Lessons from that study (its `REPORT.md`, section 2):

- one threshold scale per (head, row), shared by its 64 columns, helped the most (0.33 ppl);
- thresholds and w work best in units of each neuron's σ;
- role-based learning rates help: slow embedding and MLP, fast mixers, fast per-head B and C biases;
- a surrogate gradient whose width grows with the threshold helps;
- distillation toward the dense model hurt;
- newer 400-step recipes did not always transfer to 3000 steps (057 and 093 were worse than 037),
  so trust long runs for the stage choices.