# MoRE research state

**2026-12-13 · main at `9bf464d` · IJCNN working draft.** Start here for the
experiments and [IJCNN_AUDIT.md](IJCNN_AUDIT.md) for the claims that need
attention. The manuscript is outside this checkout in `D:\res\ijcnn\paper`.
`main.tex` selects the six sections of the IEEE conference draft. The sibling
`ijcnn\more` is TMLR. The repository's `paper/` trees also predate this draft.

**The answer depends on the task.** At matched total parameters and three
epochs, recursion alone has the lowest WikiText loss. MoRE recovers about 72%
of that gain over one-pass MoE and runs faster than MoR in the same-device
evaluation. On opdiff-v4, MoRE has the lowest mean loss, but the gap to MoR
is unresolved. Neither study establishes that routing causes more useful
depth allocation. **The validation replay gives 32.7% for MoRE/MoR with dense attention.**
See the [white paper](output/pdf/MoRE_Metrics_White_Paper.pdf) and [supplement](analysis/whitepaper/README.md).

## Read the code in execution order

1. [`train.py`](code/train.py) and the three thin launchers call
   [`more.cli.main`](code/more/cli.py). [`config.py`](code/more/config.py)
   separates the task, architecture and labelled overrides. An absent `task`
   selects the scalar pilot. For the two current studies read
   [the language config](code/config_language.json) and
   [the opdiff config](code/config_opdiff.json). `apply_architecture` sets
   expert count, FFN width, depth and losses. `stamp_routing_persistence`
   selects `per_token` for MoRE on language and opdiff. Missing persistence
   means legacy `per_step`. Rebuilding old runs with today's defaults can
   change the model.
2. [`run_context.py`](code/more/run_context.py) resolves overrides, checks
   canonical claims against the task spec and gives each run its own directory.
   `config_hash` excludes logging and provenance. The seed also appears in
   `data.subset_seed` and `training.subset_seed`, so compare full configurations
   within an arm after accounting for these fields. Retain the original hash
   per run. A retry with a checkpoint alone is incomplete.
3. [`engine.train`](code/more/engine.py) shares the optimizer, training,
   validation and reporting code. [`data.py`](code/more/data.py) supplies
   numeric arguments and operation IDs for the pilot. [`lang_data.py`](code/more/lang_data.py)
   and [`opdiff_data.py`](code/more/opdiff_data.py) supply packed token IDs,
   masks and diagnostic labels. Both use a tied input/output embedding,
   learned positions, causal attention and shifted targets. The family probe
   reads `h.detach()`. The two studies give family and routing supervision zero
   weight. Only the pilot has a live family loss.
4. [`model.py`](code/more/model.py) implements `MoREModel → MoREWrapper → MoEBlock`.
   Each recursion step applies causal attention over the sequence, then
   dispatches active positions to the FFN. On the first step the router sees
   the **attention-updated state**. Top-1 dispatch evaluates one expert and
   scales its output by the selected softmax probability. That multiplier
   carries task gradients into the router. A persistent route reuses both
   index and gate. The selected expert's halt head reads the residual-normalized
   update. Halting freezes the token's state and saves later FFN calls.
   Full-sequence attention still runs while any position is active.
5. ACT accumulates a weighted sum of states. A token exits when cumulative
   probability exceeds 0.99 or the step count reaches the cap. The exit step consumes the
   outstanding probability mass `R`. The ponder term averages `(N+R)/(T+1)`,
   with `N` the number of updates. For the recursive arms the engine ramps
   its coefficient to 0.001 over the first 20% of optimizer steps.
   The balance term averages over actual
   router calls. `H(mean soft probabilities)`, hard dispatch entropy and
   permutation-invariant agreement with a prior answer different questions.
   See [`metrics.py`](code/more/metrics.py) and the [measurement audit](IJCNN_AUDIT.md).
6. Read **final-epoch `val/task_loss`** from `metrics.json`. `checkpoint.pt`
   holds the best validation weights. The two selections coincide in all
   language runs here. On opdiff MoRE seed 46 they differ. Keep the
   inference controls on their own checkpoints.

The result tables below use the run lists in the linked JSON files
and the corresponding run metrics. Values are mean ± sample SD across seeds
42–46. Lower cross-entropy (CE) is better. The three tasks have different
targets and denominators.

## WikiText-103

**15/15 canonical runs** in `canonical_lang_b` under
[the language spec](code/canonical_spec_language.json) and
[the admitted run list](results/language/results.json). The protocol uses
BPE-8192, 256-token blocks, 255 predictions per block, 526,320 train blocks,
AdamW, batch 48, width 256, four heads and one block. MoE uses six experts
once. MoRE uses six experts with a seven-step cap. MoR has one FFN of width
`24d` against one active `4d` expert in MoRE. Total parameters match to
0.069%. Active FFN work differs by a factor of six per step.

| Arm | Validation CE | Test CE | Parameters |
|---|---:|---:|---:|
| MoE | 3.9483 ± 0.0242 | 3.9473 ± 0.0224 | 5,584,908 |
| MoR | 3.5154 ± 0.0340 | 3.5127 ± 0.0333 | 5,581,063 |
| MoRE | 3.6370 ± 0.0134 | 3.6210 ± 0.0139 | 5,584,908 |

CE is in nats per next token. All beat the 4.9849 bigram floor. MoRE gains
0.3113 over MoE and trails MoR by 0.1216. The three exact two-sided tests
give `2/252` each and pass Holm with four declared quality slots. Only
three slots have results. [The declaration](code/confirmatory_tests.json)
identifies the already-known MoR–MoE contrast. All arms improved in epoch 3.
The final language matrix spans four revisions. The MoRE configs record
V100 hardware, MoR records a 4060 and MoE lacks that field. T-LA.1–2
identify the MoE retrain as a 4060 run. Fourteen runs record a dirty tree.
Use the same-device evaluation for speed comparisons.

- **Depth.** MoR and MoRE average 6.730 and 6.955 steps on scored validation
  positions. At forced depth seven, loss rises by 1.471 and 0.060 nats.
  MoR's best common forced depth is four, still 0.540 nats worse. MoRE's is
  seven. Forcing selects the final state in place of the learned ACT mixture.
  This tests reliance on the joint policy and readout. It cannot isolate
  adaptive scheduling or predict the result of training a fixed-depth model.
  [Learned](results/language/stratified_val.json) ·
  [depth 4](results/language/stratified_val_d4.json) ·
  [depth 7](results/language/stratified_val_d7.json)
- **Routing.** MoRE's adjusted mutual information (AMI) with a POS prior is
  0.1803 vs 0.0249 for its shuffled control. MoE scores 0.1637 vs 0.0364.
  Both learn structure. POS alignment alone cannot establish what the
  experts compute. Depth correlates with the model's own token loss for
  MoR (ρ = 0.298 ± 0.065), barely for MoRE (−0.023 ± 0.012).
- **Exploratory evaluations.** On the [capped Pile sample](results/language/ood_pile_capped.json)
  MoRE leads MoR by 0.211 nats (7.212 vs 7.423, uncorrected p = 0.0238).
  The earlier draw overlaps the source. This is one distribution shift.
  In the same evaluation MoRE processes 310 blocks/s vs MoR's 212 and
  MoE's 1,119. [BLiMP](results/language/blimp.json) gives no clear MoR–MoRE
  separation. [EWoK](results/language/ewok.json) stays near chance for all.
  [Update directions](results/language/dynamic.json) and
  [participation ratios](results/language/subspace.json) give little support
  to simple state rescaling or global low-dimensional collapse.

### What happened when data was varied

[45/45 subset runs](results/language/subset_sweep.json) and
[their depth controls](results/language/depth_control_langsub.json) are
**proxies** (`subset_lang_sweep`). Nested prefixes vary train data per seed
at fixed epochs, so optimization steps also vary. With Δ defined as MoRE
minus MoR validation CE, the means give **−0.0984 at 2.5%, −0.1849 at 10%
and +0.0250 at 40%**. At 40% the ordering of the means flips but the gap
is unresolved (exploratory exact p = 0.484). MoRE's matched-depth margin
falls from 0.313 to 0.097 to 0.029 nats while its validation cap rate rises
from 4.0% to 82.4% to 96.2%. This weakens the draft's monotonic scaling
prediction. It does not identify a cause or a precise crossover point.
Use the arm means. The generated Markdown difference column has reversed signs.

## Arithmetic in the IJCNN draft

**15/15 exploratory opdiff-v4 runs** in [`summary.json`](results/opdiff/summary.json).
The [spec](code/canonical_spec_opdiff.json) deliberately leaves the protocol
unfrozen. The matrix uses the same three-epoch schedule, seven groups, seven
routed experts or one `28d` FFN, and a 37-token vocabulary. Each of 294,000
training rows packs 16 examples. [The mask](OPDIFF_DATASET.md) scores eight
hex digits **plus EOS** per example. CE is nats per scored token and exact
match requires all nine predictions under teacher forcing.

| Arm | Validation CE | Scored-token accuracy | Exact match | Parameters |
|---|---:|---:|---:|---:|
| MoE | 0.4303 ± 0.0067 | 0.8487 ± 0.0016 | 0.5623 ± 0.0098 | 4,056,334 |
| MoR | 0.2449 ± 0.0852 | 0.9079 ± 0.0276 | 0.7164 ± 0.0543 | 4,051,720 |
| MoRE | 0.1900 ± 0.0177 | 0.9282 ± 0.0058 | 0.7345 ± 0.0176 | 4,056,334 |

MoRE beats MoE in every seed. Against MoR it has lower loss in four of five,
a 0.0549 lower mean and 4.82× smaller sample SD. An exploratory 5-vs-5 exact
test gives p = 0.135 for the mean gap. The shallow MoR seed 43 contributes
heavily to the variance. The design cannot isolate routing as the cause.
MoRE's lower agreement with the group prior (AMI 0.031 vs MoE 0.107)
coexists with better prediction.

- In [the checkpoint control](results/opdiff/depth_control.json), forcing
  each run's rounded mean depth costs 0.842 ± 0.395 nats for MoRE and
  0.837 ± 1.160 for MoR. Medians are 1.018 and 0.282. MoR seed 43 alone
  contributes 2.898. Allow the best forced depth **per seed** and the gaps
  fall to 0.095 and 0.221. MoRE favors depths 5–6, above its usual depth.
  That smaller gap costs additional steps and uses validation selection.
- The redesigned recurrence is learnable at short lengths. MoRE's scored
  accuracy on F falls from 0.998 at k=2 to 0.661 at k=4 while mean depth
  stays in the 4.43–4.48 range across k=1–4. All three arms are near the
  1/6 reference (correct EOS and random hex digits) at k=5–7 with essentially zero exact match.
  **Every held-out k is above 4.** There is no demonstrated length
  generalization or reliable allocation by iteration count.
- The failed MoR seed 45 directory has no final metrics. The admitted retry
  ends in `__r2`. Its peak reservation exceeded card memory, so arithmetic
  training rates are unreliable for comparing compute. See
  [the matrix report](results/opdiff/results.md) and T-OD.13a.

## Why earlier results differ

- **Pre-audit runs are invalid.** The early pipeline exposed target and
  family information, blended experts densely, lacked a useful halting
  gradient and let auxiliary losses dominate. Phases 1–6 repaired the input,
  sparse dispatch, ACT, objective scaling, seed handling and measurement.
  The early entropy target, seven-way catch-all and headline improvement
  claims do not apply. See [the engineering history](changelog.md).
- **The corrected `more6-v1` scalar pilot was a negative result.** At 50
  epochs MoR had the lowest MSE. MoRE and MoE were unresolved (p = 0.659).
  Both recursive arms missed the hand-set curriculum by more than a
  constant depth of two. The scalar target and family loss complicate
  interpretation. [Phase 9](code/phase9_matrix_result.json) and
  [README §4](README.md) preserve the findings.
- **Pilot ablations.** Direct supervision achieved perfect family alignment
  and worsened task loss. Dense blending also hurt. Both survived correction.
  Fixed depth seven improved the mean but failed the six-way correction.
  Lower ponder cost raised depth without a demonstrated gain. Noise and a
  second block were inconclusive at three seeds. Removing the family loss
  preserved much of the partition in a short proxy. Hard oracle dispatch
  remains a separate, unrun question. The width timing sweep failed its
  own consistency check.
- **Language revisions.** The arithmetic loss-ratio heuristic failed on
  WikiText-2 during calibration (T-L7.1). Persisting the route fixed a real
  architectural mismatch without restoring useful depth variation (T-LX.11–19).
  The diagnosis that lowering the balance weight would fix routing was
  withdrawn after a proxy showed collapse with balance off (T-LX.20).
  The later five-seed sweep supersedes that proxy's data-size story
  (T-OD.13b, T-LA.29). Earlier MoE/MoR means precede the replacement
  runs documented at T-LA.1–2.
- **Arithmetic redesign.** v2 used separate operation IDs for unseen counts.
  v3 introduced a common F token and binary k, but modular squaring failed
  even at k=1 in the T-OD.9 run. [v4](make_opdiff_dataset_v4.py) uses a
  local nibble recurrence. T-OD.10 dropped the planned full learnability
  calibration and width ladder. Smoke tests, timing runs and unfinished
  calibration directories are separate from the 15 v4 runs. See
  T-OD.7–11 in [TASKS.md](TASKS.md).

## Reading older instructions

| Document | Scope at this revision |
|---|---|
| [AGENTS.md](AGENTS.md), [CLAUDE.md](CLAUDE.md), [updated_rules.md](updated_rules.md), [updated_objective.md](updated_objective.md) | Keep the integrity, baseline, reporting and failure rules. The six arithmetic families, curriculum and `canonical_phase_b` describe the pilot. Language uses six POS families as a diagnostic prior. Opdiff's seventh group is defined explicitly. |
| [plan.md](obsolete/plan.md), [plan_language.md](obsolete/plan_language.md) | Pilot repair sequence and language migration respectively. Historical scheduling, branch and launch text have aged. The plans still explain the gates. Neither is a list of new runs to start. |
| [TASKS.md](TASKS.md), [TASKS_LANGUAGE.md](TASKS_LANGUAGE.md) | Later evidence can supersede early checklists. T-L8 and T-L10 still contain open boxes despite existing measurements and exports. Preserve the verification criteria, including missing evidence such as tracked logs. T11.4 requires a human audit. |
| [HANDOFF.md](obsolete/HANDOFF.md), [HANDOFF_PROMPT.md](obsolete/HANDOFF_PROMPT.md), [pause note](obsolete/SUBSET_SWEEP_STATE.md) | Historical launch and restart instructions. T-OD.11 and T-OD.13b record completion. The stale pause note actually entered Git at `9bf464d`. |
| [ARCHITECTURE.md](ARCHITECTURE.md), [results_exp.md](results_exp.md), [SETUP.md](SETUP.md) | Useful design, pilot metric and environment references. The recorded CPU baseline is 356. T-OD.12 explains CUDA's extra check. Some references to `ENVIRONMENT.md`, `PHASE11_AUDIT.md`, `automated/` and root-level result exports no longer resolve. |
| Outside the checkout | The old files under `D:\res\obsolete` including `plan.md`, `objective.md`, `rules.md`, `README.md`, `cannonic.md`, `final_plan` and the sweep files belong to earlier work. Use the code in this checkout and the current IJCNN source. |

The most useful unresolved experiments are a **trained** depth-matched
language control and an **active-width-matched** MoR control (T-LA.27).
The existing MoR already matches total parameters. The forced-depth sweeps
answer an inference question. Neither missing control can be recovered by
renaming an existing run.

## Provenance and limits of this review

The study tables were derived from each identified run's `metrics.json` and
language `test_split_metrics.json`. The 75 current run IDs, seeds, hashes,
arm-wise seed-independent configs and primary means/SDs were checked against
the JSON exports. Both full matrices have tracked checkpoints. The subset checkpoints are absent. The main data directory lacks the WikiText arrays. A manifest-matching validation array in a local language migration worktree supplied the replay. The 25 local opdiff
array payloads match the manifest's SHA-256 digests. The build ID is
`opdiff-v4-b002e4acf878` and the run fingerprint is
`opdiff-v4-fingerprint-1197a5cbae10`. These IDs use different inputs.

Local environment check on 2026-12-13. The base Anaconda interpreter
could not find PyTorch. The CUDA venv loaded PyTorch 2.6.0+cu126, but
importing the full training package failed on W&B's `wandb_telemetry_pb2.Imports`.
The CPU diagnostic used only the model and profiling modules. The local
precision changes in `config.py` and `test_dtype_axis.py` predate this
review. They validate the requested dtype and reject bf16 pending autocast
support. No bf16 measurements are implied.

For the cleaned-up pilot, `git show f75c4f7:results/results.md` and
`git show f75c4f7:automated/phase10_ablations_result.json` recover the record
before `6373f0b`. All 15 pilot validation losses were checked from that
revision. No model was retrained. The initial CPU accounting check was followed by a full language validation replay and a prefix replay for all 20 routed checkpoints in the two current matrices. The full correctness suite and human audit are separate.
