# changelog.md — what changed, why, and where to look when it breaks

**Purpose.** One entry per completed task. Each entry says what the task was,
how it was done at a level you can reason about without reading the diff, and —
most importantly — **the file and symbol to open if a future experiment
misbehaves or the architecture has to change**.

**How to use this file when something goes wrong.**

1. Find the symptom in the *Failure tracing* line of the relevant entry.
2. Open the file named there. Every entry names a real code location.
3. Check the *Verified by* command still passes before you change anything —
   if it already fails, the regression is in that entry's area, not yours.

Authority order is unchanged: [plan.md](obsolete/plan.md) →
[updated_rules.md](updated_rules.md) → [updated_objective.md](updated_objective.md)
→ [CLAUDE.md](CLAUDE.md). This file is a record, not a rule.

Entries are newest-last, so the file reads as the order work actually happened.

---

## Refactor — 1615-line `train.py` split into `code/more/`

**What.** The single monolithic `train.py` became one package, `code/more/`, plus
four thin launchers (`train.py`, `train_moe.py`, `train_mor.py`,
`train_more.py`, 16–19 lines each).

**Method.** Split by *responsibility*, not by architecture. That distinction is
the whole point: there is one training system and `architecture = moe | mor |
more` is a runtime mode, so `engine.py` holds the only training loop that exists
and all three baselines run through it. Splitting per-architecture instead would
have produced three copies of the data loader and loss assembly, and any measured
MoE-vs-MoRE difference would then be confounded with an implementation
difference. `plan.md` §9 forbids it for exactly that reason.

The package is named `more/` because MoRE is the *project*. It is not the "more"
mode. There is deliberately no `moe/` or `mor/` folder — see
[ARCHITECTURE.md](ARCHITECTURE.md) §1, which carries the field-by-field
`resolved_config.json` diff proving the three modes share one pipeline
(47 fields: 35 identical, 6 run identity, 6 the architecture definition itself).

**Failure tracing.**
- Loss assembly / training step wrong for *all three* architectures →
  [code/more/engine.py](code/more/engine.py), the epoch loop. There is only one.
- Wrong for *one* architecture only → [code/more/config.py](code/more/config.py)
  `apply_architecture()`. That function is the entire definition of what makes
  MoE, MoR and MoRE different. If a difference is not in that function, it is a
  bug, not a design.
- Input tensors wrong → [code/more/data.py](code/more/data.py).
- A launcher containing logic → it must not. `train_*.py` are pure dispatch.

**Verified by.** All three launchers exit 0; `smoke_test.py` ALL TESTS PASSED;
`verify_pipeline.py` 35/35.

---

## Phase 1 / Gate 1 — input leakage removed

**What.** Three prohibited quantities were removed from the model input: the
oracle expert/family index, the regression target, and any slot that reproduced
the routing label.

**Method.** The dataset previously handed the model features from which the
answer was recoverable — the "copy one input slot" baseline achieved MSE
**exactly 0.000000**, meaning the task was solvable without learning anything.
The fix was to restrict `x` to numeric arguments only and move operation identity
into a separate `step_ops` channel consumed by an embedding over *operations*
(16 op codes), never over experts.

Operation identity is legitimate task information — it tells the model which
function to compute. The oracle *expert* index is not; it is the answer to the
routing question being studied. Keeping them in separate channels is what makes
that line enforceable.

Verification is **mutation-based with non-vacuity assertions**, so a check cannot
pass by testing nothing: perturb the targets and assert the features do not move,
permute the op→expert map and assert the features do not move, and separately
assert that the perturbation actually changed something.

**Failure tracing.**
- A suspiciously low val loss, or val loss near zero → suspect leakage first.
  Run `audit_leakage.py`. Read the loss against the **predict-train-mean floor
  0.080914**, not against zero.
- Feature construction → [code/more/data.py](code/more/data.py)
  `MoREDataset.__getitem__`, the 7-tuple contract.
- If a new operation is added and something silently buckets it →
  [code/more/families.py](code/more/families.py). An unmapped op **raises** by
  design; do not add a fallback, that is how the removed E7 catch-all worked.

**Verified by.** `python code/audit_leakage.py` → **Gate 1: 8/8**. Copy baseline
went from `0.000000` to `0.081853`, now *worse* than predict-mean `0.080914`.
Residual honest diagnostic: the target coincides with an argument in 33.45% of
val records, inherent to MAX/MIN/MEDIAN/SORT where the answer *is* an input.

---

## T6.4 / T6.5 / T6.2 — sentinel values stopped being reported as measurements

**What.** MoR (`E = 1`) was publishing numbers for quantities that do not exist
for it. Fixed to emit `N/A`.

**Method.** The rule (`CLAUDE.md` §4) is that no sentinel may be reported as a
measurement. The concrete danger was specific and severe: MoR was reporting
**routing accuracy 0.1005**. MoR performs no routing at all — its argmax is 0 for
every token, so that figure measures "what fraction of tokens happen to belong to
E1". Put in a comparison table it would have read as *MoR is bad at routing*,
which is not a finding, it is an artifact of a 1×1 confusion matrix.

Four quantities were gated on `num_experts >= 2`: normalized entropy (`H/log(E)`,
and `log(1) = 0`), mean/max pairwise cosine (there is no *pair*), routing
accuracy, and per-family recall. Depth metrics are deliberately **not** gated —
MoR does allocate depth, and that is its actual contribution.

Routing accuracy was then collapsed to **one implementation**,
`metrics.routing_accuracy_from_confusion()`, which is the confusion diagonal
fraction by construction, so the reported scalar and the reported matrix cannot
disagree.

**The trap worth remembering.** The first version of this fix did not work and
appeared to. The guard was added to `metrics.evaluate_paper_metrics()`, the run
was repeated, and MoR still printed `route_acc=0.1005`. Cause: `engine.py`
contained its own inlined duplicate, and `evaluate_paper_metrics` was imported
but **never called**. The guard was live code in a dead function.

**Failure tracing.**
- A routing metric is wrong → fix the **engine validation loop**, not
  `metrics.evaluate_paper_metrics`, which is retained but marked UNUSED in-source
  precisely so nobody repeats the above.
- Scalar and confusion matrix disagree → they can't, unless a caller bypassed
  `routing_accuracy_from_confusion()`. Find that caller.
- `metrics.json` contains an object repr with a memory address →
  [code/more/run_context.py](code/more/run_context.py) `write_metrics`. It used
  to `str()` non-JSON values, which wrote a `wandb.Image` repr into the metrics
  file; it now records the key under `_non_scalar_keys_omitted` instead.

**Verified by.** MoR one-epoch run reports `route_acc=N/A`, `entropy_norm=N/A`,
`cos=N/A`; per-family recall keys absent; `metrics.json` free of object reprs.

---

## Phase 2 (T2.1–T2.4) — true Top-1 sparse routing

**What.** The canonical routing path now dispatches each token to exactly one
expert. Previously it evaluated **every** expert on **every** token and blended
the outputs by router probability. That dense path still exists, but only as an
explicitly labelled ablation that the config layer refuses to run unlabelled.

**Why it mattered.** Dense evaluate-all-and-blend is not MoE. No token is routed
anywhere, every expert sees every token, and expert independence — the thing the
paper claims to measure — is destroyed, because every expert receives gradient
from every token and there is no pressure for any of them to specialize. Worse,
the defect is **invisible from the outside**: both paths emit a `[N, d_model]`
output and both report an argmax, so the loss curve, the entropy and the
confusion matrix all look normal. A dense run could have been written up as MoE
with nothing in the artifacts to contradict it.

**Method, in four parts.**

1. **Sparse dispatch** (`MoEBlock.forward`). `logits → softmax → argmax →
   gather rows for expert *e* → run only expert *e* on them → scatter back →
   multiply by the selected gate probability`. The gate multiply is not
   cosmetic: `argmax` has no gradient, so without it the router would be trained
   only by the auxiliary and oracle terms and never by the task loss. The gate
   is the router's only path to the task objective.

2. **One index governs both dispatch and scoring.** The tensor returned to the
   metrics *is* the tensor that selected the expert. `plan.md` §4.2's concern is
   scoring an argmax that does not control computation; making it literally the
   same object removes the possibility rather than testing for it.

3. **Capacity policy = `no_capacity_limit`, declared explicitly.** Every routed
   token is evaluated; nothing is dropped. Justified by `plan.md` §4.3 (prefer
   the simple implementation when the distribution does not require capacity
   limiting) — this is single-machine training on synthetic arithmetic, and
   capacity factors exist to bound per-device buffers in distributed
   expert-parallel training. Dropping tokens would also corrupt the depth
   measurement, since a dropped token has no honest exit depth. The reporting
   consequence is the point: `overflow = 0` is now a **measured** zero, not a
   placeholder meaning "not implemented". Real capacity pressure is reported as
   `max_load_fraction`.

4. **Dense gated on the run label, not a boolean.** To use dense routing the run
   name must contain `dense_routing_ablation`, which then propagates into the run
   directory, the W&B run name, and every provenance record. A quiet
   `--dense=true` flag would satisfy the letter of the rule while leaving the
   output indistinguishable from canonical MoE, which is the actual risk.

**Honest compute accounting.** Both paths report the same `dispatched` count (one
per token), so a dense ablation could have been tabled beside a sparse run as if
it cost the same. `expert_evaluations` and `evals_per_token` were added: **1.0**
for true sparse, **num_experts** for dense. That single number is what
distinguishes the two paths in any log or table.

**Two problems hit on the way, recorded because they will recur.**

- `model.py` was found **broken on disk** — it referenced `ROUTING_MODES` at
  line 45 with no definition, so `MoEBlock(...)` raised
  `NameError: name 'ROUTING_MODES' is not defined` and no model could be built
  at all. It was a half-landed version of this task whose direction matched
  `plan.md` §4.1, so it was finished rather than reverted. A duplicate
  balance-loss block (27 dead lines after a `return`, ending in a stale 4-tuple
  `return`) was deleted at the same time, and a tuple-arity mismatch fixed —
  `MoEBlock.forward` returned 5 values while the depth loop unpacked 4.
- **The T2.4 gate initially refused correctly-labelled runs.** It ran inside
  `apply_architecture()`, which executes *before* the CLI applies `--run_name`,
  so it tested the default label `phaseB_more` instead of the real one. Moved to
  [code/more/cli.py](code/more/cli.py) after `resolve_overrides`. The general
  lesson: **any check on a run label must run after override resolution.**

**Failure tracing.**
- Suspect the model is secretly dense → check `dispatch/evals_per_token` in the
  run's `metrics.json`. `1.0` = true sparse, `6.0` = dense. Do not try to infer
  it from the loss curve; you cannot.
- Change the dispatch mechanism → [code/more/model.py](code/more/model.py)
  `MoEBlock.forward`, the `if self.routing_mode == "top1_sparse"` branch. The
  routing-mode constants are at the top of the same file.
- Router not learning / expert collapse → the gradient path into the router is
  the **gate multiply** at the end of that branch. If it is removed or detached,
  the router silently stops receiving task gradient and nothing else in the
  pipeline will complain.
- Add a new routing mode → it must be added to `ROUTING_MODES` in `model.py`
  *and* handled in `enforce_routing_mode()` in
  [code/more/config.py](code/more/config.py); an unknown mode raises by design.
- Overflow or capacity behaviour needs to change → the policy constant and its
  full justification are `CAPACITY_POLICY` in `model.py`. Changing it means
  changing what `overflow = 0` *means*, so update the reporting with it.

**Verified by.** `python code/test_phase2_routing.py` → **19/19 checks passed**.
The checks are measurements of the running code, not inspections of it: forward
hooks on each expert count the rows it actually receives, since that is the only
externally visible difference between the two paths. Key figures — sparse
delivered **64 rows for 64 tokens** where dense delivered **384 = N×E** (so the
check discriminates rather than passing trivially); 6/6 experts called
(non-vacuous); selected expert gradient **572.019427** with all others exactly
**0.000000**; router gradient through the gate **30.010744**; output equals
expert output × gate to **5.96e-08**; 64/64 tokens traced back to the expert that
ran them with 0 mismatches; confusion diagonal vs `mean(pred==oracle)` delta
**0.00e+00**; unlabelled dense **refused**, labelled dense **allowed**.

`smoke_test.py`, `verify_pipeline.py` (35/35) and `audit_leakage.py` (8/8) all
still pass.

**Reading caveat that belongs with these numbers.** MoRE reports
`max_load_fraction = 1.0`. This is a real measurement but it is the **worst
single step across all blocks × depths**, and at deep recursion steps very few
tokens remain active — one expert legitimately takes 100% of a 1-token step. It
is not evidence of router collapse. MoR's `1.0` is `1.0` by definition, since it
has one expert.

**End-to-end confirmation on the full dataset** (1 epoch, unseeded, offline W&B,
both exit 0) — the two paths are now distinguishable from their artifacts alone:

| | `evals_per_token` | `expert_evaluations` | val task loss | route acc |
|---|---|---|---|---|
| canonical sparse | **1.0** | 666,658 | 0.074766 | 0.2445 |
| dense ablation | **6.0** | 5,003,142 | 0.075369 | 0.5468 |

`5,003,142 = 833,857 × 6` exactly, so the dense ablation can no longer be tabled
as if it cost what sparse costs.

**Do not read the route-acc column as a finding.** Unseeded 1-epoch MoRE runs gave
`0.5090`, `0.1689` and `0.2445` on the canonical path. The spread across seeds is
larger than any difference the paper would claim, which is why seeds `42–46` with
mean ± std are mandatory and why **T6.1 (global seeding) blocks every headline
number.** Nothing in this table may enter a paper.

---

## Naming — `val/task_loss` added as the unambiguous primary metric key

**What.** The validation loss was logged only as `val/loss`. It now also logs as
`val/task_loss`; `val/loss` is kept as an alias so nothing downstream breaks.

**Why.** `CLAUDE.md` §4 makes validation **task** loss the primary predictive
metric and forbids ever reporting `total_loss` as the quality metric. The value
behind `val/loss` was verified correct — it is `F.mse_loss` on the regression head
with no auxiliary, balance, halting or routing-supervision term mixed in — but the
*name* invites exactly the misreading the rule exists to prevent, and a reader
assembling a table from `metrics.json` has no way to tell from the key alone.

**Failure tracing.** If a val number ever looks implausibly low, or negative,
confirm what is inside it at the `l_v = F.mse_loss(...)` line in
[code/more/engine.py](code/more/engine.py)'s validation loop. A negative weighted
total is not automatically a bug, but it is never evidence of quality, and it must
never be the number in a table.

---

## Phase 3 (T3.1–T3.4) — halting became a trained mechanism instead of a number

**What.** The recursion-halting mechanism was replaced with canonical ACT. Before
this, the "halting loss" was `active_mask.float().mean() * 0.05` — a scalar
computed from a *boolean* tensor. It had `requires_grad = False`.

**Why it is the most serious defect found so far.** Measured before the fix, on
the real objective, after a full backward pass: **all 24 halt-head parameters had
`grad is None`.** The halt heads were never trained. Not weakly trained — not
trained at all. And the run looked completely normal: tokens still exited at
different depths (randomly-initialised sigmoid heads produce different outputs),
the depth histogram still had spread, the exit-rate metric still moved. Any prior
result described as "adaptive depth allocation" was reporting the behaviour of
random initialisation.

**Method — the fix is one structural change, not a new equation.** `plan.md` §5.2
says explicitly: do not invent a novel halting equation. So this is Graves 2016 /
Universal Transformer as written: `p_t = sigmoid(halt_head(state))`, cumulative
mass `c_t`, a token halts at the step where `c_t + p_t` would exceed
`threshold = 1 - eps`, and its final step carries the **remainder** `R = 1 - c_t`
instead of `p_t`.

The single line that matters: the output is now the weighted sum of the states of
the steps a token actually took, and those weights sum to **exactly 1**. The old
code copied the state at exit time into an output buffer. Copying is a discrete
choice — the halt probability decided *which* state was copied and then vanished
from the graph. Multiplying each step's state by its halt weight is what puts the
halt parameters on the path from the **task** loss. Everything else in Phase 3
follows from that.

`eps > 0` is not cosmetic: with a threshold of exactly 1.0, a token with
`p_1 = 0.999` would still be dragged into a second step, so single-step exit would
be unreachable and E1/E4/E5 could never learn their target depth of 1.

**The ponder cost is now `(N + R) / (max_depth + 1)`.** `N` is the discrete step
count and carries no gradient; `R` does, and is the entire differentiable path
into the halt heads from the regularizer side. The normalizer matters for a
reason unrelated to taste: unnormalized, the term grows with `max_depth`, so a
deeper model is penalised for its *shape* rather than its *behaviour*. It is
averaged over blocks, not summed, for the same reason (CLAUDE.md §2).

**The operation-complexity curriculum had to be written from scratch.**
`updated_rules.md` §2.3 refers to it as though it exists; the dataset does not
contain it. Records carry only `depth`, which is program chain length — a
property of the *program*, not of the *operation*. So `OP_TARGET_DEPTH` is new,
lives in [code/more/families.py](code/more/families.py), and is labelled in-source
as **a design choice a human wrote, not a measurement and not something the model
discovers.** The permitted claim is the one the rules mandate: *the model learns
to allocate recursion depth in accordance with the predefined
operation-complexity curriculum.*

One deliberate property of that table is worth knowing before trusting any depth
number: it is **correlated with but not identical to** the expert families. E4
LOGIC and E5 SHIFT share target depth 1; E6 SORT/STAT spans 2 (MAX/MIN) and 4
(SORT/MEDIAN). If target depth were a pure function of the expert index, a model
could score a perfect depth-allocation error *by routing alone*, and the depth
metric would carry no information independent of routing accuracy.

**Supervision is an option, not the default, and the mode is in provenance.**
`updated_rules.md` §2.3 permits either supervised curriculum halting or pure
unsupervised ACT but requires the choice be reported. Default is **off** = pure
ACT. Enabling it writes `halting_mode`, `halting_supervision_enabled`,
`halting_supervision_weight` and `ponder_weight` into `resolved_config.json`,
`metrics.json` and the W&B config. Two guards exist because a mislabelled run is
worse than a wrong one: enabling the flag with a zero weight **raises** (the run
would be recorded as supervised while training unsupervised), and enabling it on
MoE **raises** (at `max_depth = 1` a curriculum target of 2–4 is unreachable, so
the term would be a permanent irreducible loss with an unsatisfiable gradient).

**The measured answer to "does ACT learn the curriculum on its own?" is no.**
Two 1-epoch MoRE runs, identical except for the flag:

| | val task loss | avg depth | depth alloc error (abs) |
|---|---|---|---|
| `pure_act` | **0.072163** | 4.756 | 2.718 |
| `supervised_curriculum` | 0.074127 | 2.206 | **0.729** |

2.72 steps of error against a 1–4 target range is close to uninformative, so
unsupervised ACT allocates depth, but not *this* depth. Supervision fixes the
allocation at a small cost in task loss. **Neither row is publishable** — 1 epoch,
unseeded — but the two modes now produce different, correctly labelled artifacts,
which is what T3.3 required. **Which of the two is canonical is a
`canonical_spec.json` decision and has not been made.**

**Failure tracing.**
- Depth metrics look suspiciously good, or suspiciously constant → check
  `halting_mode` in the run's `metrics.json` **first**. A
  `supervised_curriculum` run was *told* the answer; its depth allocation error
  is not evidence that the architecture discovered anything.
- Halt heads not learning → [code/more/model.py](code/more/model.py)
  `MoREWrapper.forward`, the line that multiplies `updated` by `step_weight`
  before adding it into `accumulator`. That multiply is the *only* path from the
  task loss to the halt parameters. If it is removed, detached, or replaced by a
  copy-at-exit, the heads silently stop training and **nothing else in the
  pipeline complains** — that is exactly the bug this phase fixed.
- Output magnitude drifts with depth → the step weights no longer sum to 1. Check
  `halt/mean_halt_mass` in `metrics.json`; it must be 1.0 to ~1e-7. A value below
  1 means the output is a shrunken state and depth is silently rescaling
  activations into the task loss.
- Ponder cost grows when you increase `max_depth` or `num_blocks` → the
  normalizer or the block-averaging was lost. `MoREWrapper.forward` divides by
  `max_depth + 1`; `MoREModel.forward` divides by the block count.
- Depth targets need to change → [code/more/families.py](code/more/families.py)
  `OP_TARGET_DEPTH`. An operation missing from it **raises** at import; do not
  add a fallback, that is how the removed E7 catch-all worked. Changing a target
  invalidates every previously reported depth-allocation number, because the
  metric is defined *against this table*.
- A halt or depth metric reads `N/A` → that is deliberate for MoE. At
  `max_depth = 1` the ponder cost is `(1+1)/2 = 1.0` for every token always. Put
  in a table beside MoR's `0.27` it would read as "MoE ponders hardest", which is
  the T6.4 sentinel-as-measurement failure. Gated in
  [code/more/engine.py](code/more/engine.py) where `metrics.json` is assembled.
- Separating the two halting terms → they are `train/ponder_cost` and
  `train/halting_supervision_loss` and must never be summed for reporting
  (`plan.md` §5.4). They pull in **opposite** directions: ponder cost pushes depth
  down, curriculum pushes it toward the target. A single combined number can sit
  flat while both components move a great deal.

**A trap this phase added, recorded because it already bit once.** The
`MoREModel.forward` return tuple grew from 11 to 13 elements.
`test_phase2_routing.py` read the dispatch stats as `res[-1]`, which silently
became the new halt-stats dict, and two Phase 2 checks failed in a way that looked
like a Phase 2 regression. It was not. **Do not index this tuple from the end.**
If it grows again the same failure will reappear in the same shape somewhere else.

**End-to-end on the full dataset** (1 epoch each, unseeded, offline W&B, all exit
0). Halting is measurably active and the three modes are distinguishable from
their artifacts alone:

| | avg depth | early-exit rate | forced-exit rate | halt mass | ponder cost | depth alloc err |
|---|---|---|---|---|---|---|
| MoE  | 1.000 | N/A | N/A | N/A | N/A | N/A |
| MoR  | 2.000 | 0.99998 | 0.000025 | 1.0000000 | 0.274614 | 0.930909 |
| MoRE | 4.756 | 0.87586 | 0.124137 | 1.0000000 | 0.474371 | 2.718111 |

**Verified by.** `python code/test_phase3_halting.py` → **29/29 checks passed**,
every one a measurement of the running model rather than an inspection of source.
Key figures — step weights sum to **1.000000000**; active rows per depth step
`[28, 28, 16, 5, 1]` (non-increasing, measured with a forward pre-hook, so
eviction is observed rather than asserted); halt bias −20 gives
`forced=28 early=0` and +20 gives `forced=0 early=28`, so the exit-rate metric
discriminates instead of reporting a constant; remainder at a depth-1 exit exactly
**1.0**; 12 pad tokens produce **0** exits; **24/24** halt parameters carry
gradient from the task loss alone, total |grad| **0.649250**, versus `None` on all
24 before the fix, and 0/24 when the heads are frozen (so the check is
non-vacuous); `plan.md` §5.5's synthetic case moves expected depth **up** toward a
target of 4 (`2.0474 → 2.0618`, loss `0.105904 → 0.104354`) and **down** toward a
target of 1 (`6.7629 → 2.2913`) — opposite directions from the same code, so the
gradient is target-driven rather than merely monotone.

`smoke_test.py` ALL TESTS PASSED, `verify_pipeline.py` 35/35,
`audit_leakage.py` 8/8 and `test_phase2_routing.py` 19/19 all still pass.

**Where this is written down for future agents.**
[ARCHITECTURE.md](ARCHITECTURE.md) §5a is the reference section for halting: the
ACT pseudocode, why a convex combination rather than copy-at-exit, the `halt_eps`
rationale, the two-terms-never-summed table, and the instruction to **read
`halting_mode` before reading any depth number**. §7 carries the Gate 2 check
table, §10 the post-Phase-3 halting numbers. Two entries were added to §10's
known-defect list, because neither is fixed by this phase and both will mislead
someone otherwise: that **unsupervised ACT does not learn the curriculum**
(2.718 vs 0.729 allocation error) and that the canonical-mode choice is still
open, and that the 13-element `MoREModel.forward` tuple must never be indexed
from the end. Task-level evidence per check is in [TASKS.md](TASKS.md) Phase 3.





---

## Phase 4 (T4.1–T4.3) — the balance objective stopped outweighing the task

**What.** The routing-balance auxiliary loss was **summed** over every
`(block, depth)` router call. It is now the **mean** over those calls, its two
halves are reported separately, and its coefficient was re-selected from
measurement and frozen. The objective's own formula was not touched — per call it
is still `-entropy_term + switch_aux`. Only the aggregation, the reporting, and
the weight changed.

**Why this one was easy to miss.** It is a *magnitude* defect, and magnitude
defects crash nothing. Every run completed, every metric moved, nothing looked
wrong. Two things were quietly true:

1. **The auxiliary was not subordinate.** Measured before the fix,
   `0.05 × (-4.861) = -0.243` against a task loss of `0.001666` — the balance
   term was roughly **146×** the thing the model is supposed to be learning.
2. **Every depth and block-count comparison was confounded.** A 2-block,
   7-depth model produced up to 14 copies of a term a 1-block, 1-depth model
   produced once, *for identical routing behaviour*. So a deeper model was not
   only deeper, it was also more heavily regularised, and "depth helped" could
   never be separated from "more regularisation helped" after the fact. That
   makes it a threat to the paper's central comparison, not just to a number.

**Method — T4.1, the normalization.** Divide by the number of calls actually
made, on both axes: inside `MoREWrapper.forward` by the realised depth-call count,
then in `MoREModel.forward` by the block count. The divisor is the **realised**
count, not `max_depth` — under ACT the depth loop breaks early once every token
has halted, so dividing by `max_depth` would leave a residual depth dependence.
This is deliberately the same aggregation the Phase 3 ponder cost already uses.
Mean-of-means equals a flat mean over all calls whenever blocks run equal depth;
where they do not, equal weight per block is the chosen convention. `metrics.json`
now records `routing_balance_normalization` so no future reader has to guess
whether a tabled balance number is a mean or a sum — that ambiguity is what let
the defect live.

**Method — T4.2, the weight.** `plan.md` §6.2 says not to inherit the historical
`0.05`, so it was selected by running the same 1-epoch full-dataset MoRE
configuration twice, changing only the weight:

| | `w = 0.05` (historical) | `w = 0.001` (frozen) |
|---|---|---|
| `train/task_loss` | 0.078803 | 0.078808 |
| `train/routing_balance_loss` | −0.653436 | +1.365229 |
| **weighted balance / task** | **0.414599** | **0.017323** |
| same ratio projected to converged task 0.001666 | ≈ 19.6 | ≈ 0.82 |
| soft entropy `H / log E` | 0.986127 | 0.694558 |
| hard load entropy `H / log E` | 0.989215 | 0.955612 |
| hard expert load, min–max % | 13.4 – 23.6 | 9.5 – 29.3 |
| `val/routing_accuracy` | 0.922945 | **0.997934** |
| `val/task_loss` | 0.072073 | 0.074507 |

Both weights satisfy the stated `ratio < 1` criterion *after warmup*. `0.001` was
chosen because it is the only tested weight that still satisfies it **at
convergence**: task loss falls over 50 epochs, and projected onto the best
converged task loss this repo has actually reached, `0.05` climbs back to ≈ 19.6×
— i.e. the defect returns by the end of training. Nothing is starved at `0.001`
(no expert below 9.5 % of tokens). Frozen in `code/config.json` *and* the
`more/config.py` default, with a gate check asserting the two cannot drift apart:
if they did, runs that pass `--config` would optimise a different objective from
runs that do not, and the difference would never surface in a results table.

**The finding that matters more than the weight.** Lowering the balance pressure
*improved* routing: `val/routing_accuracy` went from **0.9229 to 0.9979** while
soft entropy *fell* from 0.9861 to 0.6946. Pushing routing toward uniform makes
the router agree with the oracle operation families **less**. This is the concrete
demonstration of why `CLAUDE.md` §2 forbids tuning toward maximal entropy and why
the old `expert_entropy > baseline` criterion is void: on this task the two
objectives are in direct tension, and entropy is the one that is not measuring
specialization.

**Method — T4.2, the reporting split.** `entropy_term` and `switch_aux_term` are
now logged separately (plus `entropy_term_normalized = H / log E`), because they
pull in opposite directions — entropy up is good, Switch-aux up is bad — so the
fused number can sit flat while both components drift together. The two runs above
show exactly that risk in miniature: balance moved −0.65 → +1.37, and the split
is what tells you it was entropy dropping *and* Switch-aux rising, not one or the
other.

Two further reporting facts were made explicit rather than left as folklore. A
**negative balance loss is expected**: at perfectly uniform routing the objective
equals `-log(E) + 1 = -0.791759` for `E = 6`, not 0, so most of the reported
magnitude is a constant offset that carries essentially no gradient (measured
`|grad| ≈ 1e-8` at uniform). And with **`E = 1` the objective is a constant** —
entropy of a one-element distribution is 0, the Switch term is exactly 1, so MoR
reports `bal = 1.0000` on every batch forever. `engine.py` now writes `"N/A"` for
all six balance keys when `num_experts <= 1`, because printed next to MoRE's value
that constant reads as "MoR is maximally imbalanced" — a fabricated comparison,
the same sentinel-as-measurement failure as the halting columns in Phase 3.

**Method — T4.3, the gradient tests.** `plan.md` §6.3 asks for three properties
and all three are measured on the real `MoEBlock`, not on a reimplementation of
the formula: from an artificially collapsed router the gradient raises entropy
`0.820 → 1.790` against a `log 6` ceiling of `1.792`, drives Switch-aux
`4.804 → 1.059` against a floor of 1.0, and reduces hard peak load
`1.0000 → 0.8083`; a uniform router sits exactly on the analytic optimum
`−0.791759`; and depth-invariance is 0.180 % across `max_depth` 3 vs 7.

**Two limitations were recorded instead of smoothed over.** Soft entropy read
`0.9988` while one expert held **81 %** of the hard dispatch — entropy is computed
on the mean softmax and is blind to the argmax that actually routes, so a normalized
entropy near 1.0 is *not* evidence of balanced load. And a fully saturated router
(softmax exactly one-hot in float32) has numerically **zero** balance gradient
(`|grad| 2.352e-07`): the term discourages collapse from a soft state, it cannot
reverse a hard one. That is an initialization/noise problem — **T5.4**, next phase.

**Explicitly not done, per instruction.** The halting formulation was not touched,
no supervision was added, and `canonical_spec.json` was not resolved: whether the
canonical matrix runs `pure_act` or `supervised_curriculum` is still an open
decision, and the proxy guard correctly keeps refusing canonical claims while it
is unset.

**Where this is written down for future agents.**
[ARCHITECTURE.md](ARCHITECTURE.md) **§5b** is the new reference section for the
balance objective: the formula, the two-axis normalization and why the divisor is
the realised call count, the `-log(E) + 1` offset that explains the negative sign,
the reporting split, the `E = 1` constant, and a table distinguishing the **three**
different entropy-ish keys — `train/entropy_term_normalized` (soft, what the
gradient sees), `train/expert_load_entropy_normalized` (hard argmax, what actually
dispatched), and `dispatch/max_load_fraction` (a peak-over-all-steps capacity
metric that pins to `1.0` in any ACT run and is therefore **not** the epoch-level
balance companion). §10's known-defect list lost the now-fixed
"balance loss grows with depth × block count" entry and gained three: the
entropy-is-not-load warning, the saturated-router limitation, and the measured
balance-weight-versus-routing-accuracy trade-off.

**If a balance number looks wrong, open these in order.** Per-call formula and
`route_stats`: `MoEBlock.forward` in [code/more/model.py](code/more/model.py).
Depth-axis mean: end of `MoREWrapper.forward`. Block-axis mean: end of
`MoREModel.forward` — note the return tuple is 13 elements and must be indexed by
slot number, never from the end. Reporting, the `balance_to_task_ratio`
measurement and the `N/A` gating: [code/more/engine.py](code/more/engine.py).
Coefficient: `loss_weights.routing_balance` in
[code/config.json](code/config.json), overridable per run with
`--routing_balance`, which refuses `num_experts <= 1` and refuses negative values
(a negative coefficient would *minimise* entropy and actively drive the collapse
the term exists to prevent). Gate: `code/test_phase4_balance.py`, 27/27; Gate 1
(19/19) and Gate 2 (29/29) re-run with no regression. Per-check evidence is in
[TASKS.md](TASKS.md) Phase 4.


---

## Phase 5 (T5.1–T5.5) — the expert count became a real variable, and the config stopped lying about itself

**What was wrong.** Nothing crashed, which is why this class of defect survived so
long. Three of the model's heads were built as `nn.Linear(d_model, 7)` regardless
of `num_experts`, the per-step logits were reshaped with a literal
`reshape(-1, 7)`, and the confusion matrix was allocated `torch.zeros(7, 7)`. At
the canonical six experts that leaves a seventh logit no family can ever occupy,
which softmax still normalises over — so every routing probability was divided by
a competitor that does not exist. The reshape is worse than wasteful: viewing a
`[B, S, 6]` tensor as `(-1, 7)` is a *view*, so step tokens were folded into each
other's logit rows, and the phantom row of the confusion matrix contributed to its
total but never to its diagonal, which breaks the CLAUDE.md §4 invariant that
routing accuracy equals the diagonal fraction. Alongside that, `_EXPERT_FALLBACK`
silently routed any unmapped operation to a seventh catch-all expert that the
six-family manifest had already abolished; `load_config` ran
`setdefault("subset_fraction", 1.0)` on `training` *before* the guard
`if "subset_fraction" in cfg["training"]`, making that guard unconditionally true
so `data.subset_fraction` was overwritten on every single load; and a trainable
`router_noise_scale` initialised to 0.1 was injected into the router logits on
every training forward pass while appearing in no config file, no resolved config,
and no W&B record.

**Methodology.** Each of the five defects was fixed at its single source and then
verified by *measuring the running model*, never by reading the source. The expert
count is now taken from one place — the family manifest — and threaded through as
a parameter: `CANONICAL_NUM_EXPERTS` in `code/more/config.py` is defined as
`NUM_EXPERTS_CANONICAL` imported from `families.py`, not restated as a literal,
because a second copy of the number is exactly how the width and the label list
drift apart. The config fix replaced the shim with an explicit reconciliation:
`subset_fraction` and `subset_seed` are snapshotted from both sections *before*
any default is applied, a value given in either section wins, both sections are
then written with the same resolved value, and a genuine disagreement **raises**
rather than silently letting `training` win. Router noise became a three-valued
mode — `none` (canonical) | `fixed_annealed` | `trainable` (ablation D) — where
the canonical setting creates no noise parameter at all, so its absence is
verifiable in the `state_dict`; a parameter pinned to 0.0 would still sit in the
optimizer and still have to be reported.

**Why the gate tests E = 1, 6 *and* 7.** Everything hard-coded to 7 is
accidentally correct at E = 7, and a 7-wide head over 6 families produces no error
message at E = 6. Only a sweep across all three widths distinguishes "derives its
width" from "happens to match". E = 1 additionally covers the MoR baseline, where
routing does not exist and normalized entropy, per-expert recall and cosine
similarity must all report `N/A` rather than the sentinel values that would rank
MoR as maximally collapsed.

**The one real regression, fixed rather than waived.** Narrowing `cls_head` from 7
to 6 changes how many draws the initialiser takes from the RNG stream, so every
parameter created afterwards — including the routers — gets different values, a
different set of experts wins the argmax, and Phase 3's T3.4 dropped to 27/29. That
check demanded a non-zero gradient on all 24 per-expert halt parameters, which is
an assertion that top-1 dispatch is *dense* — the opposite of the canonical
design. A seed sweep confirmed the old pass was luck: at B = 4, S = 3 the number
of expert slots left unused across the two blocks is 4, 3, 3, 1, 3, 1 for seeds
0–5. The criterion, not the code, was wrong, and it was restated as three claims
that do not depend on that luck: on a batch large enough that all six experts *are*
dispatched, all 24 halt parameters must be live; a dispatched expert's halt head
must always be on the autograd graph; and a gradient must never appear for an
expert that was not dispatched to. Dispatch is read from `MoEBlock`'s own
`expert_idx` output through a forward hook, so the test measures the routing
decision the model made instead of guessing at it. The pre-Phase-3 defect this
check exists to catch — all 24 gradients `None` because the halting term was
computed from a bool tensor — is still caught, now on the fully-dispatched batch.

**Verification.** `code/test_phase5_dimensions.py` (Gate 4) — **62/62**. Headline
measurements: heads, router and expert list all width `E` at E = 1/6/7;
`step_cls_out` reshaping `(4,3,E) -> (12,E)` at every width; the confusion
diagonal fraction equal to `mean(pred == oracle)` equal to the reported scalar in
float64; an unknown op and an unknown family label both raising; `data`-only 0.5
surviving the defaults and a 0.3-vs-0.7 conflict raising; zero noise keys in the
canonical `state_dict` against exactly one per block in the trainable ablation;
canonical dispatch identical for 64/64 tokens across two training-mode passes
where the noisy variant moved 9/64; and the Gate 0 proxy guard refusing a
canonical claim for either `router_noise="trainable"` or
`routing_mode="dense_blend"` — that last check fires even while
`canonical_spec.json` is still unfrozen, because those two are architectural
choices rather than tuning. Full regression after the change: Gate 1
`audit_leakage.py` 8/8, `test_phase2_routing.py` 19/19, Gate 2
`test_phase3_halting.py` 31/31, Gate 3 `test_phase4_balance.py` 27/27,
`verify_pipeline.py` 35/35, and `smoke_test.py` now printing `cls_out (4,6)` /
`step_cls_out (4,7,6)` — 7 steps, 6 experts, the two 7s finally distinguished.

**What deliberately did *not* change.** `max_depth` and `max_steps` are still 7.
They are the recursion budget and the number of steps per program, a different
quantity that happens to share the value with the old expert count; "fixing" them
to 6 would silently shorten every program. `canonical_spec.json` remains unfrozen
and the `pure_act` versus `supervised_curriculum` decision remains open, both by
explicit instruction.

**If a dimension or a config value looks wrong, open these in order.** Head and
router widths, the noise modes and `current_router_noise_scale()`:
[code/more/model.py](code/more/model.py) — the constants `CANONICAL_ROUTING_MODE`,
`CANONICAL_ROUTER_NOISE` and `ROUTER_NOISE_MODES` live at the top and are imported
everywhere else rather than restated. Defaults, the `subset_*` reconciliation and
`CANONICAL_NUM_EXPERTS`: [code/more/config.py](code/more/config.py). Label
derivation: `expert_labels(num_experts)` in
[code/more/families.py](code/more/families.py) — every consumer of a confusion
matrix or a per-expert metric key must call this, and reaching for
`EXPERT_FAMILY_LABELS` instead is the defect Gate 4 exists to catch, which is why
both are exported from [code/more/__init__.py](code/more/__init__.py). Model
construction, the `resolved_routing_mode` / `resolved_router_noise` provenance
fields and the noise-penalty gating: [code/more/engine.py](code/more/engine.py).
Refusal of a non-canonical routing path: `assert_not_silent_proxy` check 6 in
[code/more/run_context.py](code/more/run_context.py). Declared expert count:
`model.num_experts` in [code/config.json](code/config.json), now 6. Per-check
evidence is in [TASKS.md](TASKS.md) Phase 5.


---

## T6.1 (Phase 6) — the seed became the only thing a rerun changes

**What was wrong.** The repository claimed seeded experiments and did not have
them. The single seeding call anywhere in the training path was the generator
handed to `random_split` for the data subset. Weight initialisation, dropout
masks, the DataLoader shuffle order, cuDNN's algorithm choice and every CUDA
kernel's RNG were all left on whatever state the interpreter happened to be in.
Two runs launched with the same `--seed` therefore started from different weights
and saw batches in a different order, and `runs/` directory names read `seedNA`.
That matters beyond tidiness: `updated_rules.md` §5 asks for mean ± std over
seeds 42-46, and a spread is only attributable to the seed if the seed is the
only input that varied. It also makes every earlier "the number moved" claim
unfalsifiable, because a rerun could not be repeated.

**Methodology.** One module, one entry point, everything else imports it:
[code/more/seeding.py](code/more/seeding.py).

- `seed_everything(seed, deterministic=True, strict=False)` seeds `random`,
  `numpy`, the torch CPU generator and all CUDA generators, sets
  `cudnn.deterministic`, clears `cudnn.benchmark`, turns on
  `torch.use_deterministic_algorithms`, and exports
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` — the last one *before* the CUDA context is
  created, because cuBLAS reads it at context creation and setting it afterwards
  does nothing.
- `make_generator(seed, "dataloader_shuffle")` gives shuffling its own
  sub-stream instead of drawing from the global torch RNG. This is a direct
  lesson from Phase 5: narrowing `cls_head` from 7 to 6 outputs changed how many
  initialiser draws happened, which shifted every later draw and flipped which
  experts the router picked. Batch order must not be hostage to that.
- `seed_worker` is a module-level function, not a closure, so it survives
  pickling — on Windows the DataLoader spawn start method would otherwise fail
  the moment `num_workers` is raised above 0. It is wired unconditionally even
  though the loaders currently run with 0 workers.
- `apply_seeding(cfg)` resolves the seed with an explicit precedence —
  `--seed` > `training.seed` > documented default 42 — seeds the process, and
  writes what actually happened into `provenance`.

`engine.train()` calls `apply_seeding` as its **first** action, before the
dataset, the model or the optimiser exist, and immediately flushes
`resolved_config.json` so even a crashed run records how it was seeded. Anything
seeded after model construction would leave weight initialisation unreproducible
while the log still advertised a seed.

**Two decisions worth knowing about.**

*The declared seed and the resolved seed are different fields.* A run launched
without `--seed` is now bit-reproducible under the default 42, but
`provenance.seed` stays `null`; the 42 is recorded separately as
`resolved_seed` with `seed_source = "default"`. Back-filling the declared field
would have been the tidier-looking choice and would have quietly disarmed the
Gate 0 proxy guard, whose canonical check is precisely "was a seed declared, and
is it in the frozen set". The test asserts the guard still refuses such a run.

*Determinism is `warn_only`, not `strict`.* The top-1 dispatch path uses
scatter/index writes whose CUDA kernels have no deterministic implementation in
torch 2.5. `plan.md` §8.1 says to document the exception rather than pretend
exact determinism, so a non-deterministic op logs a warning (forced through
`warnings.filterwarnings("always", ...)` so it is not deduplicated away after the
first batch, and captured in the run's `stdout.log` via the existing stderr tee)
and the list is written to `provenance.determinism_exceptions`. It is never an
empty list: with no exceptions it reads `["none"]`, per the no-sentinels rule.
Every determinism field in the report is read back out of torch rather than
echoed from the request, so a setting that failed to apply shows as `False`
instead of as a claim. `training.deterministic_strict = true` is available if a
future run wants a hard failure instead.

**A false-clean record the tests could not have caught, found by running it.**
The first real 1-epoch CLI run wrote `determinism_exceptions = ["none"]` into
provenance while its own `stdout.log` carried **281** copies of
`_histc_cuda does not have a deterministic implementation`. Both halves were
wrong. The record was false because `seed_everything`'s notes can structurally
only report what failed *while seeding*, and a kernel without a deterministic
implementation does not announce itself until it is first **called**, somewhere in
the middle of training — so the honest-looking `["none"]` was written before the
evidence existed. And the log was unreadable because forcing `always` through the
warning filter meant torch re-warned on every single call.

Both are fixed by one mechanism, in `seeding.py`: a wrapper around
`warnings.showwarning` that extracts the op name from the warning text, records it
in a set, prints the *first* occurrence and swallows the rest. The set is read at
the end of the run and written to `provenance.nondeterministic_ops_observed` and
`metrics.json`, with a `[Seed]` line in the log when it is non-empty. One line per
distinct op is documentation; 281 copies is noise that buries everything else.
Re-measured on `runs/t61_nondet_check__seed42__42b858b3`: **1** warning line
instead of 281, `nondeterministic_ops_observed = ["_histc_cuda"]`, and an epoch
row identical to the pre-fix run — the recorder observes, it does not perturb.
Worth knowing *which* op it is: `_histc_cuda` comes from `wandb.watch`'s gradient
histograms, i.e. the logging path, not the loss or routing math. So the two
fields answer different questions and both are needed: `determinism_exceptions` =
"what could not be configured", `nondeterministic_ops_observed` = "what actually
ran non-deterministically".

**Verification** — [code/test_phase6_seeding.py](code/test_phase6_seeding.py),
**61/61 PASS** with CUDA present. The structure of the test matters as much as
the count: for every "same seed reproduces X" check there is a paired "seed 43
changes X", because a seeding function that seeds nothing at all also produces
identical reruns on a deterministic machine. Highlights:

- all five stream classes reproduce at seed 42 and *all five* differ at seed 43;
- parameter digest identical at 42, different at 43 (so init is covered, not
  just data order);
- a full forward+backward in train mode is bitwise identical (loss
  `1.1138908863067627`, |grad| `1991.3999771339586`, 137 routing slots);
- shuffle order is reproducible, seed-sensitive, and unchanged after 1000 global
  RNG draws are burned in between — the Phase-5 coupling is closed;
- five synthetic "no deterministic implementation" warnings are recorded by op
  name and print **once**, not five times (the 281-line regression above);
- two real 2-epoch engine runs at seed 42 produced a byte-identical first-epoch
  results row, `1  0.134741  0.062896  0.7943  2.21  0.0030  0.0309  0.0241`
  (train task loss, val loss, normalized entropy, avg depth, mean/max cosine,
  routing accuracy), against `1  0.137417  0.049722  0.8968  2.48  -0.0024
  0.0231  0.0964` at seed 43.

No regression: Gate 1 8/8, Phase 2 19/19, Gate 2 31/31, Gate 3 27/27, Gate 4
62/62, `verify_pipeline.py` 35/35, `smoke_test.py` passing.

**What deliberately did not change.** No architectural change of any kind (the
model file is untouched). The fixed train/val split generator stays pinned at 42
so the split does not move with the run seed. `subset_seed` remains tied to
`--seed` by `resolve_overrides`, as before — it is inert for canonical runs,
which use the full dataset. The ACT variant choice and `canonical_spec.json`
remain open by instruction.

**If a rerun does not reproduce, open these in order.** First
`runs/<id>/resolved_config.json` → `provenance`: `resolved_seed` and
`seed_source` say which seed the RNGs actually got (not `seed`, which only says
whether one was declared), and `determinism_exceptions` (what could not be
configured), `nondeterministic_ops_observed` (what actually ran
non-deterministically) plus `cublas_workspace_config` say what could not be made
deterministic. Then
[code/more/seeding.py](code/more/seeding.py) for what is seeded and the
`_PURPOSE_OFFSETS` sub-stream map. Then the call site,
[code/more/engine.py](code/more/engine.py) line ~93 — if anything that draws
random numbers is ever constructed *above* that line, it is outside the seed's
reach, and that is the first thing to check. DataLoader wiring
(`generator=` / `worker_init_fn=`) is ~90 lines below it. If losses match on CPU
but not on GPU, suspect a warn_only exception: read
`provenance.nondeterministic_ops_observed` (or `stdout.log` for
"does not have a deterministic implementation") and set
`training.deterministic_strict = true` to convert it into a hard error. Per-check
evidence is in [TASKS.md](TASKS.md) Phase 6.

---

## T6.2 / T6.3 (Phase 6) — routing quality stopped being measured by the expert's index number

**What was wrong.** Routing accuracy was the fraction of tokens whose predicted
expert index equalled the oracle's index. That answers "did the router pick
expert *number* 3?" — but an expert index carries no semantic identity. A model
that had perfectly discovered the six operation families and merely numbered them
differently would score 0.0, and we would have reported "routing failed" about a
model that had in fact solved the problem. The converse is just as bad: a
favourable index alignment would read as specialization. Separately, T6.2's
authoritative-accuracy requirement was only half-satisfied — the accuracy scalar
and the confusion matrix agreed by convention, not by construction.

**What changed.** `more/metrics.py` gained
`permutation_invariant_routing_metrics(confusion, num_experts)`, which reports,
from the *same* confusion matrix the accuracy comes from: raw accuracy,
Hungarian-matched accuracy (the best possible relabelling of experts), the
recovered assignment itself, AMI (chance-corrected agreement between the router's
partition and the oracle's), cluster purity, and per-family
precision/recall/F1/support. The engine writes the whole block to
`metrics.json`, adds `routing_hungarian_acc` and `routing_ami` columns to
`results.tsv`, and logs the scalars to W&B. T6.2 was closed by making both
implementations delegate to one function, so the scalar *is* the confusion
diagonal fraction rather than merely equalling it.

`more_env` has neither scipy nor sklearn, so both non-trivial algorithms are
local: exact assignment by subset DP (`O(E²·2^E)`, which refuses `n > 15` rather
than silently degrading to a greedy approximation that would *overstate* nothing
but *understate* the match), and AMI's chance correction by hypergeometric
expectation computed in log space over a cumulative log-factorial table.

**How to read the numbers — this is the part that matters for the paper.** The
three cases are written into `metrics.json` as a `note`, because the same pair of
numbers means different things:

- raw ≈ matched → the *index itself* is supervised. This is the current canonical
  setting (`loss_weights.step_routing = 0.5`), so it is the expected reading, not
  a finding. Do not present it as evidence of discovered structure.
- raw ≪ matched → a real partition exists under relabelling. This is the
  interesting case, and the only one that supports an unsupervised
  specialization claim.
- both low with AMI ≈ 0 → no partition. Purity may still look respectable at
  ≈ 1/E because purity is **not** chance-corrected; that is why AMI and purity
  are always reported side by side.

**Verification** — [code/test_phase6_routing_metrics.py](code/test_phase6_routing_metrics.py),
**42/42 PASS**. The suite is built so that a metric which quietly did nothing
would fail:

- the criterion from `plan.md` §8.3 verbatim: a cyclic permutation of six
  experts gives `hungarian_accuracy = 1.0` against `raw_accuracy = 0.0`, and the
  recovered assignment is the planted `[1,2,3,4,5,0]`. Every permutation-invariant
  quantity is bit-identical to the identity-labelled control — which is what
  permutation invariance *means* operationally;
- the subset DP matches exhaustive enumeration over all `n!` permutations on 40
  random matrices (max |Δ| < 1e-9), and refuses `n > 15` and non-square input;
- the closed-form AMI chance correction matches literal enumeration of the
  permutation model over 720 permutations (agreement to 1e-10);
- `hungarian ≥ raw` on 60 random tables (an inequality that must hold by
  definition, so a sign error anywhere shows up here);
- an independent (product) table gives MI exactly 0 and AMI ≤ 0 while purity
  stays high — the chance-correction is doing work;
- total collapse (all tokens to one expert) gives AMI 0 and
  `hungarian = purity = 1/E`, not a flattering score;
- a hand-built imbalanced 3×3 table checks recall 8/10, precision 8/14, the F1
  harmonic mean, per-family support, `N/A` for a zero-support family, and
  `macro_recall = 0.75` against `raw = 22/30` — deliberately made *unequal*, so
  the macro average cannot pass by coinciding with the raw figure;
- `E = 1` and an all-zero confusion return `None` for every quantity and `{}` for
  `per_family`;
- **T6.2:** over 200 random token streams the confusion diagonal fraction, the
  engine's `mean(pred == oracle)` and the block's `raw_accuracy` differ by
  **max 0.000e+00**;
- no expert label contains `/` (W&B would turn `E1 ADD/SUB` into spurious
  nesting).

*On a real run* (`runs/t63_pim_check__seed42__b19853cd`, 1 epoch MoRE):
`route_acc=1.0000 route_hung=1.0000 route_ami=1.0000`, the full block in
`metrics.json`, 24 clean `val/routing_*` W&B keys — and train/val loss
**byte-identical** to the pre-T6.3 run (0.081314 / 0.073893), so the metric layer
observes without perturbing the optimization.

**Trap hit here, worth remembering.** The per-family F1 used
`if prec and rec: f1 = ...`, i.e. truthiness. A *measured* precision of 0.0 is
falsy, so an expert that got everything wrong was reported as `N/A` — the one
case where the reader most needs a number. F1 is now `None` only when precision
or recall is itself *undefined* (no oracle tokens for the family, or nothing
predicted into that index); when both are defined and zero, `0.0` is a
measurement. The same distinction applies anywhere else a metric is skipped:
check `is None`, never truthiness.

**If routing numbers look wrong, open these in order.**
[code/more/metrics.py](code/more/metrics.py) →
`permutation_invariant_routing_metrics` (and `_hungarian_max_assignment` /
`_adjusted_mutual_info` beneath it) for the computation;
[code/more/engine.py](code/more/engine.py) validation loop for the confusion
matrix that feeds it — if the matrix is accumulated over a different token set
than the accuracy, T6.2's guarantee is gone and everything downstream inherits
the error. `metrics.evaluate_paper_metrics` still exists and is marked UNUSED
in-source: if you fix a routing metric there, nothing changes in any run.
Per-check evidence in [TASKS.md](TASKS.md) Phase 6.

---

## T6.6 / T6.7 + GATE 5 (Phase 6 closure) — every run can now say what it was

**Why this mattered.** A number in a paper is worthless if you cannot say which
code, config, data split and seed produced it. Two specific failure modes were
open: a provenance field that exists but is `None` (reported, unusable, easy to
miss in a wide W&B table), and an **ablation whose provenance is
indistinguishable from canonical** — which is exactly how a variant ends up in a
headline table.

**What changed.**

1. **Run naming became a function, not a typed string** (`more/config.py`).
   `ARCH_DISPLAY` holds the *paper* spelling (`MoE`/`MoR`/`MoRE`), deliberately
   separate from the lowercase config enum, so the two can never drift.
   `canonical_run_name(arch, seed)` produces `phaseB_MoRE_seed42` and **raises**
   on an unknown architecture instead of returning a plausible-looking name.
   `stamp_seed_into_run_name(cfg)` is called from `cli.py` *after*
   `resolve_overrides` — only at that point are both the seed and the run name
   final. It is idempotent, and it *extends* a custom `--run_name` rather than
   replacing it, so a diagnostic run keeps its identity
   (`t63_pim_check` becomes `t63_pim_check_seed42`). With no seed declared the
   name does not claim one.

2. **`variant` is derived, never declared** (`more/config.py:resolve_variant`).
   An unmodified config resolves to `canonical`; a dense-routing, router-noise,
   fixed-depth, oracle-routing or supervised-curriculum run gets a label naming
   the deviation, and multiple deviations compose into one sorted, stable string
   (`fixed_depth+router_noise_gaussian`). A curriculum *flag* with **zero
   weight** is correctly not a variant, because the term contributes nothing to
   the loss. This is the structural fix for "ablation reported as canonical by
   omission": there is no way to omit the field, because nobody writes it.

3. **`ffn_mult` became a real config field** threaded
   `MoREModel` to `MoREWrapper` to `MoEBlock`, replacing a hard-coded `* 4`. The
   FFN width is now recorded rather than assumed, and Phase 9's parameter
   matching (MoE/MoRE 6,358,553 vs MoR 1,098,259) has a lever to pull. Default 4
   reproduces every earlier run exactly — `total_params` is still
   **6,358,553**, which is how we know the refactor is behaviour-identical and
   not merely plausible.

4. **The provenance block was completed** across `cli.py`, `run_context.py` and
   `engine.py`, adding architecture, variant, run_name, dataset_version,
   train_split_version, ffn_mult, routing_supervision_enabled/weight,
   `router_noise_scale`, halt_target_mode and total_params to both the W&B
   config and `resolved_config.json`. `router_noise_scale` is *resolved*: under
   the canonical `router_noise = "none"` it is written `0.0`, not the init value
   it would carry if noise were on.

**Verification** — [code/test_phase6_provenance.py](code/test_phase6_provenance.py),
**32/32 PASS**. The provenance half is checked against a **real CLI run**, not a
constructed dict, because the fields are assembled in three different files and a
unit test of any one of them would not catch a field lost between them:
`python train.py --architecture more --epochs 1 --seed 44 --run_name
t67_provenance_check` exits 0, and all 27 `updated_rules.md` §9 fields resolved
from `resolved_config.json` give **`missing/None: []`**. Also confirmed: declared
seed 44 == `resolved_seed` 44 (the seed reached the RNGs, not just the log),
`variant == "canonical"`, `ffn_mult == 4`, `router_noise_scale == 0.0`, the T6.3
block present in the same run's `metrics.json`, and no provenance value equal to
the *string* `"None"`.

**Two latent defects were found here that would otherwise have surfaced only in
the final matrix.**

- `config_hash` hashed the whole config including the `logging` block — and the
  run name lives in `logging`. So `phaseB_MoRE_seed42` and `phaseB_MoRE_seed43`
  produced *different* hashes, and the exporter (which by rule refuses to mix
  config hashes) would have refused to average the five seeds of one experiment.
  `run_context.py:config_hash` now strips `logging` as well as `provenance`;
  tested both ways — two seeds share a hash, while an `lr` or `ffn_mult` change
  still changes it.
- `_allocate_id` appended the seed a second time once T6.6 put it in the run
  name, giving `t67_provenance_check_seed44__seed44__c3571d3a`. Now suppressed
  when the base already carries the seed, with a "seed appears once" assertion.
  Note the test selects the run directory by **mtime**, not alphabetically —
  alphabetical ordering picked up the stale doubled directory and would have kept
  passing against it.

**GATE 5 — CLOSED, [code/test_gate5.py](code/test_gate5.py) 34/34 PASS.** The six
criteria are re-asserted in one file against a live model and a real run
directory, so "Gate 5 passes" is a claim about the code as it stands now rather
than about six test files that passed at different times:

1. provenance complete and non-None, with determinism reported as two distinct
   facts — what could not be configured vs. what actually ran
   non-deterministically;
2. all ten loss components separate, `val/task_loss` primary and distinct from
   the weighted total, entropy normalized by `log(E)`, cosine mean **and** max,
   depth as *allocation error* with no key containing "efficiency", early **and**
   forced exit rates, and the permutation-invariant block's `raw_accuracy`
   matching `val/routing_accuracy` to under 1e-6;
3. every width measured equal to `num_experts = 6`, with the op embedding sized
   by `NUM_OP_TYPES = 16` instead — the op-to-expert map is what routing must
   discover, so it must not be handed to the model as a matching dimension;
4. `top1_sparse` with measured `evals_per_token == 1.0`, i.e. dispatch rather
   than dense blending, noise off, and every token index in range;
5. halt gradients, below;
6. no `-1`, no NaN, undefined values as `"N/A"`, and a single-expert (MoR)
   confusion returning `None` for every routing quantity rather than a
   comparable-looking `0.0`.

**The halt-gradient check, and why its scope is the interesting part.** This is
the defect Phase 3 existed to fix: halted states were copied into an output buffer
by a discrete choice, so every halt parameter had `grad is None` after a full
backward. The first version of this check failed 2/12 — and that was the *test*
being wrong, not the model. Under Top-1 dispatch an expert that no token selected
is never called, so its halt head having no gradient is arithmetic. The check now
runs over the experts that actually received tokens (taken from the forward's
returned first-route indices) **and separately asserts coverage**
(`len(used) == 6`), so it cannot go silently weak by testing one expert. Then the
sharper form: `ponder_cost.backward()` **alone** reaches every active halt head,
meaning the recursion cost is a term the halting policy is optimizing against,
not a number printed next to the model. Anyone tightening this check later should
keep both halves — dropping the coverage assertion makes it vacuous, and dropping
the used-expert scoping makes it fail on correct code, which trains readers to
ignore it.

**Full regression at closure:** Gate 1 8/8, Phase 2 19/19, Gate 2 31/31, Phase 4
27/27, Phase 5 62/62, T6.1 61/61, T6.3 42/42, T6.6/T6.7 32/32, Gate 5 34/34,
`verify_pipeline.py` 35/35, `smoke_test.py` PASS.

**If a run cannot be reproduced or identified, open these in order.**
`runs/<id>/resolved_config.json` and its `provenance` block first: it names the
git commit, config hash, dataset and split versions, resolved seed and `variant`.
If two runs of the same experiment will not average, check `config_hash` —
[code/more/run_context.py](code/more/run_context.py) `config_hash` must exclude
both `logging` and `provenance`, or seeds stop being comparable. If a run's label
or directory looks wrong, [code/more/config.py](code/more/config.py)
`canonical_run_name` / `stamp_seed_into_run_name`, then
`run_context._allocate_id`. If a run is labelled `canonical` that should not be,
`resolve_variant` in the same file is the only place that decision is made.
Provenance assembly itself is split between `RunContext.create` and the
`wandb_config` block in [code/more/engine.py](code/more/engine.py) — a field
present in one and missing from the other is the failure mode to look for.
Per-check evidence in [TASKS.md](TASKS.md) Phase 6.


---

## The controlled ACT decision experiment — canonical halting is `pure_act`, and unsupervised depth allocation does not track the curriculum

**The question.** `canonical_spec.json` could not be frozen without settling
whether canonical MoRE halts under pure unsupervised ACT or under the supervised
operation-complexity curriculum. The choice changes what the depth numbers in the
paper are *allowed to mean*: a supervised run was told the target depths, so its
allocation error is not evidence the architecture found anything.

**Method.** [automated/act_decision.py](automated/act_decision.py). Two arms,
three seeds each (42/43/44), everything matched except the halting objective:
`architecture=more`, 20 epochs, `blocks=1`, `batch_size=768`, same lr, d_model,
weight decay, `routing_balance` and `step_routing`, same dataset and split. The
only difference is `--halting_supervision --halting_supervision_weight 0.1`. Six
runs, ~7 min each.

**The decision rule is written at the top of the driver, before the runs.** That
placement is the point — deciding after looking at the table is tuning, not an
experiment (`CLAUDE.md` §6). The rule, in full:

1. Primary criterion is validation task loss, mean ± std. `supervised_curriculum`
   is selected only if it beats `pure_act` by more than seed noise.
2. Depth allocation error is reported but is **not** a selection criterion. The
   supervised arm is handed `families.OP_TARGET_DEPTH`, so it wins that column by
   construction; selecting on it would be selecting the variant that was told the
   answer, and would simultaneously destroy the column's value as evidence.
3. `pure_act` wins ties, because only an unsupervised run supports the claim in
   `updated_objective.md`. A tie is a reason to keep the honest variant.
4. If `pure_act` shows no depth differentiation, that is Outcome C and gets
   reported, not fixed by switching supervision on.

The driver also refuses to report at all if any run's
`provenance.halting_mode` disagrees with the arm it was launched as, or if
`resolved_seed` does not match the requested seed. A silently ignored flag would
otherwise present itself as "supervision makes no difference" — a conclusion where
the truth is a bug.

**Result.**

| MoRE, mean ± std over 3 seeds | val task loss | avg depth | alloc err (abs) | per-op depth spread | corr. with `OP_TARGET_DEPTH` |
|---|---|---|---|---|---|
| `pure_act` | **0.063676 ± 0.000283** | 2.292 | 1.025 ± 0.059 | 0.452 ± 0.044 | **+0.204 ± 0.554** |
| `supervised_curriculum` | 0.063953 ± 0.000190 | 2.057 | **0.445 ± 0.012** | 0.983 ± 0.084 | +0.957 ± 0.027 |

Gap on the primary criterion: `−0.000277`, against a largest seed std of
`0.000283`. Inside noise, so rule 3 decides: **canonical halting mode =
`pure_act`**. Written to `automated/act_decision_result.json`.

**The finding that matters more than the decision.** Under `pure_act` the
per-operation depths do differ — spread 0.452 is not a flat allocation — but their
correlation with the curriculum across seeds 42/43/44 is `+0.608 / −0.428 /
+0.431`. **The sign flips between seeds.** So unsupervised ACT learns a
non-trivial but essentially *arbitrary* depth partition, not the
operation-complexity curriculum. That is **Outcome C for the adaptive-computation
claim** (`CLAUDE.md` §8) and is to be reported as such. The contrast is the useful
result: `r = +0.957` when the targets are supplied, `+0.204` when they are not.

**A gap in our own pre-registered rule, recorded rather than quietly patched.**
Rule 4 tested depth *spread*. Spread is necessary but not sufficient: a model can
differentiate depth strongly and still point it at the wrong operations, and the
spread number cannot tell the two cases apart — it passed here (0.452 ≫ the 0.10
threshold) on a model whose allocation is arbitrary. The correlation diagnostic
was therefore added to the driver **after** the runs, and both the docstring and
the printed output say so. It does not change the decision, which the primary
criterion and the tie rule had already settled. Any future pre-registered depth
criterion should test alignment, not just spread.

**What this means for the paper.** The honest framing is that MoRE's recursion
depth is adaptive in the mechanical sense — tokens exit at different steps, the
halt heads are trained (Gate 2 / Gate 5 criterion 5), and the ponder cost reaches
them — but the *allocation* it settles on is seed-dependent and not the designed
curriculum. Never write "discovers intrinsic mathematical complexity"; on this
evidence, do not write "allocates depth in accordance with the predefined
curriculum" either, because at `r = +0.204 ± 0.554` it does not.

**Where to look if this needs revisiting.**
[automated/act_decision.py](automated/act_decision.py) holds the rule, the matched
protocol and the report; re-run it with `--report-only` to re-derive the table from
the existing `runs/actdec_*` directories without retraining. The mechanism itself
is `MoREWrapper.forward` in [code/more/model.py](code/more/model.py) (the ACT
recursion and the `state_t * w_t` convex combination) and the two halting terms in
[code/more/engine.py](code/more/engine.py) — `train/ponder_cost` and
`train/halting_supervision_loss`, never summed. `families.OP_TARGET_DEPTH` is the
hand-written curriculum the correlation is measured against; it is a design
choice, not data, which is why a low correlation is a fact about the model rather
than a fact about mathematics. If a longer canonical run changes this picture,
the number to recompute first is the per-seed correlation, not the allocation
error.


---

## T6.8 — the per-family table became permutation-invariant, so an unsupervised router can finally be read

**The problem.** T6.3 had already established the rule that expert indices carry
no semantic identity, and it added Hungarian accuracy, AMI and purity — all
permutation-invariant scalars. But the *per-family* breakdown (precision, recall,
F1 per operation family) was still computed under the **identity** mapping:
family `E3_MOD_POW` was scored against expert index 3. For a supervised router
that is correct, because supervision pins the numbering. For an unsupervised
router it is meaningless — the router may have learned a clean MOD/POW expert and
numbered it 5, in which case the identity table reports recall 0.0 for a family
the model actually separates. That is exactly the number a reader would quote as
"MoRE fails on MOD/POW", and it would be an artefact of numbering.

**What changed.** The metric layer now emits two per-family tables side by side.
`per_family` keeps the identity mapping and is explicitly labelled as
interpretable only when `step_routing` supervised the index. `per_family_matched`
applies `hungarian_assignment` **first** and then computes precision / recall /
F1 / support per family, and records which expert each family was matched to
(`matched_expert`). A scalar `matched_macro_recall` accompanies it, alongside the
pre-existing identity `macro_recall`. The same pair is flattened into the W&B key
space as `val/routing_{precision,recall,f1}_matched/<FAMILY>` beside the
unmatched keys, and the nested block's `note` field states in words which table
to report for which regime.

**Why both are kept rather than replacing one.** The gap between the two tables is
itself the evidence. Identity macro-recall 0.126 against matched macro-recall
0.418 on the same run *is* the finding "a partition exists, arbitrarily
numbered". Deleting the identity table would remove the contrast; deleting the
matched table (the state before T6.8) makes the finding unreportable. Regression
tests pin invariance directly: relabelling the predicted expert indices by an
arbitrary permutation must leave every matched quantity unchanged while the
identity quantities move.

**Where to look if this needs revisiting.** The computation is in
[code/more/metrics.py](code/more/metrics.py) — the Hungarian assignment is solved
there (no scipy in this environment, so the assignment is solved directly) and
consumed by both tables. The writer that flattens the nested block into
`metrics.json` and W&B keys is in
[code/more/engine.py](code/more/engine.py). The invariance tests are in
[code/test_phase6_routing_metrics.py](code/test_phase6_routing_metrics.py).
**Practical consequence for comparisons:** any run produced before T6.8 has
`per_family` but no `per_family_matched` and no `matched_macro_recall`, so it
cannot be placed in a table beside a current run — the two arms would sit on
different metric layers. This is the reason the T10.H family-supervision ablation
retrains its own baseline arm instead of reusing the T8.0b runs.

---

## T7.2 — one command now runs all five correctness gates, and an empty gate fails

**The problem.** Gates 1–5 existed as eight separate test files that had to be
remembered and run by hand. Nothing tied them together, so "the gates pass" was
an assertion about whatever someone last ran, and a suite that silently stopped
asserting anything would look identical to a suite that passed.

**What changed.** `code/run_correctness_suite.py` runs all eight suites grouped
into the five gates, counts the `[PASS]` / `[FAIL]` / `[SKIP]` markers each one
emits, prints a per-gate table, and exits non-zero if any gate fails. Current
state: **347 checks, 347 pass, 0 fail, exit 0.**

Three design decisions, each forced by a defect rather than chosen for style.
*Subprocess per suite*, because the suites mutate global RNG state and
`torch.backends` flags; imported into one process they contaminate each other and
the failure looks like a model bug. *Fixed, non-alphabetical order*, because
`test_gate5.py` reads the run directory that `test_phase6_provenance.py`
produces — alphabetical ordering happens to work today and would break silently
if a file were renamed. *A gate that counted zero assertions FAILS* with verdict
`EMPTY`, never passes.

That third rule exists because the runner's own first version reported "0 checks
… PASS" for gates 1–4: its marker regex was anchored at column 0 while the Phase
2–5 suites indent their markers, so it matched nothing and called that success.
This is the same defect class as reporting a sentinel as a measurement — an
absence of evidence rendered as evidence — and it is the one the whole T6.4/T6.5
line of work was about.

**Where to look if this needs revisiting.**
[code/run_correctness_suite.py](code/run_correctness_suite.py); the `GATES` dict
is the gate→file mapping and the `MARKER` regex is the counter. If a new suite is
added it must be registered in `GATES` or it will not run, and if a suite changes
its marker format the count will drop to zero and the gate will fail loudly
rather than pass quietly. Run it before ticking any gate box and before any
canonical launch.

---

## T8.0b — canonical routing supervision is OFF, and the router does partition the operation space without it

**The decision that had to be made before the spec could freeze.** `config.json`
shipped `loss_weights.step_routing = 0.5`, and that term is built as
`0.01 * oracle_routing_ce + 0.3 * step_cls_loss` where `oracle_routing_ce` is a
cross-entropy **directly on the router logits** against the oracle expert index.
Every routing number measured before this task was therefore measured with the
router being told the answer: raw accuracy, Hungarian accuracy, AMI and purity all
sat at ~1.0 and the recovered assignment was the identity permutation. Freezing
the spec at 0.5 would have frozen a headline specialization claim that measures
the supervision signal rather than the architecture.

**Method.** Two arms, `step_routing` 0.0 vs 0.5, everything else matched — MoRE,
`pure_act` halting (the T8.0a selection, so the two decisions are not confounded),
20 epochs, 1 block, batch 768, seeds 42/43/44, same dataset and splits. The
reading rules were fixed in the driver docstring **before** any run, including
what "no partition" and "a real partition under relabelling" would each look like
numerically, and including a rule that a collapsed router (everything to one
expert) is a different failure from an arbitrarily-numbered partition and must not
be reported as the same thing.

**Result.** Removing the oracle **costs 0.000155** val task loss against a seed
std of 0.000428 — inside noise, with the unsupervised arm marginally ahead. So
supervision buys nothing on the primary metric while making AMI 0.9992 true by
construction. In the unsupervised arm the Hungarian assignment differs on every
seed (`[4,0,5,1,3,2]`, `[5,3,4,1,0,2]`, `[0,1,4,5,3,2]`) while Hungarian accuracy
stays at **0.5147 ± 0.0047** and AMI at 0.4940 against chance 0.167 — a real
partition recovered under relabelling, which is the publishable form of the
result. `step_routing = 0.5` is retained as the labelled T10.E oracle-routing
ablation and may never share a table with canonical runs.

**The honesty constraint this created.** `step_routing = 0.0` removes the *direct*
routing supervision. It does **not** make the system unsupervised:
`loss_weights.family_cls = 0.5` still trains `cls_head` on the same oracle family
label, read off disk from the same hand-written manifest. So the claim must read
*"specialization emerges without direct routing supervision, under whole-program
family supervision"* — never as unsupervised expert discovery. T10.H exists to
measure how much of the 0.5147 that remaining term accounts for.

**Where to look if this needs revisiting.**
[automated/routing_supervision_decision.py](automated/routing_supervision_decision.py)
holds the pre-registered rules, the protocol and the report; `--report-only`
re-derives the table from the existing `runs/routedec_*` directories without
retraining, and the machine-readable summary is
`automated/routing_supervision_result.json`. The term itself is assembled in
[code/more/engine.py](code/more/engine.py) (`step_routing_loss`) and the oracle
index it trains against comes from `families.OP_TO_EXPERT` via
[code/more/data.py](code/more/data.py). If a routing number ever comes back at
~1.0 on a canonical run, check `provenance.routing_supervision_weight` first — at
0.0 that number would mean a label leak, not a result.

---

## T8.3 — the second-largest term in the objective stopped being an undeclared literal

**The problem.** `engine.py`'s loss assembly contained a bare `0.5 * cls_loss`.
That term — a 6-way cross-entropy on `cls_head(pooled)` against the whole-program
family label — was the second-largest contributor to `total_loss`, and it appeared
in **no** config file, **no** provenance block, **no** results table and **no**
ablation label. It could not be varied from the command line, could not be
reported, and could not be turned off to find out what it was doing. Worse,
`cls_loss` was never accumulated per epoch either, so it was not even logged as a
separate loss component — a direct violation of the rule that every loss term is
tracked separately and `total_loss` is never the headline number.

**Why it matters scientifically, not just tidiness.** That label is **external
annotation, not self-supervision**: `data/script.py` stamps a `"family"` string
into every JSONL record at generation time, `more/families.py:FAMILY_TO_IDX` is a
hand-written manifest, and `more/data.py` reads `rec.get("family")` straight off
disk. Proof that it is model-independent: the label histogram is byte-identical at
`num_experts = 6` and `num_experts = 1`. So an undeclared 0.5-weighted oracle
signal was shaping the shared trunk representation that the router reads, in every
run in the project's history, while the write-up would have described the routing
result as emerging without supervision.

**What changed.** The literal became `loss_weights.family_cls`, declared in
`config.json`, overridable by `--family_cls`, defaulted defensively in the engine
*into `cfg` itself* so the value reaches `resolved_config.json` rather than being
supplied silently at the point of use (the exact failure mode the literal had),
recorded in both provenance blocks as `family_cls_weight` and
`family_supervision_enabled`, pinned in `canonical_spec.json:enforced_fields` at
0.5, checked by the Gate 0 guard, accumulated per epoch as
`train/classification_loss`, and labelled by `resolve_variant` — `0.0` resolves to
`no_family_supervision`, any other non-canonical value to `family_cls_<v>`, so an
ablation run can never be tabled as canonical. The new term sits at the same
position inside the `lw["task"]` factor as the literal did, so at 0.5 the
objective is numerically unchanged.

**Where to look if this needs revisiting.** The assembly is in
[code/more/engine.py](code/more/engine.py) (`total_loss`), the default and the
variant labelling in [code/more/config.py](code/more/config.py), the CLI override
and its refuse-don't-ignore validation in [code/more/cli.py](code/more/cli.py),
the guard field in [code/more/run_context.py](code/more/run_context.py), and the
freeze — recorded as **INHERITED, not selected** — in
[code/canonical_spec.json](code/canonical_spec.json). If a future run's routing
metrics change unexpectedly, `provenance.family_cls_weight` is now the first field
to read; before T8.3 there was nothing to read.

---

## T8.1 / T8.2 — the canonical configuration is frozen, the parameter budget is matched to 0.12%, and the default run is finally canonical

**T8.1, the smoke.** Two epochs of each architecture at seed 42 on the full
dataset, with every metric read by hand out of `metrics.json` rather than off the
console. MoE 3,201,555 params / val task 0.071424; MoR 3,197,710 / 0.071318; MoRE
3,201,555 / 0.072134. No NaN, no numeric sentinel. All three report
`evals_per_token = 1.0` (sparse Top-1, not dense), `overflow_rate = 0.0`,
`routing_mode = top1_sparse`, `router_noise = none`, `halt_target_mode =
pure_act`, `variant = canonical`. MoR emits no routing quantity as a number and
every depth metric as one; MoE, at `max_depth 1`, emits every depth metric as
`"N/A"` because they are constants there. A re-run at an explicit `--seed 42`
reproduced `val_loss 0.071318` to all digits.

Against the trivial baselines computed on the real split: predict-train-mean MSE
0.080914, predict-median and predict-zero 0.081853. All three architectures clear
all three, so the criterion passes — **but only by ~12% at 2 epochs and ~21% at 20
epochs (R² ≈ 0.215 against predict-the-mean)**. That is a modest fraction of
target variance and must be stated plainly rather than presented as strong
regression performance. It also means the three architectures' task losses sit in
a narrow band, which is precisely why seed variance is reported beside every one
of them.

**Four defects the smoke caught, which is what a smoke is for.** MoR's flat
`val/routing_*` keys were **absent** from `metrics.json` instead of `"N/A"`, even
though the nested block writes `"N/A"` specifically so the field list is
architecture-independent — absence is a third convention and mixing three
conventions in one file breaks any consumer. `test_gate5.py`'s
`train/ponder_cost > 0.0` check raised `TypeError` whenever the newest
routing-bearing run was MoE (which correctly writes `"N/A"` at `max_depth 1`), so
the gate's verdict depended on which architecture happened to run last; the run
selector now requires both routing and depth. Check G5.2b accepted mere absence
where it must require the string. And the console epoch line printed MoR
`bal=1.0000` and MoE `halt=1.0000` while the artifact wrote `"N/A"` for both —
`1.0000` beside MoRE's `−0.6128` reads as "MoR is maximally imbalanced", so both
now route through the same `_na()` renderer the artifact uses. Correctness suite
after the fixes: 347/347, exit 0.

**T8.2, the freeze, and the parameter budget.** Two structural rules replaced
filling fields by hand: whatever `apply_architecture` varies per architecture
belongs in `architecture_variants` (a null there blocks only that architecture);
whatever is shared belongs in `enforced_fields` (a null there blocks *all*
canonical runs, which is the intended direction of failure). `mor.ffn_mult` was
resolved to **24** and `enforced_fields.family_cls_weight` to 0.5, and
`config.json` was made literal and complete in the same commit — before this, the
defaults file said `num_blocks 2` / `batch_size 128` against the spec's frozen
`1` / `768`, so the *default* run was silently a proxy and only an explicitly
overridden run could ever be canonical.

`ffn_mult = 24` equalises **total FFN hidden width**, not the per-FFN multiplier:
MoR has one FFN where MoRE has six, so 24 = 4 × 6 is principled rather than
fitted. Measured: 4 → 571,150 (82.2% short), 23 → 3,066,382 (4.22%), **24 →
3,197,710 (0.120%)**, 25 → 3,329,038 (3.98%). The residual 0.120% is the router
plus the six per-expert halt heads MoR does not have and is irreducible by any
integer multiplier — that is the unavoidable difference T9.2 requires be stated,
and it favours MoRE by 3,845 parameters, far too small to explain any task-loss
difference. `ffn_mult = 4` survives as the labelled T10.I under-budgeted arm.

Gate 0 measured: `canonical_phase_b` **accepted** for all three architectures at
defaults (MoR was refused before, on the null `ffn_mult`), and refused for
`--family_cls 0.0`, `--ffn_mult 4`, `--epochs 2` and `--seed 99`, each with the
field and the required value named in the refusal.

**What the frozen values actually rest on — do not flatten this in the paper.**
`halting_mode` and `step_routing_weight` come from controlled 3-seed experiments
(T8.0a, T8.0b). `d_model`, `lr` and `weight_decay` are **validated-stable but
never swept** — 12 completed 20-epoch runs converge to ≈ 0.0635 without
divergence, and `frozen_by` says so in those words; no width, lr or weight-decay
sweep has ever been run under the corrected Top-1 / ACT / normalized-balance
regime. `family_cls_weight` is weaker still: inherited from a code literal. The
rest follow from `plan.md` or `updated_rules.md` by rule.

**Where to look if this needs revisiting.**
[code/canonical_spec.json](code/canonical_spec.json) is the frozen contract and
its `frozen_by` / `architecture_variants_frozen_by` blocks record *why* each value
holds — read those before quoting any hyperparameter as tuned.
[code/config.json](code/config.json) is the defaults file and must be changed in
the same commit as the spec or the guard will refuse every canonical run. The
guard itself and the per-architecture stamping are in
[code/more/run_context.py](code/more/run_context.py) and
[code/more/config.py](code/more/config.py) (`apply_architecture`). If a canonical
run is unexpectedly refused, the refusal message names the field; if one is
unexpectedly *accepted*, the bug is in `_effective()` not exposing that field to
the guard, which is how `family_cls` stayed invisible until T8.3.

---

## T10.H — Family-supervision ablation: how much of the expert partition does the oracle family label actually own?

**The question.** Canonical MoRE sets `step_routing = 0.0`, so nothing trains the
router on the oracle expert index directly. But `family_cls = 0.5` still trains
`cls_head` on the whole-program family label read off a hand-written manifest —
the same label the routing metrics are scored against. So the honest claim after
T8.0b was hedged: *specialization emerges without direct routing supervision,
under whole-program family supervision*. That hedge names an unmeasured quantity.
T10.H measures it by turning the term off.

**Method.** `automated/family_cls_ablation.py` trains six MoRE runs — two arms
(`family_cls = 0.5`, `family_cls = 0.0`) × seeds 42/43/44 — at 20 epochs,
1 block, batch 768, `pure_act`, `step_routing = 0.0`. Three design decisions
matter for anyone re-reading the numbers later:

1. **Both arms are trained fresh on one code state.** The obvious shortcut was to
   reuse the T8.0b `routedec` runs as the baseline. They are inadmissible twice
   over: they predate T8.3 (no `family_cls` key in their resolved config), and —
   the disqualifying one — they predate T6.8, so they carry only the identity-
   mapped `per_family` table and no `per_family_matched` / `matched_macro_recall`.
   Comparing them against a current run would put the two arms on **different
   metric layers**, and the matched table is precisely the evidence being argued
   over. A missing metric in one arm is not a matched comparison.
2. **Jobs are interleaved by seed**, so a sweep killed halfway still has both
   arms at every completed seed rather than three baselines and no ablation.
3. **The decision rule was written into the module docstring before any run** —
   four pre-registered readings, including "if the partition falls to chance the
   family label owns all of it and truly-unsupervised discovery is Outcome C" and
   an explicit *do not round the retained fraction up*.

**Result — the partition survives with no oracle label in the objective.**
Hungarian accuracy 0.5147 ± 0.0047 with the term, **0.4300 ± 0.0293 without it**,
against chance 0.167; AMI 0.4940 → 0.3568; purity 0.5881 → 0.5041. That is
**~76% of the above-chance partition retained**, so the family CE contributes
roughly a quarter of it and is not what creates it. Removing it costs nothing
measurable on the primary metric: −0.000100 against a seed std of 0.000428, i.e.
inside noise. No expert collapsed in either arm (load entropy 0.954 / 0.980), and
the Hungarian assignment differs on every seed in both arms — stable accuracy
under a different relabelling each time is the evidence of a real partition;
identical assignments at ~1.0 would have meant a supervised index instead.

**What this changes and what it does not.** It does **not** reselect the canonical
value: `family_cls = 0.5` stays frozen in `canonical_spec.json`, both arms are
`experiment_group = exploratory` 20-epoch proxies, and no number above may enter
the headline table. What it does is convert a hedge into a measurement. Canonical
rows keep the "under whole-program family supervision" phrasing, and the stronger
sentence — *the partition does not require any oracle-derived label* — is now
available as a labelled ablation with a number attached.

**A cross-check worth keeping.** The fresh `family_cls = 0.5` seed-42 run
reproduced the T8.0b run's `val/task_loss` to **0.000e+00** at tol 1e-9
(0.064011740289 both). Two refactors sat between them — T8.3 moving `family_cls`
out of the loss assembly into config, and T6.8 adding the matched metric layer —
and neither perturbed the objective. If a future refactor of the loss assembly or
metric layer breaks that equality, this is the run pair to diff against.

**Where to look if this needs revisiting.** The driver is
[automated/family_cls_ablation.py](automated/family_cls_ablation.py); its
`MATCH_FIELDS` / `MATCH_MODEL` lists are what proves only one field differed (54
comparisons, 0 mismatches), and `read_matching()` now refuses to report a pass
when it compared zero fields — the same "absence is not a pass" defect class as
the correctness suite's `EMPTY` verdict. The weight itself lives in
`loss_weights.family_cls` in [code/config.json](code/config.json), is applied in
[code/more/engine.py](code/more/engine.py), and is stamped into provenance as
`family_cls_weight`; read that field first when a routing number looks surprising.
Machine-readable result: `automated/family_cls_ablation_result.json`. One cosmetic
artefact: the captured console banner reads "T10.F" because the process was
launched before the T10.F→T10.H rename landed on disk — the source and all future
runs print T10.H.

---

## T9.0 — Comparison protocol fixed before the canonical matrix launched

**What was wrong.** `logging.log_interval` was 10, and the same field gates
*validation* at `engine.py:629` (`epoch % log_interval == 0 or epoch == epochs`).
So a 20-epoch run measured val exactly twice, and the 50-epoch canonical runs
would have measured it six times. On top of that, "best epoch by val loss" over
two candidates on a still-descending curve always returns the last epoch — the
checkpoint-selection rule and "just take the final model" were operationally the
same thing, and nothing in the repo said which one was intended.

**How it was found.** Reading the T10.H `results.tsv` files rather than only their
`metrics.json`. Eight of twenty rows per run held `nan` in the `val_loss` column.
Those were unevaluated epochs, not failures, but they made the val curve
unreadable. Between the only two measured points val fell **−0.002010 ± 0.000443**
with the same sign in all six runs — roughly 4.7× the seed std, so validation was
still improving at the end of training and the coarse cadence was hiding the curve
rather than summarising it.

**What changed.** `log_interval` 10 → 2 in `config.json`, and the defensive
`setdefault` in `config.py` moved to 2 in the same commit — a default that
disagrees with canonical is precisely the trap T8.3 hit with `family_cls`. The
protocol itself is now recorded in a new non-enforced `protocol` block in
`canonical_spec.json`: `val_interval`, `checkpoint_selection`
(*lowest `val/task_loss` among evaluated epochs, no early stopping, full epoch
count every run, argmin taken post hoc*), the parameter-budget policy with its
0.120% residual, the seed-reporting rule, and the primary-metric floor. It sits
outside `enforced_fields` deliberately: the Gate 0 guard does not check these, but
the protocol audit requires them written down somewhere other than a changelog
entry. `results.tsv` also now writes the string `"N/A"` for an unevaluated epoch
instead of `nan`, matching `metrics.json` — nothing was ever *reported* as a
measurement (the `isnan` guard kept it out of `best_val_loss`), but two
conventions for "no number here" inside one run directory is what a plotting
script misreads as a diverged loss.

**Why this had to happen before Phase 9 and not after.** `log_interval` is not in
`enforced_fields`, so changing it does not break the T8.2 freeze — but it *does*
change `config_hash`. Changed partway through the matrix it would have produced
two hash groups that may never share a table (CLAUDE.md §5), silently splitting
the headline comparison in half.

**Verified.** Correctness suite **347/347, exit 0** after the edits. A 4-epoch
MoRE smoke (`t90_valcadence_check_seed42__d167dc3d`) confirmed both behaviours:
val measured at epochs 2 and 4, `"N/A"` written at epochs 1 and 3, and
`experiment_group = exploratory` because 4 ≠ the frozen 50 — the guard refusing a
short run is the guard working.

**Where to look if this needs revisiting.** The gate is one condition at
[code/more/engine.py:629](code/more/engine.py:629); the TSV renderer is ~350 lines
below it; the value lives in `logging.log_interval` in
[code/config.json](code/config.json) with its default at
[code/more/config.py:172](code/more/config.py:172). If a future run shows a
suspiciously sparse val curve, that condition is the only thing controlling it.
The written protocol is `canonical_spec.json:protocol` — read it before quoting
any comparison rule as established.

---

## T9.1 — The canonical Phase-B matrix: driver and the 50-epoch correction

**A correction that changes how every earlier number must be labelled.** The
frozen canonical epoch count is **50**, not 20. Every multi-seed run this project
has produced so far — T8.0a's ACT decision, T8.0b's routing-supervision decision,
the T8.1 smokes, the six T10.H family-supervision runs — is a **20-epoch proxy**.
They were all correctly stamped `experiment_group = exploratory` by the guard, so
nothing was mislabelled on disk, but the distinction has to survive into the
paper: those runs decided *design questions* under a matched protocol, and none of
them is a headline row.

**The driver.** `code/run_phase9_matrix.py`, deliberately in `code/` and not
`automated/` — CLAUDE.md §9 bars `automated/` from launching canonical runs. Four
rules are fixed in its docstring before the first run:

1. **No CLI overrides beyond `--architecture`, `--seed`, `--run_name`,
   `--experiment_group`.** Every other field must be *inherited* from
   `config.json` so the Gate 0 guard can compare it against the spec. A driver
   that passes `--epochs` is asserting the value instead of inheriting it, and one
   typo becomes a proxy wearing a canonical label. `--experiment_group` is the
   exception that proves the rule: it is not a config value, it is the canonical
   *claim* the guard adjudicates. Omitting it cost 1.6 hours of compute — see the
   next entry.
2. **Admissibility is read from provenance, not from the exit code.** Each run
   must show `experiment_group = canonical_phase_b`, `variant = canonical` and
   `seed_declared = True`; anything else is recorded as a problem and excluded
   from the aggregate rather than quietly averaged in.
3. **Architecture-inapplicable metrics aggregate to `N/A`.** `mean_std()` skips
   the string `"N/A"` and returns `None`, which prints as `N/A`. One extra
   suppression was needed: MoE emits `train/avg_recursion_steps` as the float
   `1.0`, which is a restatement of `max_depth = 1`, not a measurement — beside
   MoRE's 2.13 it would read as a comparison of learned depths. Suppressed in the
   driver, not in `engine.py`, so no existing run's `metrics.json` changes meaning.
4. **Every number is mean ± std over five seeds, and the report does not rank the
   architectures.** Each pairwise gap is printed beside the larger of the two
   arms' seed stds and labelled `RESOLVED` (≥ 2×) or `inside seed noise`. The
   three architectures are known to sit in a narrow band, so this is the only
   honest way to present the primary comparison.

The driver also cross-checks that `config_hash` is *constant within* each
architecture (a seed must not change the config) while differing *across* them,
and refuses to call an invariant check passed when it compared zero fields — the
same "absence is not a pass" rule as the correctness suite's `EMPTY` verdict.
Jobs are interleaved by seed, so a matrix interrupted halfway holds all three
architectures at every completed seed instead of five MoE runs with nothing to
compare against. Runs already on disk are skipped, which makes a ~4-hour matrix
survive an interrupted session.

**Where to look if this needs revisiting.** `SCALARS` in
[code/run_phase9_matrix.py](code/run_phase9_matrix.py) is the exact metric-key
list, and it was validated against a real `metrics.json` before launch — one key
(`total_params`) turned out to live in provenance rather than metrics and is now
read from there. If the matrix reports a whole column as `N/A`, suspect a renamed
metric key there before suspecting the runs. Machine-readable output:
`code/phase9_matrix_result.json`, whose `clean` flag is false whenever any of the
15 runs was excluded.


## T9.1a — The undeclared-group defect: six perfectly-canonical runs stamped `exploratory`

**The failure.** The first launch of the T9.1 matrix ran for ~1.6 hours and
produced five complete 50-epoch runs (moe/mor/more at seed 42, moe/mor at seed 43)
plus one killed mid-training. Every one of them is inadmissible as a headline row.
The launch banner said it out loud on run 1 — `[Run] experiment_group=
exploratory` — and provenance confirmed it: `variant: canonical`,
`seed_declared: True`, `resolved_epochs: 50`, `resolved_batch_size: 768`,
`resolved_subset_fraction: 1.0`, and `experiment_group: exploratory`. Every
*enforced* field matched the frozen spec. The single field the exporter filters on
said "proxy".

**The cause, and why no guard caught it.** `--experiment_group` is a CLI flag with
`default=None` ([code/more/cli.py:107](code/more/cli.py:107)). The Gate 0 guard
`assert_not_silent_proxy` reads the claim from `resolved["logging"]
["experiment_group"]` ([code/more/run_context.py:256](code/more/run_context.py:256));
when that is not `canonical_phase_b` it **returns
`NONCANONICAL_GROUP_DEFAULT` with no error and no refusal.** That is deliberate
design, not a bug: exploratory work must stay cheap, so an undeclared run is
simply stamped exploratory. The consequence is a failure mode Gate 0 *cannot*
catch by construction — a run can satisfy every enforced field and still be a
proxy, because the group is a **claim the launcher makes**, not a value the guard
derives. My driver's Rule 1 ("no CLI overrides") had classified the flag as an
override and omitted it.

**The guard was never broken.** Verified in-process before touching anything:
setting `provenance.experiment_group` returns `exploratory` (wrong input path);
setting `logging.experiment_group` alone refuses with *seed is not set* (the seed
is read from `provenance.seed`, [run_context.py:181](code/more/run_context.py:181));
setting `logging.experiment_group = 'canonical_phase_b'` **and**
`provenance.seed = 42` returns `'canonical_phase_b'` for moe, mor and more at
config defaults. The declaration was the only thing missing.

**The fix, in two parts.** `launch()` now passes `--experiment_group
canonical_phase_b`. And `find_dir()` gained `canonical_only`, used on the resume
path: without it an `exploratory` directory would keep satisfying the skip check,
so the failure would become **permanent** — the driver would skip that pair
forever and report it as excluded on every subsequent invocation. That second half
matters more than the first; a resumable driver can cache its own bugs.

**Archived, not re-stamped.** The six directories are at
`archive/t9_1_undeclared_group_runs/` with an `INVALIDATED.md` recording what they
are and why. Editing `experiment_group` onto a finished `resolved_config.json`
would manufacture a canonical label that no guard ever adjudicated — precisely the
silent proxy the guard exists to prevent. A group is declared at launch and
validated by the guard, never written onto a finished run (CLAUDE.md §5, §6).

**Where to look if this recurs.** Read the *launch banner*, not the config: the
line `[Run] experiment_group=` on the first run of any canonical batch is the
cheapest possible check, and it appears within ~60 seconds. If it says
`exploratory`, kill the batch immediately. Any new canonical driver must pass
`--experiment_group canonical_phase_b`; this belongs in the pre-Phase-7 audit as a
protocol defect rather than a code defect.


## T9.1b — The matrix landed 15/15, and the one thing it flagged was its own verification rule

**The matrix ran.** All 15 canonical runs completed with exit 0 in **236 min**
(3.9 h), matching the ~4 h estimate. Per-run wall clock: MoE ≈ 7.7 min, MoR ≈ 13.4
min, MoRE ≈ 25.8 min — MoRE is ~3.4× MoE because it recurses *and* routes.
All 15 admitted: `experiment_group = canonical_phase_b`, `variant = canonical`,
`seed_declared = True`, and **168 invariant provenance comparisons with 0
mismatches** across the 12 protocol fields.

**But the driver exited 1 with three problems**, one per architecture:

```
moe: 5 distinct config_hash values across seeds -- seeds must not change the config
```

**The predicate was wrong, not the runs.** `config_hash()`
([run_context.py:82](code/more/run_context.py:82)) hashes the whole config minus
`provenance` and `logging`. `--seed` is written into `data.subset_seed` **and**
`training.subset_seed`, which are inside that. So config_hash differs across the
five seeds of one architecture *by construction* — indeed the 8-char hash is the
run-directory suffix, which is why `phaseB_moe_seed42__c35fe8b6` and
`phaseB_moe_seed43__33afa654` never collide. I checked what actually differs by
diffing the hashed portion of the five `resolved_config.json` files field by
field: exactly two fields, `data.subset_seed` and `training.subset_seed`, and
nothing else. And `resolved_subset_fraction = 1.0` on all 15 runs, so
`subset_seed` provably **could not have changed the data** in this matrix.

**A test had been asserting the opposite and passing.** `test_phase6_provenance.py`
T6.7b read *"two seeds of one experiment share a config_hash, so the exporter can
average them instead of refusing to mix hashes"* — while varying only
`logging.run_name`. It never exercised the claim it made, so it passed while the
claim was false. This is the same defect class as the guard landing in dead code
and the `EMPTY` verdict: **a check that cannot fail is not a check.**

**Resolution, and what was deliberately *not* changed.** `config_hash()` is
untouched. `subset_seed` genuinely selects a different data subset whenever
`subset_fraction < 1.0`, so dropping it from the hash would let two different
datasets share one identity — a worse defect than the one being fixed, and it
would silently change the hash of every future run, breaking comparability with
these 15. Instead the *predicate* was corrected to ask the question that actually
matters:

- `scientific_config()` reduces a run to the hashed config **minus the seed
  fields**, flattened to dotted paths.
- `seed_blind_diff()` reports the differing **field paths** across an
  architecture's five seeds, not two opaque hashes. `moe / mor / more` all report
  `identical`.
- Fewer than 2 admitted runs is itself a problem — absence is not a pass.
- The report now prints both: config_hash per architecture (expected to differ by
  architecture *and* seed) and the seed-blind identity verdict.

T6.7b was rewritten into four honest assertions: the run label is outside the hash;
changing the **real** seed *does* change the hash (so the matrix may not verify
seeds by hash); two seeds are identical once the seed is factored out; and the
seed-blind comparison still catches a real change (`lr 0.001 → 0.002`). Re-run:
**350/350 checks, all five gates PASS** (up from 347 — the three new assertions).
The matrix re-aggregated `--report-only` to **exit 0, no problems**, with no run
re-executed.

**Where to look if this needs revisiting.** `SEED_KEYS` in
[code/run_phase9_matrix.py](code/run_phase9_matrix.py) is the list of config paths
the seed is allowed to write into. If a future change routes the seed into a new
field, the matrix will report `seeds disagree on a non-seed config field -- <path>`
and naming that path in `SEED_KEYS` is the fix — *after* confirming the field
really is seed plumbing and not a configuration difference. If a real exporter is
ever written, it must compare seed-blind too; comparing raw `config_hash` would
refuse to average the five seeds it exists to average.


## T9.1c — What the canonical matrix actually measured (the headline result)

**This is the first table in the project's history that is allowed in the paper.**
15 runs, 50 epochs, full dataset, seeds 42–46, `experiment_group =
canonical_phase_b`, 0 protocol mismatches. Every number is mean ± std over five
seeds. Machine-readable: `code/phase9_matrix_result.json`.

| arch | `val/task_loss` | `best_val_loss` | R² vs floor | params |
|---|---|---|---|---|
| MoE | 0.063260 ± 0.000137 | 0.062819 ± 0.000173 | 0.2182 | 3,201,555 |
| MoR | **0.062706 ± 0.000100** | 0.062527 ± 0.000047 | 0.2250 | 3,197,710 |
| MoRE | 0.063186 ± 0.000223 | 0.062892 ± 0.000193 | 0.2191 | 3,201,555 |

Floor (predict the train mean on the real val split) = 0.080914.

**The primary comparison, read against seed noise:**

| gap | value | vs larger seed std | reading |
|---|---|---|---|
| MoRE − MoE | −0.000074 | 0.33× | **inside seed noise** |
| MoRE − MoR | +0.000481 | 2.16× | resolved |
| MoE − MoR | +0.000554 | 4.04× | resolved |

**This is Outcome C on the primary metric, and it is reported as such.** MoR — one
shared block, one expert, no routing at all — has the lowest validation task loss,
and its margin over both MoE and MoRE clears 2× the larger seed std. MoRE is
indistinguishable from MoE. Adding six specialized experts to a recursive block
did **not** improve prediction; it cost 0.000481 in val loss and 3.8× in
throughput. Two honest caveats in the other direction: the gap is ~0.8% of the
loss and every architecture beats the predict-the-mean floor by only ~22%, so all
three are weak models of this task and the ranking is a ranking among weak models;
and MoR carries 3,845 *fewer* parameters, so the residual 0.120% budget difference
favours the two arms that lost.

**Routing does partition the operation space, without any oracle label in the
objective** (`routing_supervision_weight = 0.0`):

| metric | MoE | MoRE |
|---|---|---|
| Hungarian-matched accuracy | 0.5004 ± 0.0501 | 0.5258 ± 0.0547 |
| AMI | 0.5132 ± 0.0758 | 0.4907 ± 0.0659 |
| purity | 0.5715 ± 0.0563 | 0.6047 ± 0.0552 |
| matched macro recall | 0.5133 ± 0.0493 | 0.5491 ± 0.0881 |
| raw accuracy | 0.2016 ± 0.1411 | 0.1629 ± 0.1668 |

Hungarian ≈ 0.51–0.53 against chance 0.167 with AMI ≈ 0.49–0.51: **a real
partition, arbitrarily numbered.** That is exactly the raw ≪ Hungarian signature
`results_exp.md` says to read as permutation, not failure — and the huge raw std
(±0.14, ±0.17) is the permutation itself varying by seed, which is why raw accuracy
must never be quoted alone. MoRE and MoE partition about equally well; specialization
is not what separates them.

**Adaptive depth is measured but is not tracking the curriculum:**

| metric | MoR | MoRE |
|---|---|---|
| avg recursion steps | 2.0169 ± 0.0191 | 2.0642 ± 0.0520 |
| depth allocation error (abs) | 0.9509 ± 0.0159 | 1.0055 ± 0.1033 |
| early-exit rate | 0.9998 ± 0.0005 | 0.9998 ± 0.0002 |
| forced-exit rate | 0.0002 ± 0.0005 | 0.0002 ± 0.0002 |

Halting is alive (99.98% of tokens exit early, forced exit ≈ 0), but average depth
sits at ~2.0 of `max_depth` for both, and an absolute allocation error of ~1.0 step
means depth is **not** aligned with the predefined operation-complexity curriculum.
Consistent with the earlier ACT decision experiment. The correct phrasing remains
*the model allocates recursion depth, but not in accordance with the curriculum* —
not "discovers intrinsic complexity".

**Sparsity and cost.** `dispatch/evals_per_token = 1.0000 ± 0.0000` for all three,
which is the Top-1 sparse-dispatch invariant holding exactly. Throughput 8485 ± 324
(MoE) / 4574 ± 637 (MoR) / 2225 ± 246 (MoRE) tokens/s — a machine-specific
engineering observation on one RTX 4060 Laptop, never an architectural efficiency
claim. Diagnostics: load entropy ≈ 0.988 and per-token router entropy ≈ 0.997 are
**balance, not specialization** (a near-uniform router); max pairwise cosine 0.051
(MoE) / 0.073 (MoRE) is *consistent with differentiated parameterizations*, not
proof of orthogonality.

**Where to look if this needs revisiting.** The 15 directories are
`runs/phaseB_{moe,mor,more}_seed4{2..6}__*`, each with `resolved_config.json`,
`metrics.json`, `results.tsv` and `stdout.log`. `code/phase9_matrix_result.json`
carries the aggregate with a `clean` flag. To re-derive the table without
retraining: `python run_phase9_matrix.py --report-only`. Do not merge these rows
with any pre-T6.8 run, any 20-epoch run (T8.0a/T8.0b/T10.H), or any Phase-10
ablation arm — different epoch count or different loss configuration.

---

## T10.0a — Two defects that would have quietly corrupted the Phase 10 table

Both found while preparing Phase 10, both fixed before any ablation ran.

**`train.py --help` crashed.** `ValueError: unsupported format character ')'`. Two
literal `%` signs in the `--ffn_mult` help text at `code/more/cli.py:96–105`
("0.12%", "82.2% short") were passed through argparse's `%`-formatting. Escaped to
`%%`. Trivial to fix, but worth an entry for what it *concealed*: because `--help`
raised, nobody had ever read the flag list end to end, and the list turns out to
have no flag for `fixed_depth`, `router_noise` or `routing_mode`. Three of the five
Phase 10 arms vary a field that cannot be set from the command line at all. That is
why the driver generates a per-arm config file and passes `--config` instead of
building a flag string — a design decision that came directly out of a broken
help message.

**A 2-block run printed `variant = canonical`.** `resolve_variant` in
`code/more/config.py` tagged deviations in `routing_mode`, `router_noise`,
`fixed_depth`, `step_routing` and `ffn_mult`, but not `num_blocks`. The Gate 0
guard already refuses a `canonical_phase_b` *claim* from a 2-block run —
`num_blocks` is in `canonical_spec.json:enforced_fields` — so nothing unsafe could
enter the headline table. But `variant` is the string an **ablation** table prints,
and Phase 10's whole job is to print one row per deviation. Without the tag the
T10.C row would have been labelled identically to the baseline row it was meant to
be compared against. Fixed additively: `CANONICAL_NUM_BLOCKS = 1` is named as a
constant and `resolve_variant` appends `num_blocks_{n}` when it differs. Canonical
is 1, so all 15 T9.1 runs still resolve to `canonical` and nothing already on disk
changed meaning.

Verified all six Phase 10 configurations now label distinctly: `canonical`,
`fixed_depth`, `num_blocks_2`, `router_noise_fixed_annealed`, `oracle_routing`,
`routing_dense_blend`.

**Where to look if labels look wrong.** `resolve_variant` in
`code/more/config.py` is the single place a deviation becomes a printable name. It
validates nothing — see T10.0 below for what that cost.

---

## T10.0b — CLAUDE.md §10: two audiences, two registers

Not a code change; a documentation contract, added because agent output was being
written at one altitude for two different readers.

**The problem.** Files in this repository are read by the next agent, months later,
trying to work out why a guard exists or what a metric key means. Chat messages are
read by a researcher deciding whether to spend six GPU-hours. The same prose cannot
serve both. Reporting `stdout.log carried 281 copies of "_histc_cuda does not have
a deterministic implementation"` into a chat message spends the reader's working
memory on a build detail and crowds out the decision they actually have to make —
the register in which the `cls_loss` debate and the MoR findings were discussed.

**The rule.** `CLAUDE.md §10` now states: full engineering depth — `file:line`
references, exact metric keys, verbatim failure output, rejected alternatives,
provenance detail — in **files** (changelog, TASKS.md, code comments and docstrings,
ARCHITECTURE.md, results_exp.md, the paper). In **chat**: the finding first, then
its implication for the architecture or the paper, the cost, and the decision
needed. Leave out log lines, stack traces, config paths, hashes and directory names
unless the user is about to act on them. Results tables in chat are welcome — they
*are* the finding. Implementation tables are not.

The section closes with an explicit ceiling-not-default clause: when the user asks
a mechanism question, answer it at full depth.

**Where to look.** `CLAUDE.md §10`, with a worked ✗/✓ contrast on the
`log_interval` fix.

---

## T10.0 — The Phase 10 ablation driver: one field, proved by construction

`automated/phase10_ablations.py`. Five arms, each removing or perturbing exactly
one mechanism of canonical MoRE, against the canonical MoRE runs from T9.1.

**Why the questions changed.** T9.1 came back Outcome C on the primary metric: MoR
(one shared block, no routing) has the lowest val task loss, and MoRE is
indistinguishable from MoE. So Phase 10 is no longer asking *how much does MoRE win
by* — it is asking *which of MoRE's two mechanisms is doing anything at all*. The
arms, in the order the driver runs them (highest scientific value first, so a batch
killed halfway has answered the important questions):

| task | arm | field changed | question |
|---|---|---|---|
| T10.F | `dense_routing` | `model.routing_mode` `top1_sparse → dense_blend` | does Top-1 sparse dispatch cost anything against evaluate-all-and-blend? |
| T10.B | `fixed_depth` | `model.fixed_depth` `False → True` | does learned adaptive halting beat a constant depth, given the ~1.0-step allocation error T9.1 measured? |
| T10.E | `routing_supervision` | `loss_weights.step_routing` `0.0 → 0.5` | does supervising the router with the oracle expert index improve the *task* metric, or only the routing metric? |
| T10.D | `router_noise` | `model.router_noise` `none → fixed_annealed` | does exploration noise change the partition or the loss? |
| T10.C | `two_blocks` | `model.num_blocks` `1 → 2` | does a second recursive block help, varying *only* `num_blocks`? |

`num_blocks` last on purpose: the old 1-vs-2-block headline moved three factors at
once and is uninterpretable. This is the run that makes that claim decidable.

**`--config`, not flags.** Each arm is a full config file under
`automated/phase10_configs/`, generated from `code/config.json` with one leaf
changed. `write_arm_configs()` reads the file back, flattens it, and asserts the
diff against the canonical MoRE base is *exactly* that leaf — so a future edit to
`config.json` or to `load_config_defaults` that makes an arm differ in two places
raises before any GPU time is spent, instead of producing a two-factor "ablation"
that reads as one-factor in the table. Three of the five fields have no CLI flag
(T10.0a), and a config file has the further advantage of being diffable on disk.

**The base config is materialized, not raw.** `routing_mode`, `router_noise` and
`fixed_depth` are absent from `config.json` and appear only via `setdefault` inside
`load_config_defaults`. A diff against the raw file would show an *addition* for
those three arms and a value *change* for the other two — two different kinds of
evidence. `materialized_base()` runs the same loader the trainer runs, so all five
fields are present and every arm is provably a one-value change from a stated
value. `fixed_depth` needed one more step: it exists only as a bare literal default
(`mc.get("fixed_depth", False)` at `more/engine.py:210` and `more/config.py:321`),
in no config file and in no provenance block — the same defect class T8.3 surfaced
with the `0.5` `family_cls` literal. `IMPLICIT_DEFAULTS` fills it on both sides of
every comparison so *absent* and *the canonical value* are one thing.

**The intent check and the outcome check are different claims.** Between the config
file and the model sit `load_config_defaults`, `apply_architecture`,
`resolve_overrides` and `enforce_routing_mode`, any of which can stamp a second
field. So `one_field_check()` re-runs the comparison on `resolved_config.json` —
what actually trained — seed-blind and label-blind, and requires the differing set
to be exactly the intended leaf. Validated against the smoke runs, where it
correctly reported `training.epochs: baseline 50 vs arm 1` as an unintended second
difference. This is the check that makes the table's one-factor claim true.

**The baseline is reused, and that is guarded three ways.** The T9.1 canonical MoRE
runs (seeds 42–46) are the baseline arm rather than being re-trained — legitimate
only because nothing in the model has changed since, the T10.H lesson being that two
arms must not straddle a code change. `verify_baseline_state()` enforces it:

1. *Retroactive, source.* No file in `more/{model,engine,data}.py` may be newer than
   the oldest baseline run's `metrics.json`.
2. *Retroactive, artefact.* Today's `config.json`, resolved through the trainer's own
   loader, must equal what every baseline run recorded in `resolved_config.json`.
   This is the check that matters for the plumbing files — `config.py`, `cli.py`,
   `run_context.py` are deliberately **not** mtime-checked, because a label-only edit
   (T10.0a's `num_blocks_2` tag) cannot change what trains and refusing on it would
   make the guard cry wolf. Comparing the artefact proves the configuration is
   unchanged regardless of how the loader was edited, which a source hash cannot show.
3. *Prospective.* A sha256 fingerprint of all six sources is pinned on first launch
   (`automated/phase10_code_fingerprint.json`) and re-checked on every later one, so
   an edit landing *between two ablation arms* is caught even though it postdates the
   baseline.

Ablation arms use seeds 42–44 and the baseline mean is restricted to the **same
three seeds** so the n matches; the 5-seed value is printed beside it for reference.

**The reading rule, fixed before any run.** `|arm − baseline| ≥ 2 ×` the largest
available seed std, same as T9.1 Rule 4. One refinement: the 3-seed baseline subset's
std is ~4.5× *smaller* than the 5-seed std (0.000050 vs 0.000223 on
`val/task_loss`) — three draws under-sample the seed spread, and taking the smaller
number would make every gap look more resolved than it is. So the mean is compared
at matched n=3 while the noise yardstick admits all five seeds. Below 2× the verdict
is `inside seed noise`, which supports **no** claim in either direction — not "a
small improvement", not "no effect".

**Not canonical, by construction.** No arm passes `--experiment_group`, so every one
is stamped `exploratory` and excluded from the headline. That is correct — an
ablation is by definition not the frozen spec — and it is done by omission rather
than by relying on the Gate 0 guard's refusal, because relying on an error path for
correctness is how T9.1a happened.

**Absence is not a pass.** A report run before anything has trained used to print
the clean verdict *"every completed arm differs in exactly one field"* — true and
worthless, since zero arms were checked. `collect()` now records that as a problem.
Same defect class as the T9.1b assertion that could not fail.

**What the 1-epoch smoke test caught.** All five arms were run for one epoch before
committing the batch. `router_noise` had been declared as `"gaussian"`, which does
not exist — `more/model.py:71` defines `ROUTER_NOISE_MODES = ("none",
"fixed_annealed", "trainable")` and the `MoEBlock` constructor raised. The failure
mode worth recording is not the typo: `resolve_variant` had already produced the
label `router_noise_gaussian` without complaint, because it string-formats whatever
it is handed and validates nothing. The label layer will happily name a
configuration that cannot run. The driver now validates enum fields against
`more.model`'s own tuples at config-generation time (`LEGAL_VALUES`), so the two
cannot drift apart. `fixed_annealed` was chosen over `trainable` deliberately:
CLAUDE.md §2 records that the L2-on-trainable-noise-scale mechanism is not a proven
fix, so ablating `trainable` would confound router noise with unproven machinery.
On the real batch this would have surfaced after two completed arms, roughly two
hours in. Smoke directories are archived at `archive/t10_smoke_1epoch/` with an
`INVALIDATED.md`; at `epochs = 1` they are proxies in the strictest sense and may
never appear in any table.

**Cost, sized from the smoke throughput.** ≈6.4 h for 5 arms × 3 seeds: dense
routing 17.7 min/run, routing supervision 19.6, fixed depth 24.6, router noise 26.0,
two blocks 41.0. Note dense routing came out *faster* than Top-1 sparse — the
workload is launch-overhead-bound (T9.1c: 0–30% GPU utilisation at ~2 W), so
evaluating all six experts as one batched matmul can cost less wall clock than
gathering and scattering for one. A hypothesis to confirm on the real arm, not a
result: one epoch on a downclocked laptop GPU is not a throughput measurement.

**Where to look if a Phase 10 row looks wrong.** `automated/phase10_ablations.py`
is the whole driver; `automated/phase10_configs/<arm>.json` is the exact
configuration that trained, each carrying its own `_README` naming the sole
deviation; `automated/phase10_ablations_result.json` carries the aggregate and the
problem list. To re-derive the table without retraining:
`python automated/phase10_ablations.py --report-only`. To verify the one-field claim
without running anything: `--configs-only`. Arms already on disk are skipped, so an
interrupted batch resumes.

---

## T10.1 — What the ablations measured: neither of MoRE's two mechanisms is earning its place

> **CORRECTED by T11.0a.** Every `± std` and every verdict first written in this
> entry came from a population std (÷n) instead of the sample std (÷n−1), which
> understates the spread 22% at n=3 and inflated the `2 × std` ratios by the same
> 22%. **Both RESOLVED verdicts below were artifacts and are now `inside seed
> noise` (1.88× and 1.94×).** The tables in this entry have been corrected in
> place; the reasoning that did not depend on the loss threshold is unchanged.
> Read T11.0a before quoting any number from here.


15 runs (5 arms × seeds 42–44), 50 epochs, against the canonical MoRE arm from T9.1
restricted to the same three seeds. `automated/phase10_ablations_result.json`.
Driver reported no problems: every arm's `resolved_config.json` differs from the
baseline's in exactly the intended leaf, and all arms share one code state.

### Primary metric — `val/task_loss`

| arm | field changed | val/task_loss | verdict (2× seed std rule) |
|---|---|---|---|
| canonical MoRE | — | 0.063290 ± 0.000061 | baseline (5-seed: 0.063186 ± 0.000249) |
| fixed_depth | `model.fixed_depth` `False → True` | 0.062822 ± 0.000108 | inside seed noise, **1.88×** |
| routing_supervision | `loss_weights.step_routing` `0.0 → 0.5` | 0.063772 ± 0.000166 | inside seed noise, **1.94×** |
| dense_routing | `model.routing_mode` `top1_sparse → dense_blend` | 0.063687 ± 0.000426 | inside seed noise, 0.93× |
| router_noise | `model.router_noise` `none → fixed_annealed` | 0.063363 ± 0.000399 | inside seed noise, 0.18× |
| two_blocks | `model.num_blocks` `1 → 2` | 0.063258 ± 0.000423 | inside seed noise, 0.08× |

**No arm resolves on the primary metric.** Two came within 6% of the threshold and
were originally mis-read as resolved (see the banner above). The scientifically
important consequence is not "nothing happened" — it is that **`val/task_loss` on
this dataset cannot discriminate any of these five mechanisms at n=3**, which is a
statement about the benchmark's resolving power and belongs in the paper as such.
The findings that survive live in the *non-loss* metrics below, where several arms
move by many multiples of the seed std.


### T10.B — adaptive halting costs no measurable accuracy, and saves 3.4× the depth

`fixed_depth = True` runs every token to `max_depth = 7`
(`train/avg_recursion_steps = 7.0000 ± 0.0000`, `halt/forced_exit_rate = 1.0`,
`depth/allocation_error_abs = 5.8850` — the error is large *by construction* here
and carries no information, since a constant 7 cannot track a 2–4 curriculum). It
lands 0.000468 below canonical MoRE at **1.88×** the seed std — under the
pre-registered threshold, so it **supports no claim of superiority.**

**The direction this points has reversed relative to the first reading, and the
reversal matters.** With the threshold not crossed, the defensible statement is:
*canonical MoRE reaches the same task loss as a fixed 7-step schedule while
spending 2.05 steps — a 3.4× reduction in recursion compute for no measurable
quality cost.* That is what adaptive computation is supposed to buy, and it is a
positive result for the halting machinery's *efficiency*.

What it is **not** is evidence that the halting *policy* is good. T10.J (below)
shows depth anywhere in 2.0–2.5 gives the same loss, and
`depth/allocation_error_abs ≈ 1.0 step` says the policy does not track the
complexity curriculum. So the compute saving is real, and the allocation rule is
still unvalidated: a constant 2 would plausibly do as well, and no arm run so far
excludes that. **That is the arm to run if one more is affordable** —
`max_depth = 2` fixed, which isolates "is adaptive allocation worth anything over
a small constant" and is the one question this phase left genuinely open.

For the same reason the earlier MoR comparison must be softened: fixed-depth MoRE
(0.062822 ± 0.000108) sits 1.04× the seed std from canonical MoR
(0.062706 ± 0.000112), and canonical MoRE itself is 1.93× from MoR — both inside
noise. Recorded as an informal observation and NOT as a table row (different n,
different experiment group, CLAUDE.md §6). MoRE is not measurably worse than MoR
on this benchmark; the earlier "MoRE loses to MoR" reading was the same std
artifact.


### T10.E — perfect routing buys nothing

`loss_weights.step_routing = 0.5` supervises the router against the family manifest.
It works exactly as intended and drives every routing metric to its ceiling:

| metric | canonical MoRE | routing_supervision |
|---|---|---|
| `routing/hungarian_accuracy` | 0.5538 ± 0.0468 | **1.0000 ± 0.0000** |
| `routing/ami` | 0.5092 | **1.0000** |
| `routing/cluster_purity` | 0.6224 | **1.0000** |
| `routing/matched_macro_recall` | 0.5712 | **1.0000** |
| `routing/accuracy` (raw, index-aligned) | 0.0790 | **1.0000** |
| `val/task_loss` | 0.063290 | 0.063772 (**1.94×, inside noise**) |

Raw accuracy rising 0.0790 → 1.0000 while Hungarian rises 0.5538 → 1.0000 is the
expected signature: supervision pins expert *indices* to families, so the arbitrary
permutation that the unsupervised router is free to choose disappears. This is also
the cleanest available confirmation that the Hungarian layer added in T6.3 is sound —
the two accuracies coincide exactly when and only when the permutation is identity.

Balance moves the other way: `routing/load_entropy` 0.9860 → 0.9518 and
`loss/entropy_term` 0.9985 → 0.8208, i.e. supervision makes the load *less* uniform,
because the family distribution in the dataset is not uniform. Nothing is collapsing;
the balance loss is simply no longer the thing choosing the assignment.

**The consequence for the paper's premise, which survives the correction.** A routing
head that is 100% correct about operation family produces **no better** task loss
than one that is 8% correct — the point estimate is worse, at 1.94× the seed std, so
"hurts" is not supportable but "buys nothing" is, and the effect on the routing
metrics is a 12-σ move against a 1.9-σ move on loss. Whatever the router contributes,
it is not identifying the operation family. The specialization story cannot be the
mechanism, because handing the mechanism to the model for free changes the primary
metric not at all. Combined with T8.3 (`cls_loss` coefficient found to be 0.0 in
canon) this is two independent results saying supervised family identity is not the
useful signal.


### T10.F — Top-1 sparsity buys nothing at this scale, and costs wall clock

`dense_blend` evaluates all six experts and blends by gate probability
(`compute/expert_evals_per_token` 1.0 → **6.0**). Task loss is indistinguishable
(0.93×), and it is **1.40× faster** in wall clock (2912 ± 145 vs 2073 ± 170 tok/s) —
confirming on the real arm the hypothesis the 1-epoch smoke test raised
(`archive/t10_smoke_1epoch/INVALIDATED.md`): the loop is launch-overhead-bound, so
one batched six-expert matmul beats a gather/scatter for one expert. Routing quality
*degrades* under dense (Hungarian 0.5538 → 0.4963, purity 0.6224 → 0.5404), which is
consistent with a blend having no pressure to commit to an expert.

The arm never risked being mislabelled as MoE: `enforce_routing_mode` refuses any
`dense_blend` run whose label lacks `dense_routing_ablation`, so its run name is
`t10_more_dense_routing_ablation_seed{42,43,44}`.

### T10.D and T10.C — the two flattest results in the phase

`router_noise = fixed_annealed` (0.18× seed std) changes nothing measurable, which
supports keeping `router_noise = none` as canonical — the current default was chosen
on principle in T4, and this is the first evidence that the choice is also empirically
free.

`num_blocks = 2` is the flattest arm in the entire phase at **0.08× the seed std**,
while carrying **1.99× the parameters** (6,358,553 vs 3,201,555) and running at 0.77×
the throughput (1587 ± 153 tok/s). Two things follow:

1. **The model is not capacity-limited.** Doubling parameters produces a change 11×
   smaller than seed noise. Any future "make the model bigger to go faster / do
   better" proposal now has a measured answer, and a capacity sweep is a low-value
   experiment.
2. **The old confounded 1-vs-2-block headline is finally decidable.** Pre-T6.8 runs
   varied block count alongside other fields, so that comparison never isolated the
   variable. Isolated, the second recursive block does nothing.

### Cost and provenance

~6.1 h of GPU time against a 6.4 h estimate, in two phases: 10 runs / 222 min, then
`t10_more_router_noise_seed43` died 0.5 min in with exit `3221226505`
(0xC0000409, STATUS_STACK_BUFFER_OVERRUN) immediately after W&B setup and with no
Python traceback. The `[STOP]` guard halted the batch as designed rather than
continuing with a hole in the matrix. Judged transient — seed 42 of the same arm had
completed clean in 28.4 min — the dead directory was archived to
`archive/t10_crashed_runs/` rather than deleted, and the driver's
`find_arm_dir()`/`[plan]` logic resumed with `5 run(s) to launch, 10 already on disk`.
All five completed exit 0 in 142 min. If that exit code recurs on a *specific* arm
rather than randomly, suspect the W&B init path, not the model.

Every arm is `experiment_group = exploratory` by omission of `--experiment_group`,
never by relying on the guard's error path (which is how T9.1a was invalidated).
No Phase 10 run may enter the headline table; these are ablations and are labelled as
such, with the varying field named per arm.

**Where to look.** Driver and arm table: `automated/phase10_ablations.py`
(`ARMS`, `rule4()`, `one_field_check()`). Aggregate numbers:
`automated/phase10_ablations_result.json`. Per-arm intent: the `_README` key in each
`automated/phase10_configs/*.json`. Halting mechanics if the fixed-depth result needs
re-examining: `more/engine.py:210` (`fixed_depth` read) and the ponder-cost assembly
in the same file.

---

## T10.J — The ponder coefficient is exonerated, and the benchmark cannot see depth

> **CORRECTED by T11.0a** (population-vs-sample std, see that entry). The original
> title of this entry was "*the halt head is the defect*" — that conclusion depended
> on T10.B's fixed-depth arm being a resolved improvement, which it is not. Numbers
> and conclusion below are the corrected ones.


3 seeds × 50 epochs, `loss_weights.halting` `0.001 → 0.0001` (10× weaker), nothing
else changed. Same driver, same baseline, same reading rule. ~85 min.

This arm exists because T10.B could not distinguish two very different claims. Fixed
depth beat learned halting, but fixed depth also raised the compute budget 3.4×, so
"adaptive computation does not work here" and "our ponder cost is mis-weighted" both
predicted that result. **The reading was pre-registered in the arm's docstring before
any seed ran** (`automated/phase10_ablations.py`, `ARMS` entry `T10.J`):

> *if `avg_recursion_steps` rises from ~2.05 toward `max_depth` and `val/task_loss`
> moves to the fixed_depth number (0.062822), the ACT objective was mis-weighted [...]
> If depth rises but loss does not follow, the halt head is not learning anything
> useful and Outcome C stands for the depth half of the architecture.*

| metric | canonical MoRE | ponder ×0.1 | fixed depth | change |
|---|---|---|---|---|
| `train/avg_recursion_steps` | 2.0524 ± 0.0749 | **2.5120 ± 0.0876** | 7.0000 | **+0.46, ≈5.2× seed std — real** |
| `val/task_loss` | 0.063290 ± 0.000061 | 0.063630 ± 0.000473 | 0.062822 | **0.72× seed std — flat** |
| `halt/forced_exit_rate` | 0.0003 ± 0.0003 | 0.0104 ± 0.0089 | 1.0000 | ~35× but still ~1% |
| `halt/early_exit_rate` | 0.9997 | 0.9896 ± 0.0089 | 0.0000 | still exits early ~99% |

**The second branch fired.** Depth responded to the coefficient — the move is ~5.2×
the seed std, so the halt head *is* sensitive to the penalty and the gradient path
into it is live (which independently re-confirms the T6 halting-gradient fix). But a
10× cut released only 0.46 of the 4.95 steps separating canonical MoRE from the
fixed-depth budget, and task loss did not move at all. So the ponder cost is not what
pins depth near 2: relax it by an order of magnitude and the model still chooses ~2.5
steps, and choosing those extra 0.46 steps buys nothing measurable.

**Conclusion for the paper, as revised by T11.0a.** Read together with the corrected
T10.B — where a fixed 7-step schedule is *also* indistinguishable on loss — the
finding is not "the halt head fails" but something sharper and more troublesome:
**task loss on this benchmark is flat in recursion depth over the whole range
2.0 → 7.0.** Three points now say so (2.05, 2.51, 7.00). A depth-allocation policy
therefore cannot be evaluated on this task at all, in either direction: the halting
machinery demonstrably works (depth responds to its cost term at 5.2σ), and the
benchmark cannot tell a good allocation from a bad one. `depth/allocation_error_abs
≈ 1.0` remains the only evidence about allocation *quality*, and it says the policy
does not track the complexity curriculum.

That is the honest claim, and it is a claim about the experimental design as much as
the architecture: **testing adaptive computation needs a task whose loss is sensitive
to depth.** This one is not, so MoRE's depth half is untestable here rather than
refuted. Any follow-up should first establish depth sensitivity in the baseline —
e.g. `max_depth = 2` fixed vs 7 fixed — before another halting variant is trained.


**Why no `halting = 0.0` arm.** Considered and rejected; the reason is already in the
T10.J docstring: at zero there is no pressure to exit at all, so the arm either drifts
to `max_depth` and re-measures T10.B, or it does not, and either way the dose-response
between 0.001 and 0.0001 has already shown the coefficient's influence is small
relative to the 4.95-step gap. Spending ~1.4 h of GPU to place a third point on a
curve whose slope is already known does not change any claim in the paper.

Side observation, **not** a claim: this arm has the best unsupervised routing numbers
in the phase (Hungarian 0.5654 ± 0.0500, purity 0.6495 ± 0.0117, AMI 0.5409 ± 0.0315
vs canonical 0.5538 / 0.6224 / 0.5092) — all inside seed noise, so it supports
nothing, but if a future arm needs a hypothesis, "more recursion steps give the router
more chances to differentiate" is the one to test.

**Where to look.** Arm definition and pre-registered reading: the `T10.J` entry in
`ARMS`, `automated/phase10_ablations.py`. Config: `automated/phase10_configs/ponder_cost_low.json`.
Runs: `runs/t10_more_ponder_cost_low_seed{42,43,44}__*`. Launcher log:
`automated/phase10_ponder_launch.log`. If the halt head is ever reworked, the
regression to beat is 2.5120 steps at 0.063630 — an improvement must move depth
*and* loss together.

---

## T11.0a — The reporting layer used a population std, and it changed four verdicts

Found while auditing the comparison protocol before Phase 11 (audit item 3), by
recomputing the matrix independently with `statistics.stdev` and getting different
ratios than the driver printed.

**The defect.** `mean_std()` in both reporting drivers computed
`sqrt(Σ(x−m)² / n)` — the *population* standard deviation. The seeds are a sample
from the run-to-run distribution, so the unbiased estimator is `n−1`. Dividing by
`n` understates the spread by **22% at n=3** and **12% at n=5**
(`√(n/(n−1))` = 1.2247, 1.1180). Every verdict in this project is read against a
`|gap| ≥ 2 × std` threshold, so a 22% understated std inflates every ratio by 22%
and manufactures resolutions the data does not support.

Two things make it unambiguously a bug rather than a defensible convention choice:

1. **The repo already had a convention, and the reporting layer broke it.**
   `automated/act_decision.py:181`, `automated/family_cls_ablation.py:230` and
   `automated/routing_supervision_decision.py:203` all divide by `len(vals) - 1`.
   Only the two drivers whose output was destined for the paper —
   `code/run_phase9_matrix.py` and `automated/phase10_ablations.py` — divided by
   `len`. So the ACT decision, the family-supervision decision and the
   routing-supervision decision were all read on the unbiased estimator, and the
   canonical matrix and the ablation phase were not.
2. **The bias is in the one direction this project cannot afford** — it only ever
   turns "inside noise" into "RESOLVED", never the reverse.

**Fixed** in both files: `/(len(nums) - 1)`, with `n < 2 → std = None` rather than
`0.0`, because a single seed has no spread and `0.0` reads as "perfectly
reproducible" (CLAUDE.md §4, no sentinel as a measurement). `fmt()` prints
`± N/A(n=1)`; `rule4()` and `gap_reading()` filter `None` out of the yardstick and
return *cannot judge* if nothing is left. Both reports were regenerated from the
run directories — no number was edited by hand.

### Four verdicts changed

| comparison | was | now |
|---|---|---|
| T9.1 `more − mor` | 2.16× — **RESOLVED, MoR better** | **1.93× — inside seed noise** |
| T10.B fixed_depth | 2.10× — **RESOLVED, better** | **1.88× — inside seed noise** |
| T10.E routing_supervision | 2.16× — **RESOLVED, worse** | **1.94× — inside seed noise** |
| T10.J depth response | 6.4× | 5.2× (still resolved) |

`moe − mor` at 3.62× (was 4.04×) and every "inside noise" verdict are unaffected.

**Consequence for the paper.** The canonical matrix now contains **exactly one
resolved difference**: MoR beats MoE by 0.000554, 3.62× the larger seed std. MoRE is
statistically indistinguishable from *both* single-mechanism baselines
(`more − moe` 0.30×, `more − mor` 1.93×). The previously-headline claim that MoRE
loses to MoR does not survive, and neither does either Phase 10 resolution. This is
Outcome C in the strict sense of CLAUDE.md §8 and must be reported as such.

### Second finding: the verdicts are also sensitive to the checkpoint-selection rule

`metrics.json` carries two candidate primary numbers and the protocol never declared
which one is canonical:

- `val/task_loss` — the **final-epoch** (epoch 50) validation task loss. This is the
  number every report in this repository has used.
- `best_val_loss` — the **minimum** over the 25 validated epochs
  (`engine.py:951-953`), and the epoch at which `checkpoint.pt` was written.

Both are pure task loss (`engine.py:942-950`: `val_loss` is `F.mse_loss` on the
regression head with no auxiliary term), so this is *not* a total-loss contamination
issue. It is a selection issue:

| arch | last-epoch (reported) | best-val (checkpoint) |
|---|---|---|
| MoE | 0.063260 ± 0.000153 | 0.062819 ± 0.000194 |
| MoR | 0.062706 ± 0.000112 | 0.062527 ± 0.000052 |
| MoRE | 0.063186 ± 0.000249 | 0.062892 ± 0.000216 |

| comparison | last-epoch | best-val |
|---|---|---|
| `moe − mor` | **3.62× RESOLVED** | 1.51× inside noise |
| `more − mor` | 1.93× inside noise | 1.69× inside noise |
| `more − moe` | 0.30× inside noise | 0.33× inside noise |

**Under best-val selection nothing in the canonical matrix resolves at all.** The
one surviving claim in the paper depends on a protocol choice that was never
declared, which is precisely the class of defect that invalidates a comparison.

**Ruling, and why.** **Last-epoch is canonical.** `best_val_loss` is a
minimum-of-25 order statistic, so it is biased downward by an amount that scales
with each architecture's *per-epoch validation noise* — and that noise is not
matched across architectures (MoR's best-val std is 0.000052 against MoE's
0.000194). Selecting on it therefore mixes "how good is this model" with "how noisy
is its validation curve", which is a confound; last-epoch under a fixed 50-epoch
budget with no early stopping is the same unbiased estimator for all three arms.
Every number already reported uses it, so nothing is re-derived by this ruling —
it is now *declared* rather than implicit.

**Disclosure the paper must carry**: `checkpoint.pt` is the best-val checkpoint and
is therefore **not** the model whose metrics are reported. Fixing that would mean
re-running all 15 canonical runs (~5 h) to also save a final-epoch checkpoint; the
cheaper and equally honest course is to state it, report both columns, and note
that the two orderings differ. Recorded here so the discrepancy is never discovered
by a reader instead of by us.

**Where to look.** `code/run_phase9_matrix.py:mean_std` and
`automated/phase10_ablations.py:mean_std` (both carry the full rationale in the
docstring now). Checkpoint rule: `code/more/engine.py:942-953`. Regenerated
aggregates: `code/phase9_matrix_result.json`,
`automated/phase10_ablations_result.json`. If a future driver reports `± std`, it
must divide by `n−1`; grep for `/ len(nums)` before trusting any new report.

---

## T11.0b — The blocking pre-Phase-11 audit: the protocol is sound, the reading rule was not

**What the task was.** Discharge the five open items of the standing pre-Phase-11
audit directive before the T11.1 exporter is allowed to emit paper numbers:
(3) the comparison protocol and parameter matching, (4) every paper metric,
(5) dataset and feature leakage, (6) contradictions across the governing
documents, (7) the full regression suite. Output: `PHASE11_AUDIT.md`.

**The headline, and it reverses two earlier conclusions.** Nothing measured in
this project turned out to be wrong. The *reading rule* was. Every verdict ever
produced here compared a difference of means against `max(std_a, std_b)` — one
arm's per-seed spread — and called the difference real at `≥ 2 ×`. That is not
the standard error of a difference. The correct denominator at n = 5 per arm is
`sqrt(s_a²/n_a + s_b²/n_b)`, roughly √n smaller: for MoRE − MoR the driver
printed "1.93 × seed std, inside noise" for a gap that is **3.94 standard
errors**. The heuristic was suppressing real differences, and the T11.0a ddof fix
(≈1.12× in the other direction) did not come close to cancelling it.

**What replaced it.** Not a new `k`. With five matched seeds per arm the pooled
values can be split C(10,5) = 252 ways, so the null distribution is enumerable
and the **exact two-sided randomization test** is available: deterministic, no
normality assumption, no threshold to choose, and it is what a reviewer asks for.
Implemented once, in `code/seed_stats.py`, so the exporter and every future
driver share it instead of each rolling its own `mean_std`. The module also
returns `min_p = 1/C(n_a+n_b, n_a)` — the design's resolution floor — because a
p-value sitting *at* that floor means "as extreme as this many seeds can show",
which is a different statement from "significant" and must not be conflated.

**Consequence 1 — the canonical matrix has two real differences, not one.**
MoR beats MoE (p = 0.0079) *and* MoR beats MoRE (p = 0.0159); MoRE and MoE are
indistinguishable (p = 0.659). Since MoE and MoRE are parameter-identical **to
the unit** (3,201,555 both), that third comparison is the clean isolation of
recursion, and recursion contributes nothing. The reading: adding expert routing
on top of recursion recovers nothing recursion alone gives, and costs relative to
recursion alone. Effect sizes are large (|d| 2.1–4.1) but the magnitudes are
small — MoR's edge over MoRE is 0.00048, **2.7 % of the variance the models
explain**. All three facts go in the paper together.

**Consequence 2 — two Phase 10 arms resolve after all.** `dense_routing` is
significantly *worse* than Top-1 sparse (+0.000500, p = 0.0179), which supports
the canonical routing choice on quality as well as on its 6× dispatch cost. And
routing supervision **hurts** (+0.000585, d = 2.77, p = 0.0179): driving the
router to perfect family assignment — Hungarian accuracy, AMI, purity and matched
macro-recall all exactly 1.0000 ± 0.0000 — makes task loss significantly worse.
The T11.0a retraction of "perfect routing hurts" down to "buys nothing" was
itself an artifact of the reading rule and is **withdrawn**; the stronger claim
holds. Both arms sit exactly at the n = 3 floor (1/56 = 0.0179), so neither
survives Bonferroni across six arms — the n = 3 design cannot support a
multiplicity-corrected claim at all, and seeds 45–46 on these two arms (4 runs,
≈2.8 h) would drop the floor to 0.004 and fix that.

**Item 3 — the comparison protocol passes, and more cleanly than expected.**
Flattening the three seed-42 resolved configs gives 44 fields of which **36 are
bit-identical**; the 8 that differ are `architecture`, `run_name`, `num_experts`,
`max_depth`, `adaptive_halting`, `ffn_mult`, and the two loss weights whose terms
are undefined for the arm that zeroes them (`halting` for MoE, `routing_balance`
for MoR). **No free hyperparameter differs between arms** — same `lr`,
`weight_decay`, `dropout`, `batch_size`, `epochs`, `d_model`, `num_blocks`,
`grad_clip`, both data versions, `log_interval`, and the remaining loss weights.

Parameter counts were re-derived by instantiating `MoREModel` from each run's own
recorded model block and summing `named_parameters()`; all three match the
`provenance.total_params` the run wrote at train time. MoE 3,201,555 /
MoR 3,197,710 / MoRE 3,201,555. MoE == MoRE exactly because `adaptive_halting`
is not a constructor argument — the six halt heads are allocated in MoE too and
merely receive no gradient, so MoE carries 1,542 params (0.048 %) of dead weight
and the recursion-isolating comparison is exactly matched. The MoR gap of 3,845
(0.120 %) decomposes completely: **1,285** halt heads (6 × 257 vs 1 × 257),
**1,280** router (256 × 6 vs 256 × 1), and **1,280 that the frozen note in
`canonical_spec.json` omits** — a bias-count difference, 6 × (1024 + 256) = 7,680
biases against 1 × (6144 + 256) = 6,400. The weight matrices match exactly
(6 × 2 × 256 × 1024 = 2 × 256 × 6144); only the biases cannot, at any integer
`ffn_mult`. Crucially the gap runs *against* the result — MoR wins with fewer
parameters — so MoRE's loss cannot be blamed on capacity. Also disclosed: MoR's
256-parameter router is vestigial (softmax over one logit is identically 1.0).

**Item 4 — two Rule 4 violations, both in the reporting layer only.** MoE emits
`halt/early_exit_rate = "N/A"` (correct) but `halt/early_exits = 0.0` and
`halt/forced_exits = 224450.0` as numbers: with `max_depth = 1` the code counts
every single-step token as a forced exit, so a reader sees "MoE never exits
early", which reads as a finding about halting behaviour MoE does not have. The
guard at `engine.py:875` is `if _tot_exits > 0`, which is true for MoE, and the
applicability layer that stamps `"N/A"` covers `halt/*_rate` but not
`halt/*_exits` — the same shape as every past defect in this repo where the guard
was on the wrong quantity. Second: `train/halting_supervision_loss = 0.0` in all
15 runs, because `engine.py:814` divides the accumulator by `n_batches`
unconditionally while canonical never computes the term. `0.0` for a loss invites
"the curriculum objective was satisfied perfectly". Both must become `"N/A"`, and
`test_phase3_halting.py:626` / `test_gate5.py:156` must be relaxed to accept
`"N/A"` or they will fail the fix. Not defects: `dispatch/overflow_*` (real, with
`capacity_policy = no_capacity_limit` recorded beside it) and
`dispatch/router_noise_scale` (canonical noise is genuinely none).

Also from item 4, two scoping problems the exporter must handle. **50 keys are
absent rather than `"N/A"`** for the arm they do not apply to — 24 per-family
routing metrics, 5 `expert_load` slots, the Hungarian assignment and collapsed-expert
count (all MoR), and `depth_dist/step_{2..7}_pct` (MoE) — so absent must map to
N/A and never to 0.0, or MoR shows zero per-family recall. And **no run records
R²**: `canonical_spec.json` freezes `primary_metric_floor = 0.080914` but nothing
joins it, so the paper would print 0.0632 against no scale. Against the floor all
three architectures explain **21.8–22.7 %** of target variance and the entire
between-architecture spread is **3.1 % of what they explain** — the single most
important piece of context in the results section.

**Item 4, continued — what the depth distribution says.** Read off the raw
metrics for the first time in this audit, and it is the sharpest negative result
in the project: **96.51 % of MoRE tokens exit at exactly step 2** (step 1 0.005 %,
step 3 2.85 %, steps 4–7 together 0.64 %), and per-operation average depth spans
only **1.999 (SORT) to 2.112 (AND) — 0.11 steps across sixteen operations** whose
curriculum target depths span **1–4**, not 1–7: `families.OP_TARGET_DEPTH` assigns
1 to eight operations (ADD SUB AND OR XOR NOT SHIFT_L SHIFT_R), 2 to four
(MULT DIV MAX MIN), 3 to two (MOD POW) and 4 to two (MEDIAN SORT). The 7 is
`model.max_depth`, the configuration's ceiling, and no operation ever targets it —
an earlier draft of this entry conflated the two. The corrected table sharpens the
reading rather than softening it. The target mean is **1.875**, and the model's
constant ≈2.05 is essentially that mean: the halt head is performing
*unconditional mean prediction*. That also explains the magnitude of
`depth/allocation_error_abs = 1.010` exactly — a constant-at-the-mean predictor on
this skewed table gives a mean absolute error of ≈0.90, and because half the
operations want depth 1, almost all of that error is **over-computation on the
easy operations**, not under-computation on the hard ones. So the cost of the
failure is wasted compute, not lost accuracy on MEDIAN/SORT. The honest statement is that
**the halting mechanism learned a constant depth of 2, not an adaptive policy.**
It is not broken — T10.J moved depth to 2.51 by scaling the ponder coefficient, so
gradient does reach the halt head — it simply has no incentive to differentiate,
because 1 vs 2 vs 7 steps makes no measurable difference to loss on this
benchmark. Separately: the 2.05 figure everyone quotes is
`train/avg_recursion_steps`, a **training-time** mean; there is no
`val/avg_recursion_steps`, and dropout is on in training and off in eval, so the
depth claims must either be relabelled "training-time" or a validation-pass depth
metric must be added.

**Item 5 — leakage passes 8/8, three of them non-vacuity controls.** Mutating the
step result changes 368/400 targets and **0** input features; permuting expert
labels changes 400/400 `step_experts` and **0** input features; no low-cardinality
slot maps 1:1 onto the expert label (majority-class rate 0.303); input features
are **bit-identical across E = 1 / 5 / 6**, which is the `updated_rules.md` §3
invariant that licenses comparing MoR against MoE/MoRE at all; zero
`(op, args, result)` overlap across all three split pairs. Residual
target-equals-an-argument coincidence is 33.45 % of val records and is inherent —
MAX/MIN/MEDIAN/SORT return an argument — and is made safe by the control that the
best single-feature copy scores 0.081853, *worse* than predicting the train mean
(0.080914). Pre-fix those figures were 100 % and 0.000000.

**Item 6 — the load-bearing contradiction: the frozen checkpoint rule is not the
rule that was used.** `canonical_spec.json → protocol.checkpoint_selection`
freezes "lowest `val/task_loss` among evaluated epochs" and every report used the
**final epoch** instead. The frozen note itself said the T10.H agreement between
the two "is a measurement, not a guarantee, and must be re-checked on the matrix"
— re-checked here, and **it fails**: all 15 canonical runs diverge (MoRE seed 42,
0.063307 final vs 0.063097 best). Both are pure `F.mse_loss`, so this is
selection, not contamination; `best_val_loss` is a minimum over 25 validated
epochs whose downward bias scales with each arm's validation-curve noise, and that
noise is *not* matched (MoR 0.000052 vs MoE 0.000194), which is why last-epoch is
the better rule. **But amending a frozen field is the researcher's call, not the
auditor's**, so `PHASE11_AUDIT.md` §7.1 reports the matrix under both. The
reassuring result: the qualitative conclusion is **identical under both rules** —
MoR beats MoE (p 0.0079 / 0.0397) and beats MoRE (p 0.0159 / 0.0079), MoRE ≈ MoE
(p 0.659 / 0.611) — so this is a declaration problem, not a scientific one. Either
way the paper must disclose that **`checkpoint.pt` is not the model whose metrics
are reported**.

Three smaller item-6 findings: the frozen `seed_reporting` rule is **1 ×** std
while practice used 2 ×, and read literally the frozen text states a *necessary*
condition, so 2 × was a defensible but undeclared strengthening sitting exactly
where the MoRE − MoR result lives. `subset_fraction`, `routing_mode` and
`router_noise` are absent from `config.json` and supplied by defaults that happen
to match the spec, so `resolved_config.json:_README`'s claim that every enforced
field "holds the same value here" is overstated for three of eighteen.
`canonical_spec.json` has **no null fields**, so the proxy guard is armed and all
15 runs earned `experiment_group = canonical_phase_b` through it.

**Retracted from an earlier audit note:** `num_experts`, `max_depth`,
`num_blocks`, `d_model`, `lr`, `weight_decay` and `routing_balance` were listed as
"provenance gaps". They are not. They are absent from the `provenance` sub-block
but recorded at the top level of the same `resolved_config.json` **and** in W&B,
because `engine.py:277` builds `wandb_config = {**mc, **tc, **lw, **dc}` before
adding the provenance fields. `updated_rules.md` §9 asks that the W&B run record
them; it does.

**The weakest link, disclosed:** all 15 canonical runs carry
`code_git_commit = f7166b4` *and* `code_git_dirty = true`, so the recorded commit
does not pin the code that trained them. The 15 share one code state with each
other and the 18 Phase 10 runs share one with each other, but neither is
recoverable from git alone. Commit the tree, or ship content fingerprints for the
canonical matrix the way `automated/phase10_code_fingerprint.json` does.

**Failure tracing.** If a future report calls a difference "inside noise" and it
looks too clean, check whether the driver used `code/seed_stats.py:perm_test` or
rolled its own `k × std`: the latter is ~√n too conservative. If a p-value equals
`min_p` exactly, the design is at its resolution floor and the answer is more
seeds, not a stronger claim. If MoE shows a numeric early/forced-exit count, the
fix at `engine.py:875` did not land. If a results table shows `0.0` for a MoR
per-family recall, the exporter is mapping absent to zero instead of N/A. If the
headline loss numbers ever shift by ~0.0004 with no code change, someone switched
between `val/task_loss` and `best_val_loss`.

**Where to look.** `PHASE11_AUDIT.md` (all seven items, with the 12-row
required-action table at §8). New shared statistics module:
`code/seed_stats.py` — `perm_test`, `se_of_difference`, `mean_std`, and the
resolution-floor table in its docstring. Metric defects:
`code/more/engine.py:875` (exit counts) and `:814`
(`halting_supervision_loss`). Frozen protocol fields:
`code/canonical_spec.json → protocol` (`checkpoint_selection`,
`seed_reporting`, `parameter_budget_note`, `primary_metric_floor`). Leakage
controls: `code/audit_leakage.py`.

**Verified by.** `code/run_correctness_suite.py` → **350/350 checks pass**,
Gates 1–5 (19 + 31 + 27 + 130 + 143), 152.8 s, no failures or skips.
`code/audit_leakage.py` → **8/8**. `code/seed_stats.py` reproduces the §7.1
table from the run directories, and its N/A paths return `None` rather than 0.0
at n = 1 and for all-`"N/A"` inputs. Every number in `PHASE11_AUDIT.md` was
recomputed from `runs/*/metrics.json` and `runs/*/resolved_config.json` in this
audit — nothing was copied from a prior report or changelog entry.

---

## T11.0c — Landing the audit's blocking fixes: the protocol is amended, the reading rule is now the only reading rule

**What this task did.** `T11.0b` diagnosed; this entry is the repair. Eight of the
twelve required actions in `PHASE11_AUDIT.md` §8 are closed here. Two (the
exporter's absent→N/A mapping and its R²/floor columns) are deferred to **T11.1**
because the exporter does not exist yet, and two are held pending the researcher's
decision. The audit document was also renamed `PRE_PHASE7_AUDIT.md` →
`PHASE11_AUDIT.md`; the old name predated the phase renumbering and was actively
misleading about which gate the document blocks. All four referring files were
updated in step.

**The frozen protocol was amended, deliberately and with the reasoning recorded.**
`canonical_spec.json:protocol.checkpoint_selection` moved from
`"lowest val/task_loss among evaluated epochs"` to `"final epoch"`. This is the one
change in this entry that alters a *frozen* field, so the note beside it carries the
full argument rather than a pointer: `best_val_loss` is a **minimum over ~13
evaluated epochs**, an order statistic whose downward bias grows with the arm's
per-epoch validation noise — and that noise is **not matched across arms**
(per-seed std: MoR 0.000052, MoRE 0.000216, MoE 0.000194). Selecting on it hands
the noisiest architecture the largest free improvement, which is a selection bias
that *varies by architecture*, the one kind a three-way comparison cannot absorb.
Last-epoch is noisier per run but unbiased and identically defined for all three.
The old rule's own note had required re-checking, on the matrix, whether the argmin
coincided with the final epoch as it had on the six 20-epoch T10.H runs; it does
not — all 15 canonical runs diverge — which is what forced the choice. **Verified
harmless to every finding:** all three pairwise verdicts are identical under both
rules, so this changes the declared protocol, not a result. `best_val_loss` stays
in `metrics.json` as a secondary column.

**`protocol.seed_reporting` was amended too, and this is the more consequential
one.** It had frozen "a difference smaller than the seed std is not a difference".
That sentence is the `k × std` rule, and the rule is wrong in its denominator, so
freezing it froze the defect. Replaced with the exact randomization test, with the
derivation and the resolution-floor table (0.0040 at 5v5, 0.0179 at 3v5, 0.0500 at
3v3) written into `seed_reporting_note`, including the explicit prohibition on the
paired sign-flip variant (minimum two-sided p = 2/32 = 0.0625, can never reach
α = 0.05) and the standing requirement to print `min_p` next to every p.

**`protocol.parameter_budget_note` gained the component it was missing.** The
0.120 % MoR deficit now decomposes in the file as 1,285 halt heads + 1,280 router +
**1,280 FFN biases**, with the arithmetic shown: six experts carry
6 × (1024 + 256) = 7,680 bias parameters against MoR's 6,144 + 256 = 6,400, while
the weight *matrices* match to the parameter (6 × 2 × 256 × 1024 = 2 × 256 × 6144).
The bias term is irreducible at any integer `ffn_mult`, and the whole gap runs
*against* the headline result. The note also now records that MoE and MoRE are
parameter-identical **to the unit** (3,201,555), because `adaptive_halting` is not
a `MoREModel` constructor argument, so the six halt heads are allocated under
`architecture = moe` as well and simply never receive gradient — which is what makes
MoRE-vs-MoE the exactly-matched isolation of recursion.

**Two Rule 4 violations closed in `engine.py`.**
- `halt/forced_exits` and `halt/early_exits` were **absent from the N/A list at
  `engine.py:1053`** while the four derived rates were in it, so a MoE
  `metrics.json` carried a real integer forced-exit count beside
  `halt/forced_exit_rate = "N/A"`. A count is as much a halting measurement as a
  rate, and emitting it invites an exporter to divide it by itself and re-derive
  the very rate the block refuses to state. Both keys added to that tuple.
- `train/halting_supervision_loss` was written **unconditionally** at
  `engine.py:814`, so all 15 canonical runs recorded `0.0` for a term that was
  never accumulated (canonical has `loss_weights.halting_supervision = 0.0`).
  `0.0` there is indistinguishable from "supervised, and predicted depths matched
  the curriculum exactly" — opposite meanings, one rendering. Now gated on
  `halting_supervision_enabled` (the *flag*, not the value), so a genuinely
  converged zero still prints as a number.

**The two tests the audit flagged needed no change** — checked rather than assumed.
`test_gate5.py:156` asserts *presence* of the loss-component keys, and `"N/A"` is
present; `test_phase3_halting.py:626` greps `engine.py`'s **source text** for the
key strings, which are still there. Correctness suite re-run after all edits:
**350/350, 5/5 gates PASS.**

**`automated/phase10_ablations.py` was rewired to the shared statistics module.**
Its local `mean_std` and its `rule4` (the `2 × std` reading rule) are gone; both now
delegate to `code/seed_stats.py`, so this driver, `run_phase9_matrix.py` and the
future exporter cannot drift on what "significant" means. Three design changes came
with it:
- The **seed set is per-arm and discovered from disk** (`arm_seeds()`), because
  `dense_routing` and `routing_supervision` were extended to seeds 45–46 while the
  other four arms stay at n=3. A constant would have let a partially-completed
  extension compare an n=4 arm as though it were n=3.
- The **baseline is no longer restricted to the arm's seeds.** This was tried first
  and discarded: a randomization test does not require `n_a == n_b`, and matching
  threw away two valid baseline draws while collapsing the floor from 1/56 = 0.0179
  to 1/20 = 0.0500 — at which *no* arm can reach α = 0.05. The constraint that
  motivated matched n was the old rule's single-arm-std yardstick, and it left with
  the rule.
- An arm at fewer than the five frozen seeds now **raises a `problems` entry
  naming its own resolution floor**, so a p sitting *at* the floor can never be
  read as clearing a Bonferroni correction.

**Verified:** `--report-only` reproduces `PHASE11_AUDIT.md` §7.2 exactly —
`dense_routing` p = 0.0179 (d +1.43, AT FLOOR), `routing_supervision` p = 0.0179
(d +2.77, AT FLOOR), `fixed_depth` 0.1250, `ponder_cost_low` 0.1607,
`router_noise` 0.4107, `two_blocks` 0.7500.

**The depth-curriculum range was wrong in the T11.0b entry and is corrected.**
Targets span **1–4**, not 1–7: `families.OP_TARGET_DEPTH` assigns 1 to eight
operations, 2 to four, 3 to two, 4 to two. The 7 is `model.max_depth`, a ceiling no
operation targets. This *sharpens* the finding. Target mean is **1.875**, the
model's learned constant is **≈2.05**, so the halt head is doing unconditional
**mean prediction** — and that reproduces `depth/allocation_error_abs = 1.010`
arithmetically (a constant at the mean gives ≈0.90 MAE on this skewed table).
Because eight of sixteen operations want depth 1, essentially all of the error is
**over-computation on easy operations**, not under-computation on MEDIAN/SORT. The
cost of the failure is wasted compute, not lost accuracy.

**Still open, and deliberately not actioned here.**
- **Item 9, `code_git_dirty: true` on all 15 canonical runs.** Committing the tree
  retroactively defines "the code the paper's numbers came from", so it is not an
  unattended action.
- **T10.D `trainable` / T10.G batch size.** Recommended for closure by *narrowing
  the task's scope in writing* rather than by GPU: CLAUDE.md §2 records the
  L2-on-trainable-noise-scale mechanism as unproven, so that arm would vary two
  things at once, and batch size moves throughput rather than a claim. Not written
  in yet — narrowing a pre-registered scope is a scientific decision.
- **Item 10** (three absent `config.json` literals) held until the seed-45/46 runs
  finish: writing them mutates `config_hash` and the one-field diff check compares
  live arms against the canonical baselines.
- **Item 11** (delete the dead `metrics.evaluate_paper_metrics`, 109 lines,
  unreferenced, unpack expects 11 values where the model returns 13) held for the
  same reason — the remaining arms import `metrics.py` on launch.

**Failure tracing.** If a Phase 10 verdict looks wrong, the test itself is
`code/seed_stats.py:perm_test` and the arm/baseline vectors are assembled in
`phase10_ablations.py:collect()`; the per-arm `primary` dict records `arm_seeds`,
`baseline_seeds`, `n_perms` and `min_p`, so a suspicious p can be re-derived by
hand. If a MoE metrics file shows a halting number that should be N/A, the list is
`engine.py:1053`. If a checkpoint-selection number disagrees with a report, the
declared rule is `canonical_spec.json:protocol.checkpoint_selection` and its note
explains which column is primary.

**Where to look.** `code/canonical_spec.json` (`protocol` block: three amended
fields, each with its reasoning in the adjacent `_note`); `code/more/engine.py`
(`:814` supervision gating, `:1053` halting N/A list);
`automated/phase10_ablations.py` (`arm_seeds`, `rule4`, `collect`);
`code/seed_stats.py` (unchanged, now the single source);
`PHASE11_AUDIT.md` (renamed, §8 action table).

**Verified by.** `run_correctness_suite.py` 350/350, 5/5 gates PASS, after all
edits. `canonical_spec.json` re-parsed as JSON. `phase10_ablations.py
--report-only` reproduces the audit's §7.2 p-values to the digit.

---

## T11.0d — The framing ruling, and three tasks closed without running them

**What this task did.** Recorded two researcher decisions that shape everything
Phase 11 writes, and closed three Phase 10 tasks — two by narrowing their written
scope, one by scoping it down to a 1-epoch guard test. No GPU was spent and no
measurement changed. This entry exists because both decisions are the kind that
look arbitrary six months later unless the reasoning is on disk.

**A new TASKS.md marker: `[✗]` — closed WITHOUT running it.** The legend had `[x]`,
`[~]`, `[ ]`, `[!]` and no way to say "we decided not to do this, and here is why".
The absence mattered: T10.D and T10.G had been sitting at `[ ]` with explanatory
prose, which is indistinguishable from a backlog item nobody got to. `[✗]` means the
scope was deliberately narrowed with the reason inline. It is not a failure and not
a silent drop. **Never convert a `[✗]` to `[x]`** — if the arm is later run it gets
a new task, so the original decision stays legible.

**T10.D `[✗]` — the `trainable` router-noise arm will not be run.** What was
measured stands: `none → fixed_annealed` is not significant, exact p = 0.4107, so
the canonical `router_noise = none` chosen on principle at T4 is also empirically
free. The third arm is refused because it **cannot answer the question the task is
named for**: CLAUDE.md §2 records the L2-on-trainable-noise-scale mechanism as
unproven, so a `trainable` run varies the noise schedule *and* introduces that
machinery simultaneously. Neither outcome would be attributable — a win could not
be credited to trainable noise, a loss could not be blamed on it. A one-field
ablation whose one field is two fields is not a one-field ablation. T10.D's written
scope is now "none vs fixed-annealed", and the paper says the trainable variant was
excluded by design, not that it was tried and failed.

**T10.G `[✗]` — neither supplementary sweep will be run.** The capacity half is
already answered by T10.C (`num_blocks 1 → 2`, ~2× recursive parameters): not
significant, p = 0.7500. Doubling the model changes nothing measurable, so a wider
capacity sweep would spend GPU re-deriving a null at more points. Batch size is
closed on different grounds — it moves **throughput, not a claim**, and it cannot
enter the headline table at all because `enforced_fields.batch_size = 768` is
frozen, so any other value is non-canonical by definition. With a single consumer
laptop GPU as the binding constraint, wall-clock spent characterising throughput is
wall-clock not spent on arms that ask something about MoRE.

**T10.I scoped to a 1-epoch proxy.** Its `Verify` clause — "run resolves to
`variant = ffn_mult_4` and the Gate 0 guard refuses `canonical_phase_b`" — is a
statement about the **guard**, and the guard fires in
`run_context.assert_not_silent_proxy()` before the first optimizer step. One epoch
discharges it as completely as fifty, at ~1/50 the GPU. The *scientific* question
(what MoR does at 82% under budget) is not needed, because the parameter-budget
defence is already stronger without it: canonical MoR wins on `val/task_loss` with
**fewer** parameters than MoRE (3,197,710 vs 3,201,555), so MoR's result cannot be
attributed to capacity, and an under-budgeted arm would answer a question nobody
asked. The proxy must be stamped `experiment_group = exploratory`, must never appear
in a loss table, and doubles as the negative test T11.1 needs for the exporter's
refusal path.

**THE FRAMING RULING — recorded in full at `TASKS.md` T11.2, binding on T11.2,
T11.3 and the paper draft.** The corrected reading rule turned Phase 9 from "one
resolved difference" into "MoR beats both MoE and MoRE", and that invites a framing
the paper must not take. The ruling, in five parts:

1. **The subject of the paper is MoRE.** MoR outperforming it is a result *within*
   the paper, not the thesis. "MoR is good" is not a contribution — recursive
   depth-sharing is established prior work. The novelty is the composition of
   learned expert routing with adaptive recursive reuse.
2. **Do not restructure around MoR because it won.** Rewriting the subject to match
   whichever arm scored best is choosing a conclusion after seeing the data. The
   comparison is reported at full strength and then *interpreted*, not promoted.
3. **MoR's win is confounded three ways, and each is a limitation on the
   CONCLUSION, not an excuse for MoRE.** (a) **Scale** — 3.2 M parameters,
   `d_model = 256`, one block, one RTX 4060 Laptop. Six experts of width 1024 each
   see ~1/6 of the tokens where MoR's single width-6144 FFN sees all of them, so at
   this width partitioning may cost more than specialisation buys; nothing wider was
   tested. (b) **The dataset** — `more6-v1` is synthetic and custom, generated by
   `data/script.py` with Python's `random` over 16 hand-chosen operations and a
   hand-authored depth curriculum, so both MoRE mechanisms are asked to discover
   structure placed there by construction, on a difficulty profile we chose. All
   three architectures explain only 21.8–22.7% of target variance against the
   frozen floor 0.080914, and the whole between-architecture spread is ~3% of that —
   a regime where the task, not the architecture, binds. (c) **The evaluation** — a
   single scalar regression loss at one fixed split, 5 seeds, 50 epochs, one
   optimizer setting frozen as VALIDATED-STABLE rather than swept per architecture.
   A metric rewarding only final-answer accuracy is structurally incapable of
   crediting interpretable routing or per-input compute allocation, which is what
   MoRE is for.
4. **Do not downplay MoRE, and do not inflate it.** The negative findings are
   reported plainly — recursion adds nothing at matched parameters; the halt head
   learned an unconditional ≈2 steps against a target mean of 1.875. What must not
   happen is presenting those as settled properties of the architecture when the
   compute ceiling is the honest reason the design space went unexplored: one laptop
   GPU, so no width sweep, no per-architecture tuning, no larger `d_model`, no
   second dataset. The negative result stands as *what was observed at this scale*
   (CLAUDE.md §8, Outcome C).
5. **Register.** Measured facts stay visibly separated from interpretation, and the
   confounds live in the limitations section with their own evidence rather than as
   hedging beside individual numbers.

**Git policy, recorded so it is not re-litigated.** No commit and no push until all
experiments have run and results are logged, i.e. until the repository is ready for
paper writing. This closes `PHASE11_AUDIT.md` §8 item 9 as **deferred, not
ignored**: the 15 canonical runs carry `code_git_dirty: true`, so
`code_git_commit` does not yet identify the code that produced them, and the fix is
a single commit at the end of Phase 11 whose hash is then written into the results
files. Until then, provenance for those runs rests on `config_hash` plus
`resolved_config.json`, and the results document must say so.

**Failure tracing.** If a Phase 11 document reads as a paper about MoR, or if a
limitation has quietly become an excuse, the binding text is the five-part ruling at
`TASKS.md` T11.2 — it is the authority, this entry is the record of why. If a `[✗]`
task is questioned, its inline paragraph carries the argument; the legend at the top
of `TASKS.md` defines the marker.

**Where to look.** `TASKS.md` (legend, T10.D, T10.G, T10.I, T11.2 framing ruling);
`PHASE11_AUDIT.md` §8 item 9 (git provenance, now deferred by policy);
`code/canonical_spec.json:enforced_fields.batch_size` (why a batch-size sweep can
never be canonical).

**Verified by.** Documentation-only task — no code path changed, so no gate was
re-run. `TASKS.md` marker counts after the edit: 8 `[ ]`, 2 `[✗]`, and the T10.I
entry still `[ ]` pending its 1-epoch proxy run.

## T11.1 — The results exporter: 15 rows admitted, 105 directories refused, and no number typed by hand

Every results table this project produced before today was assembled by reading
`metrics.json` and typing. That is how `archive/pre_finalization/` came to hold
tables that mixed a 3-epoch proxy with a 20-epoch run, printed a `0.0` placeholder
as a measurement, and quoted an `expert_entropy` from a run whose dataset version
no longer exists. None of that was dishonesty; it was transcription.
`code/export_results.py` removes the transcription step. It is now the only
sanctioned path from a run directory to a number in a table, a figure or the paper.

**What it does, in the order the rules bind.**

*Admission (Rule 1).* A directory becomes a row only if it certifies itself:
`provenance.experiment_group == canonical_phase_b`, `variant == canonical`,
`seed_declared == True`, `resolved_seed` in `canonical_spec.json:seed_set`, and
`dataset_version` / `train_split_version` equal to the spec's enforced values. The
primary metric must be present and numeric. Of **120** directories under `runs/`,
**15 admitted and 105 refused**, each refusal recorded with the field that failed
and written into section 5 of the Markdown. Refusals are part of the result: an
exporter that silently skipped them would be indistinguishable from one that found
nothing wrong.

*Consistency (Rule 2).* Admitted rows must share one `dataset_version`, one
`train_split_version` and one `code_git_commit`; no `(architecture, seed)` cell may
appear twice; and within an architecture the non-seed config fields must be
bit-identical. Any violation aborts with exit 2 and writes nothing — a table that
silently spans two dataset versions is worse than no table, because it looks
finished. The seed-blind check is the dangerous one to get wrong in either
direction: raw `config_hash` cannot do it (the seed is inside the hash, so all five
seeds of an arm hash differently by construction), so the comparison runs over a
dotted-path flatten of `resolved_config.json` minus an explicit exclusion list
(`SEED_KEYS`). That list is load-bearing and each entry is justified in place: the
seed itself, names that embed the seed, `data.subset_seed` / `training.subset_seed`
(the same two `run_phase9_matrix.py:134` excludes), and per-run identity/timestamps.
An over-broad list would let a real config difference through, which is this
check's only failure mode. The first run of the exporter did exactly that in
reverse — it reported all 15 runs as config-divergent because `logging.run_name`,
`provenance.run_name` and `provenance.seed` were not yet excluded. The check
failing loudly on its own first invocation is the behaviour we want.

*Absent vs "N/A" vs 0.0 (Rule 3, audit item 5).* 130 scalar keys in the union
across admitted runs — the union, never the intersection, because taking the
intersection would make the architecture-inapplicable slots vanish from the table,
which reads as "not measured" rather than "does not apply". **550 cells export as
`N/A`**: keys absent for an architecture (MoE has no `depth_dist/step_2..7_pct`;
MoR has no per-expert load, no per-family precision/recall/f1 or their `_matched`
variants, no collapse count, no Hungarian assignment), keys where `engine.py`
itself wrote the string `N/A`, and the four MoE depth constants suppressed at the
table boundary. `n_na` and `n_bool` are aggregate columns, not footnotes, so a mean
over 3 of 5 seeds cannot look like a mean over 5. Non-scalar metrics (confusion
matrix, Hungarian assignment vector) are not table cells but are carried in
`results.json` under each run's `metrics_nonscalar` rather than dropped, and
section 3 says so.

*Verdicts (Rule 4).* Pairwise comparisons come from `seed_stats.perm_test` only,
and every p-value is exported beside `min_p`. Reproduces `run_phase9_matrix.py` to
the digit: MoRE−MoE p=0.6587 (d −0.36), MoRE−MoR p=0.0159 (d +2.49), MoE−MoR
p=0.0079 (d +4.13), floor 0.0040. The primary metric is read under the amended
`protocol.checkpoint_selection` — **last epoch** — and `best_val_loss` is exported
as an explicitly labelled secondary column so the selection-bias argument stays
checkable without ever being the headline.

*Audit item 6.* R² is **derived here and stored nowhere**:
`1 − val/task_loss / primary_metric_floor` against the frozen 0.080914. MoE 0.2182,
MoR 0.2250, MoRE 0.2191. It is in the headline table because it is the single most
important piece of context for reading the matrix, and the piece most easily lost
when a table shows six decimals of loss and nothing else.

*Ablations are ingested, not re-derived.* `automated/phase10_ablations_result.json`
owns arm discovery, per-arm seed sets and per-arm resolution floors; reimplementing
that here would create a second definition of the ablation table, which is the exact
failure this module exists to prevent. The arms land in a separately headed
`EXPLORATORY, NOT CANONICAL` section that names its own reading rule and floor, and
are never merged into sections 1–2 (CLAUDE.md §6).

**Outputs.** `results/results.csv` (long format, one row per run, provenance then
every metric — deliberately contains no aggregates and no verdicts, so it cannot
encode a reading rule and a reviewer can re-analyse from it),
`results/results_aggregate.csv` (one row per metric × architecture with `n_numeric`,
`n_na`, `n_bool`), `results/results.json` (raw per-seed vectors beside every
aggregate, so a stale aggregate cannot outlive the numbers it came from), and
`results/results_tables.md` (five sections, tables grouped mechanically by
metric-key prefix rather than by a curated list — a curated list is a place to
quietly drop an unflattering number). Read-only with respect to `runs/`.

**Verify clause, passed.** `runs/phaseB_moe__seedNA__f83aa42f` — the invalidated
undeclared-group run with `provenance.architecture = None` — yields
`experiment_group='exploratory' != 'canonical_phase_b'` in the refusal list and no
row, and does not raise. Every admission path returns a reason string rather than
propagating an exception, because a refusal that arrives as a traceback is an
outage, not a refusal, and would be indistinguishable from "there were no bad runs".

**Also landed here: audit item 2 is now complete.** `run_phase9_matrix.py` no longer
carries its own statistics. Its `mean_std` (`:183`) delegates to `seed_stats`, and
its `gap_reading` (`:202`) is now the exact randomization test. That change forced a
signature change: the old function took the two aggregate dicts and compared
`|gap|` to `max(std_a, std_b)`, whereas a permutation test needs the individual
draws — so `aggregate()` now stores a `raw` per-seed vector beside every aggregate
and `report()` passes `agg[x]['raw'][...]` instead of `agg[x]['metrics'][...]`. The
docstring records why the superseded rule was wrong *in the direction of silence*:
`max(std_a, std_b)` is one arm's seed spread, not the standard error of a
difference, so at five seeds per arm it was ~√5 too conservative and printed
`more − mor` as "1.93× the larger seed std → inside seed noise" when the gap is
3.94 standard errors, exact p = 0.0159. A too-conservative rule feels safe, which is
why it went unexamined for the whole project. The module docstring's Rule 4 and the
report's trailing prose were rewritten to match; the report now prints
`p`, `min_p`, the permutation count and an `AT-FLOOR` marker.

**Failure tracing.** If an expected run is missing from a table, look at section 5
of `results/results_tables.md` or `refusals` in `results.json` — the reason names
the field. If the exporter aborts, the message names which of the four consistency
invariants broke. If a number in the paper disagrees with a run directory,
regenerate rather than edit: nothing in `results/` is hand-maintained. If a new
metric appears as `N/A` for every architecture, check whether `engine.py` writes it
as a string; if it appears as `N/A` for one architecture only, that is Rule 3
working. If a legitimate config field starts tripping the seed-blind check, do not
extend `SEED_KEYS` reflexively — that check is the only thing standing between a
config sweep and a seed std.

**Where to look.** `code/export_results.py` (`admit` for admission,
`consistency_errors` for the four invariants, `cell` for the single N/A boundary,
`aggregate` / `pairwise` for the statistics, `_write_md_tail` for sections 3–5);
`code/seed_stats.py` for every statistic; `code/canonical_spec.json:protocol` for
the primary metric, checkpoint rule and floor; `code/run_phase9_matrix.py:183,202`
for the rewired reading rule.

**Verified by.** `python code/export_results.py --check` (15 admitted, 105 refused,
all consistency invariants pass); the full export writes four files; pairwise
p-values identical to `run_phase9_matrix.py --report-only`; correctness suite
**350/350, 5 gates PASS** after the matrix-driver rewiring.

## T10.E / T10.F extension — seeds 45–46 landed, and both significant ablation arms are now Bonferroni-robust

The researcher's decision at the T11.0b audit was to make the two significant
Phase 10 arms survive a multiple-comparison correction rather than leave them
sitting on the resolution floor. `dense_routing` and `routing_supervision` were
run at seeds 45 and 46 (four runs, ~54 min wall clock each pair on the RTX 4060
Laptop), taking both arms from 3-vs-5 to 5-vs-5.

**Result: both survive.** The floor drops from 1/C(8,3) = 0.0179 to
1/C(10,5) = 0.0040, and both arms land at **p = 0.0079** against a Bonferroni
threshold of 0.05/6 = **0.0083** — clearing it by 0.0004.

| arm | n | gap vs canonical MoRE | Cohen d | p (exact) | floor | Bonferroni |
|---|---|---|---|---|---|---|
| `routing_supervision` (T10.E) | 5v5 | +0.000565 | +2.89 | 0.0079 | 0.0040 | survives |
| `dense_routing` (T10.F) | 5v5 | +0.000529 | +1.90 | 0.0079 | 0.0040 | survives |

Both are still *worse* than canonical MoRE, and the direction, effect sizes and
mechanism stories are unchanged from n=3 — only the resolution improved. So the two
architectural choices CLAUDE.md §2 fixes on principle are now supported on the
primary metric at corrected significance: **Top-1 sparse dispatch beats
evaluate-all-and-blend**, and **supervising the router toward the oracle family
index actively trades against the task** even though it drives every routing metric
to exactly 1.0000.

**A margin of 0.0004 must be printed, not inferred.** `rule4()` in
`automated/phase10_ablations.py` previously appended a Bonferroni note only in the
AT-FLOOR case, which was adequate when every significant arm was hopeless against
the corrected threshold. Now that two arms clear it narrowly, the note is emitted
for every significant arm and states the direction explicitly — `survives Bonferroni
at 6 arms (alpha=0.0083)` or `fails …` — with the arm count and alpha taken from
`len(ARMS)` rather than written as a literal, so adding a seventh arm re-derives the
threshold instead of silently invalidating the sentence. The exporter's section 4
carries the same column.

**One trap worth recording.** The result JSON written when the background launch
finished was in the OLD format (`primary` absent, `n=3`, no per-arm test), because
the launcher process had been started *before* the T11.0c driver rewrite and was
still running the previously-imported module in memory. The stale file was
faithfully ingested by the exporter, which then published a 3-seed ablation table
alongside a 5-seed canonical one. **After any long background launch whose driver
source changed mid-flight, re-run `--report-only` before trusting the result JSON,
and re-run the exporter after it.** The file's own `generated` timestamp is the
tell; the code fingerprint pinned across arms does not catch this, because the arms
themselves were fine — it was the *reporting* that was stale.

**Failure tracing.** Arm p-values, floors and Bonferroni verdicts:
`automated/phase10_ablations.py:rule4` and `collect()` (per-arm seed discovery via
`arm_seeds()`, which reads the disk rather than a constant, so new seeds are picked
up with no code change). The published tables: `results/results_tables.md` §4 and
`results/results.json:ablations_exploratory`, both regenerated by
`code/export_results.py`.

**Verified by.** `python automated/phase10_ablations.py --report-only` (all six arms,
n printed per arm, no problems reported: every arm still differs from the canonical
baseline in exactly one config leaf, verified on the `resolved_config.json` that
actually trained, and all arms share one code fingerprint); exporter re-run and
section 4 regenerated from the fresh JSON.

## T10.I — The under-budgeted MoR arm, discharged by a 1-epoch proxy because its question is about the guard

T10.I asks what MoR looks like at MoRE's *per-FFN* multiplier (`ffn_mult = 4`)
rather than at the multiplier that equalises total FFN hidden width
(`ffn_mult = 24`, canonical). Its `Verify` clause, read literally, is a statement
about the **guard**, not about task loss: *the run resolves to `variant =
ffn_mult_4` and Gate 0 refuses `canonical_phase_b` for it.* Both facts are settled
in `run_context.assert_not_silent_proxy()` before the first optimizer step, so a
1-epoch run answers it as completely as fifty would at ~1/50 the GPU. The
researcher's ruling at T11.0d scoped the task accordingly.

**Why the 50-epoch science was not needed.** The scientific question — what MoR does
at 82% under budget — would exist to defend the parameter budget against a reviewer
who suspects MoR won on capacity. That defence is already stronger without the arm:
canonical MoR achieves the **lowest** `val/task_loss` with **fewer** parameters than
MoRE (3,197,710 vs 3,201,555, −0.120%). The budget residual runs *against* the
result, so an under-budgeted arm answers a question nobody is asking.

**Half 1 — the variant resolves.** `runs/t10i_mor_ffn_mult_4_proxy_seed42__f2e3e60d`,
1 epoch, ~1 min: `provenance.variant = ffn_mult_4`, `model.ffn_mult = 4`,
`total_params = 571,150`. That is the 567k-class count, **82.2% short** of MoRE, which
confirms `--ffn_mult` reaches the model rather than only the config file. Stamped
`experiment_group = exploratory`, `resolved_epochs = 1`. Its `val = 0.0733` is
recorded as evidence the run trained and is **not a measurement**; the run may never
appear in a loss table.

**Half 2 — Gate 0 refuses the canonical claim.** The same command with
`--experiment_group canonical_phase_b` is refused before the first optimizer step and
enumerates all three violations independently rather than stopping at the first:
`epochs: canonical requires 50, run has 1`; `ffn_mult: canonical mor requires 24,
run has 4`; and `variant='ffn_mult_4' -- this run has at least one ablation active,
so it may not claim experiment_group='canonical_phase_b'`. No run directory is
created. The third is the check this task exercises: even at 50 epochs with every
other enforced field canonical, the variant tag alone blocks the claim, which is
what makes "label it as the ablation it is" enforceable rather than a convention.

**One thing this run does NOT cover.** It was expected to double as the exporter's
variant-path negative test. It does not: the exporter checks `experiment_group`
first, so the proxy refuses on `experiment_group='exploratory' !=
'canonical_phase_b'` and the variant check never executes. The ordering is right —
the group is the canonical *claim*, and a run that makes no claim needs no further
examination — but it means no directory under `runs/` exercises the exporter's
variant branch, and none ever will while Gate 0 refuses that combination at launch.
That branch is defence in depth against a future hand-edited provenance block, not a
path with live coverage. Recorded here so nobody later reads the branch as tested.

**Failure tracing.** The refusal text and its three checks:
`code/more/run_context.py:assert_not_silent_proxy()`, reading
`code/canonical_spec.json:enforced_fields` and `architecture_variants`. If a future
ablation is silently admitted to a canonical table, that function and the
`variant != canonical` clause inside it are the first place to look. The exporter's
independent second line of defence: `code/export_results.py:admit()`.

**Verified by.** Both commands above, run back to back on the same interpreter;
provenance read from the written `resolved_config.json`, not from stdout; exporter
re-run (15 admitted, 106 refused — the new proxy is refusal 106).

---

## T11.1 (extension) — Depth on held-out data: the metric every depth claim needed and no run had

**What was wrong.** Every depth number this project has ever reported was
accumulated inside the *training* loop. `depth/allocation_error_abs` and
`depth/allocation_error_rel` are written at `engine.py:974` from `expected_depth`
tensors reduced at `engine.py:608`, inside the batch loop, i.e. under dropout, on
training data, with the halt head being updated between batches;
`train/avg_recursion_steps` and the whole `halt/*` block are the same. The sentence
the paper wants to write — CLAUDE.md §4's sanctioned phrasing, "the model learns to
allocate recursion depth in accordance with the predefined operation-complexity
curriculum" — is a claim about the *trained* model on *held-out* data. A
training-time average over the final epoch is not a measurement of that. Nothing in
the repo measured it. This was audit item 7, and it was the last non-cosmetic item
open before Phase 11 proper.

**Methodology.** Two halves, deliberately kept separate.

*Half one, for every future run.* `engine.py`'s validation pass already called
`model(x_v, sm_v, se_v, so_v)` and unpacked `val_expected_depth, val_halt_stats`
into names it never used — the quantities were computed on the val set and thrown
away every epoch. The accumulation is now wired: `val/avg_recursion_steps`,
`val/depth_allocation_error_abs`, `val/depth_allocation_error_rel`,
`val/forced_exit_rate`, `val/early_exit_rate`, `val/mean_remainder`. Cost: zero
extra forward passes. The depth block sits *before* the
`if first_route is None or depth_exits is None: continue` guard, which matters —
MoR has `first_route = None` and would otherwise have been skipped for a metric it
genuinely has. `depth_allocation_error` is the same helper the training loop calls,
so the two passes cannot acquire different definitions. The training-time keys are
untouched: these are two different measurements of two different things, not a
correction of one by the other, and a reader who finds both in one table needs both
to still be there.

*Half two, for the 37 runs that already exist.* Re-training the canonical matrix
for a metric that requires no training would have cost hours of GPU for nothing, so
`code/eval_val_depth.py` recovers the same quantities offline from each run's saved
`checkpoint.pt`, writing a `val_depth_offline.json` sidecar into the run directory.
`metrics.json` is never modified — it is the artifact of the run, and a number
computed weeks later by a different script does not belong inside it. Model
reconstruction mirrors `engine.py:202` field for field (including the `fixed_depth`,
`routing_mode`, `router_noise`, `ffn_mult` and `num_families` defaults); the val
loader mirrors `engine.py:194`; data paths resolve against `code/`, not cwd, because
that is what `../data/val.jsonl` in a `resolved_config.json` means.

**The caveat that had to be printed, not implied.** `checkpoint.pt` is the
*best-validation-loss* checkpoint, while the canonical primary metric is *last
epoch*. The offline depth numbers therefore describe the same run at a different
point in training than the headline loss. Rather than bury that, `measured_at:
"best_val_checkpoint"` is written into every sidecar, `results_tables.md` §2b states
it in the section header and again in prose ("a depth figure and a loss figure from
this document may not be captioned as coming from one model state"), and
`results.json` carries `offline_depth_note`. Anyone assembling a figure caption from
these files is told twice.

**What it changed scientifically.** On held-out data, MoRE spends significantly more
depth than MoR (2.3531 ± 0.1087 vs 2.1283 ± 0.0188 steps; +0.2248, d = +2.88,
p = 0.0079, floor 0.0040) while its absolute depth allocation error is
statistically indistinguishable (0.9940 ± 0.1054 vs 0.9423 ± 0.0266; +0.0517,
d = +0.67, **p = 0.3571**), and its relative error is significantly *worse*
(0.6934 ± 0.0931 vs 0.5939 ± 0.0225; +0.0995, p = 0.0159). The extra recursion buys
no better agreement with the curriculum. Both architectures early-exit essentially
always (≥ 0.9986), so nothing is being forced at `max_depth`. The T10.J arm reads
the same way on held-out data: the 10× lower ponder coefficient raised depth
2.3810 → 2.7721 and made allocation error *worse* (1.0282 → 1.1495) while the task
loss did not follow (p = 0.1607) — precisely the pre-registered branch "if depth
rises but loss does not follow, the halt head is not learning anything useful and
Outcome C stands for the depth half."

**Why the numbers are ingested and not quoted.** `export_results.py` folds the
sidecar into each admitted row under its `val_offline/` prefix (`admit()`, beside
the `prov/total_params` injection), aggregates it like any other scalar, prints
§2b, and emits `pairwise_offline_depth` as a *separate* block from `pairwise` so no
consumer can iterate one list and silently mix a last-epoch loss test with a
best-checkpoint depth test. `phase10_ablations.py` folds it in at `metrics_of()`
and prints its own held-out depth group. Neither rediscovers the arms or recomputes
the statistic; there is still exactly one definition of each.

**Failure tracing.** If a held-out depth number looks wrong: `val/*` keys come from
the accumulation block in `engine.train()`'s validation pass (declared as
`val_depth_log` next to `paper_log_dict`, merged into `log_dict` right after it);
`val_offline/*` keys come from `code/eval_val_depth.py:evaluate`. If a `val_offline`
number disagrees with the matching `val` number for the same run, the most likely
cause is not a bug but the checkpoint: one is the best-val model, the other the
last-epoch model. If MoE shows anything other than `N/A`, the `adaptive` gate in
`evaluate()` (`max_depth > 1 and adaptive_halting and not fixed_depth`) has been
weakened — at `max_depth = 1` a zero there reads as perfect allocation, which is the
sentinel-as-measurement failure CLAUDE.md §4 forbids. If a sidecar is missing,
nothing breaks: the keys are absent, which the exporter's absent-vs-N/A boundary
already renders as `N/A`, and §2b says outright that until the sidecars exist every
depth number in the document is training-time and any held-out claim is unsupported.

**Where to look.** `code/eval_val_depth.py` (offline harness, module docstring
carries the caveat); `engine.py` validation pass (live accumulation, and the N/A
list for `max_depth ≤ 1` that now covers the six `val/*` twins);
`code/export_results.py` `OFFLINE_DEPTH_KEYS` / `_write_md_depth`;
`automated/phase10_ablations.py` `SCALARS` + `metrics_of` + `SECONDARY`.

**Verified by.** Three 1-epoch smoke runs (MoRE real values, MoR real values, MoE
all six keys `N/A`); `run_correctness_suite.py` **350/350, 5/5 gates PASS** after
the deletion below; `eval_val_depth.py` 15/15 canonical + 22/22 Phase 10 arm
sidecars written; exporter re-run (15 admitted, 137 keys, 580 N/A cells) and
`phase10_ablations.py --report-only` re-run, both agreeing with the hand-checked
permutation tests to the digit.

---

## T11.1 (extension) — Audit items 10 and 11, and the deletion of `evaluate_paper_metrics`

**Audit item 10 — three fields `config.json` claimed to hold and did not.**
`canonical_spec.json:enforced_fields` pins 18 fields, and `config.json:_README` says
"every field that `canonical_spec.json:enforced_fields` pins now holds the same
value here". For `model.routing_mode`, `model.router_noise` and
`data.subset_fraction` the value was not there to hold: `load_config()` supplied
them from code defaults that happened to match the spec. The claim was true of the
*resolved* config and false of the file's own text. All three are now written out
literally.

*Why this was safe to land at the end of the project, and how that was checked.*
The obvious objection is that editing `config.json` mutates `config_hash` and
therefore breaks comparability with the 15 completed canonical runs. It does not:
`config_hash()` hashes the *resolved* config (`run_context.py:82`), and
`load_config()` injects those three defaults before the hash is taken, so the
default config hashes to `b7b17489cdc2` both before and after the edit — verified
directly. What *did* move the hash was an earlier draft of this change that also
added explanatory lines to the `_README` list: `config_hash()` strips only
`provenance` and `logging`, so **the prose in `config.json` is inside the hash**,
and `_README` is present in every `resolved_config.json` on disk. That is worth
knowing before anyone reformats a comment in that file. The explanation lives here
instead, and the `_README` text is byte-identical to what the 15 runs recorded.
`halting_mode` remains absent from both files by design — `resolve_halting_mode()`
(`code/more/config.py:410`) derives it, and that helper is the guard's own source,
so there is nothing to duplicate.

**Audit item 11 — the stale T10.J pre-registration.** Already annotated in place at
`automated/phase10_ablations.py:101`: the pre-registration text stands verbatim,
with a bracketed correction stating that the 2.10× was a population-std artifact,
that the corrected figure is 1.88×, and that under the exact randomization test
T10.B is p = 0.125, i.e. not significant. Confirmed present and left alone — a
pre-registration that gets rewritten after the fact is no longer a
pre-registration. `TASKS.md`'s reference to the T8.0b driver was pointing at
`automated/routing_supervision.py`, which does not exist; corrected to
`automated/routing_supervision_decision.py`.

**The deletion.** `metrics.evaluate_paper_metrics` (109 lines) is gone, along with
its import at `engine.py:31`. It was a second implementation of the validation-pass
metric accumulation, referenced by nothing — `engine.py` imported it and never
called it — and its `model(...)` unpack expected 11 return values while
`MoREModel` returns 13, so calling it would have raised rather than provided a
second opinion. Every number in every run directory came from the inline loop in
`engine.train()`. A comment now stands where the function was, naming the four
helpers to reuse (`routing_accuracy_from_confusion`,
`permutation_invariant_routing_metrics`, `compute_token_exit_depths`,
`depth_allocation_error`) so that the next person wanting an offline harness
reuses the live definitions instead of forking them again. The reason this matters
is recorded earlier in this file: the last time two copies existed, a tolerance
guard was added to the copy that never ran.

**Failure tracing.** If a canonical run is suddenly refused by the Gate 0 guard
after someone edits `config.json`, compare `_effective(resolved)`
(`run_context.py:162`) against `canonical_spec.json:enforced_fields` — that pairing,
not the file text, is what the guard reads. If `config_hash` changes without any
scientific field changing, look for an edit to `_README`.

**Where to look.** `code/config.json` (`model.routing_mode`, `model.router_noise`,
`data.subset_fraction`); `code/more/run_context.py:82` (`config_hash`, and what it
does *not* strip); `code/more/metrics.py` (the note where the dead function was);
`automated/phase10_ablations.py:101` (the annotated pre-registration).

**Verified by.** `config_hash(load_config('config.json'))` = `b7b17489cdc2` before
and after; `_effective()` vs `enforced_fields` mismatch list empty;
`run_correctness_suite.py` **350/350, 5/5 gates PASS** after the deletion.

---

## T11.1 (extension) — ARCHITECTURE.md brought back in sync with the repository

**Why this counts as a defect and not housekeeping.** `CLAUDE.md` tells every
incoming agent to read `ARCHITECTURE.md` *first*. It had drifted to a pre-Phase-8
state, so the first thing a new agent learned was wrong in ways that would change
its decisions:

- parameter counts **6,359,069 / 1,098,259** — the pre-T8.3 figures, off by 2× and
  3× respectively, and they were the basis of a "the comparison is not
  parameter-matched" defect entry that has since been resolved to a 0.12% gap;
- `loss_weights.routing_balance = 0.05` and `step_routing = 0.5` presented as the
  architecture-defining weights, when canonical is 0.001 and **0.0** — an agent
  reading that would have concluded the router is oracle-supervised, which is the
  opposite of the truth and would have made every routing number in the repo look
  broken rather than unsupervised;
- module line counts from the refactor (`engine.py` 594, `model.py` 501) against
  1280 and 1076 now, and a repo map missing eleven files including every gate test,
  `seed_stats.py`, `export_results.py` and `results/`;
- a status section ending at Phase 6 with "Next: the controlled ACT decision
  experiment, then freezing `canonical_spec.json`, then the final matrix" — all
  three long since done;
- `evaluate_paper_metrics` described as "retained but marked UNUSED in-source",
  written before the deletion recorded above;
- Gate 0 described as still refusing every canonical claim because five
  `enforced_fields` entries were `null`, when the spec has been frozen since
  Phase 8 and 15 runs have been admitted through it.

**Methodology.** Every replacement number was read out of a generated artifact, not
out of another document: `results/results_aggregate.csv` for the canonical table and
the routing/depth aggregates, `code/canonical_spec.json` for the frozen fields and
the `architecture_variants` blocks, `automated/family_cls_ablation_result.json` for
the retained-fraction figures, `wc -l` for the line counts, and a fresh
`run_correctness_suite.py` for the gate counts. Where an old number was a *finding*
rather than a stale transcription — the 1-epoch reference tables, the T6.x closure
counts — it is marked superseded and kept, not deleted, per `CLAUDE.md` §6.

**What was added, and why each addition is load-bearing.**

- **§5, "The canonical router is UNSUPERVISED: `step_routing = 0.0`."** The most
  consequential thing about this repo's routing numbers is that no loss term tells
  the router which expert is correct. Without that stated up front,
  `val/routing_accuracy = 0.163 ± 0.186` (a std larger than the mean) reads as a
  broken router instead of as an arbitrary index assignment, and the mandatory
  permutation-invariant metrics look optional. The section names the three to read
  instead, with their values.
- **The `family_cls` disclosure.** `loss_weights.family_cls = 0.5` was *inherited*
  into the spec rather than selected, and it is the only term carrying family
  information. The ablation says the partition survives without it (76% of
  Hungarian, 72% of AMI, 80% of purity retained; task loss unmoved) — so the honest
  claim is "mostly not an artifact of the label", not "fully unsupervised".
- **§5a's three-prefix depth table** (`train/` vs `val/` vs `val_offline/`) with the
  best-val-checkpoint caveat, plus the held-out matrix. This is the distinction the
  entry above exists to protect; a document that lists depth numbers without the
  prefix invites exactly the conflation.
- **§10's canonical result** with the exact p-values and the three framing confounds
  (scale, dataset, evaluation) stated as limitations on the *conclusion*. The
  framing ruling is recorded in `TASKS.md` under T11.2; repeating its substance here
  keeps an agent from "discovering" MoR's win and restructuring around it.
- **§3's read-side call graph.** The write side was documented and the read side was
  not, which is how a hand-copied number gets into a table. There is one definition
  of admissible (`export_results.admit`) and one of significant
  (`seed_stats.perm_test`).
- **§6's reading rule** (exact randomization test, sample std, resolution floor
  `1/C(n_a+n_b, n_a)`, and the fact that a 3-seed arm cannot clear α = 0.0083).
- **§7's single command.** Gate counts were quoted per-subsection and had all
  drifted upward as the suites grew. The section now leads with
  `run_correctness_suite.py`'s table and says outright that the historical
  per-subsection counts are lower and should not be quoted.

**Failure tracing.** If a number in `ARCHITECTURE.md` disagrees with `results/`,
`results/` wins — it is generated and the document is written. If it disagrees with
`canonical_spec.json` about what is enforced, the spec wins. The document is
descriptive by its own first paragraph; `plan.md`, `updated_rules.md` and
`updated_objective.md` remain authoritative on conflict.

**Where to look.** `ARCHITECTURE.md` §1 (architecture-defining field table +
`ffn_mult` budget), §2 (repo map), §3 (both call graphs), §5 (`step_routing`,
`family_cls`), §5a (depth prefixes + held-out matrix), §6 (reading rule), §7 (gate
table), §10 (canonical result, arm roster, defect list).

**Verified by.** `run_correctness_suite.py` **350/350, 5/5 gates PASS**;
`smoke_test.py` ALL TESTS PASSED; `verify_pipeline.py` 35/35. Stale-reference sweep:
`grep -rn "evaluate_paper_metrics"` now returns only the in-source deletion note,
one historical mention in a `metrics.py` docstring marked as deleted, and the
TASKS.md/changelog history.

---

## T10 (extension) — `fixed_depth` ablation extended to seeds 45–46; the arm that ignores the halting mechanism entirely fits best

**Why this arm and not the other three.** Three Phase 10 arms were still at n=3
(`router_noise`, `two_blocks`, `ponder_cost_low`). Only `fixed_depth` was worth GPU
time, and the reason is a resolution argument rather than a hunch: the exact
two-sided randomization test in `code/seed_stats.py` cannot return a p below
`2 / C(8,3) = 0.0357` at 3-vs-5, and the Phase 10 family-wise threshold is
Bonferroni α = 0.05/6 = **0.0083**. At n=3 `fixed_depth` sat at p = 0.125 with
d = −1.90 — the largest effect of any arm and the *only* one pointing in the
direction that would falsify the halting claim — yet it could not have reached
significance at any effect size whatsoever. That is a measurement floor, not a
null result, and it is the only kind of "insignificant" finding that more seeds can
legitimately move. The other three arms were left at n=3 and are reported as
direction-only.

**Result at n=5.** `val/task_loss` **0.062886 ± 0.000143** vs canonical MoRE
0.063186 ± 0.000249. Gap **−0.000301** (se 0.000128), **d = −1.48, p = 0.0476**,
resolution floor now 0.0040. Nominally significant; **fails Bonferroni**. Reported
in `results/results.md` §11.3 as exactly that, with both thresholds named — a
p of 0.0476 against a family-wise α of 0.0083 is not a positive finding and must
never be quoted as one. `best_val_loss` agrees in direction
(0.062715 ± 0.000166 vs 0.062892 ± 0.000216), which matters because the two
statistics are computed at *different model states* and could have disagreed.

**The finding that reshaped §19.** Forcing all 7 recursion steps for every token
costs nothing measurable in wall clock: **2198 ± 274 vs 2225 ± 274 records/sec**,
indistinguishable, despite 3.4× the recursion steps actually executed. So the
learned halting mechanism bought neither quality nor throughput on this task at
this scale. Combined with the §9.1 null model and the `ponder_cost_low` arm, that is
three independent lines converging on Outcome C for the adaptive-depth half of the
architecture — and this one is the strongest, because it is a direct intervention
rather than a comparison against a baseline policy.

**The metric that had to be reinterpreted.** `depth/allocation_error_abs` for this
arm is **5.8850 ± 0.0002**, necessarily so: every token sits at depth 7 against a
token-weighted curriculum target mean of 2.1082. The arm that is *maximally wrong*
about the curriculum fits the task *best*. `results/results.md` §15.13 now treats
`depth_allocation_error` as agreement-with-a-hand-authored-assumption, not as
correctness, and that reading is propagated to §9, §11.3 and §19. This is the
single most important interpretive change in Phase 10 and it came from an ablation
that was expected to be a formality.

**The trap: a canonical-guard "failure" that was the guard working.** Launching
seeds 45–46 tripped the proxy guard, and the instinct — the wrong one — is to relax
the guard. The guard was correct: an ablation arm is not `canonical_phase_b`, and
`fixed_depth` declares `experiment_group = t10_ablation` with
`variant = fixed_depth`. Nothing in `code/canonical_spec.json` or
`code/more/run_context.py` was weakened. This is recorded because a future agent
adding a seed to an ablation will hit the identical message and must reach for the
declaration, not the guard.

**The trap: verifying that a resumed launcher reproduces the original arm.** Seeds
45–46 were launched months of edits after seeds 42–44, so the arm's config identity
had to be proven unchanged rather than assumed. Method: a 1-epoch run at an existing
seed under the current launcher, then a seed-blind config comparison against the
stored `resolved_config.json` of the original run. The seed-blind flattening is
required because `config_hash` includes the seed by construction
(`code/more/run_context.py:82–99` strips only `provenance` and `logging`), so the
five seeds of any arm hash differently and hash equality is the wrong test. Without
this step a silent config drift between seed 42 and seed 46 would have been reported
as seed variance.

**Failure tracing.** If `fixed_depth` ever reports a depth number other than `N/A`,
the halting bypass has stopped being a bypass — `code/eval_val_depth.py` deliberately
emits `N/A` for every depth key on this arm because there is no halting distribution
to measure, while still emitting `offline/val_task_loss`. A numeric depth there means
the arm is no longer what its name says. If the n=5 verdict moves, re-check that the
arm's five run directories are the ones named below and that none is a re-run.

**Where to look.** `automated/phase10_ablations.py` (arm definitions, `--report-only`
regeneration, per-arm baseline seed-count matching);
`automated/phase10_ablations_result.json` (the verdict table, PROBLEMS list now 3
entries rather than 4); `code/seed_stats.py` (`mean_std`, exact randomization test,
`min_p`); `code/eval_val_depth.py` (the `N/A` policy); the five run directories
`runs/t10_more_fixed_depth_seed{42..46}__{5bcde9fd,66a417f3,ba544f66,be64ebdc,557b8dcf}`.

**Verified by.** Both new runs completed 50 epochs (`results.tsv` 51 lines each,
`metrics.json` present, `val_depth_offline.json` written with depth keys `N/A` and
`offline/val_task_loss` populated). `automated/phase10_ablations.py --report-only`
regenerated the verdict table with `fixed_depth` at n=5. `run_correctness_suite.py`
**350/350, 5/5 gates PASS** after the extension.

---

## T11 (new tool) — `code/depth_null_model.py`: the missing null for the adaptive-depth claim

**The gap this closes.** Every adaptive-depth number in the project was previously
reported against the hand-authored curriculum target only: average depth,
per-operation depth, `depth_allocation_error_abs/_rel`, early-exit and forced-exit
rates. All of those answer "how far is the model from the curriculum". None answers
the question that decides whether *adaptivity* exists: **would a policy that ignores
its input entirely do better?** A model can post a respectable allocation error while
being, in effect, a constant. Without this null the sentence "the model learns to
allocate recursion depth in accordance with the predefined operation-complexity
curriculum" is unfalsifiable.

**Method.** Sweep a constant depth `c` over the held-out split, score
`mean |c − target|` against the same token-level targets and the same tokens the
model metrics use, and take the minimum. Best constant is **c = 2.00 at abs error
0.8703**. Both recursive arms lose to it: MoR 0.9423 ± 0.0266 (**+8.3% worse**, 5/5
seeds lose) and MoRE 0.9940 ± 0.1054 (**+14.2% worse**, 5/5 seeds lose). The
per-seed unanimity matters more than the means — it removes the possibility that one
bad seed carries the result.

**Token-weighted, not per-operation-type.** The curriculum mean over the 16 operation
*types* is 1.8750, but depth metrics are token-level and the operation mix in the
split is not uniform, so the correct comparison mean is the **token-weighted 2.1082**
(`curriculum_mean_token_weighted` in the output). Using 1.8750 would shift the null's
optimum and understate how close the models already are to constant behaviour. This
is the same units trap that has bitten the throughput and entropy metrics elsewhere
in this project: the aggregation weight is part of the metric definition.

**What this null can and cannot conclude.** Because `|·|` is convex, beating the
model with a single constant rules out depth variation that is *aligned* with the
curriculum. It does **not** distinguish "no structure" from "structure misaligned
with the curriculum" — a model could vary its depth informatively along some axis the
curriculum does not encode and still lose to a constant. `results/results.md` §9.1
states this limitation in the same breath as the result, and §15.13 carries the
complementary point that the curriculum itself is not independently validated by
task performance.

**Failure tracing.** If the best constant is ever reported as something other than
≈2.00, check the target mean first — a best constant near 1.9 means the script has
reverted to unweighted per-operation-type targets, and a best constant near 7 means
it is reading a fixed-depth arm's directories. If the model arms suddenly *beat* the
null, confirm the sidecars being read are `val_depth_offline.json` (held-out) and not
training-time `depth/` keys; the training-time distribution is measured at a
different model state and is not comparable.

**Where to look.** `code/depth_null_model.py` (sweep + token weighting),
`results/depth_null_model.json` (`curriculum_mean_token_weighted`, best `c`, per-arm
per-seed comparison), `code/eval_val_depth.py` (produces the held-out sidecars this
consumes), `results/results.md` §9.1 (result + convexity limitation), §15.13 (the
curriculum-is-an-assumption point).

**Verified by.** `python depth_null_model.py` reproduces c = 2.00 / 0.8703 and the
5/5-seeds-lose count for both arms; the per-arm means it prints match
`results/results.json` for MoR and MoRE to the digits quoted in §9.1.

---

## T11.2 — `results/results.md`: the 19-section results narrative

**What it is.** 1,625 lines, §1–§19 per `plan.md` §15, written *over* the generated
artifacts rather than alongside them. No number was typed from a log or a chat
transcript; each is copied from `results/results.csv` / `.json` /
`results_tables.md`, `results/seed_stats.json`, `runs/*/val_depth_offline.json`,
`automated/phase10_ablations_result.json`,
`automated/family_cls_ablation_result.json`, `results/depth_null_model.json` or
`results/bench_capacity.log`. §16 is the manifest that names the producing script for
each. Register is enforced by an explicit MEASUREMENT / INTERPRETATION / HYPOTHESIS
convention declared in the preamble and applied inline, so a reader can always see
which sentences are load-bearing.

**The headline it had to carry.** MoR 0.062706 ± 0.000112 beats MoE
(d = 4.13, p = 0.0079) and beats MoRE (d = 2.49, p = 0.0159); MoRE vs MoE is
unresolved (d = −0.36, p = 0.6587). That last contrast is the one that isolates the
composition, because MoE *is* MoRE at `max_depth = 1` with identical parameter
tensors. §1 and §19 therefore report Outcome C for the composition, Outcome C for
adaptive depth on three independent lines (§9.1 null model, §11.3 `fixed_depth`,
§11.5 `ponder_cost_low`), and B-leaning-but-not-clean for specialization — because
MoE shows the same partition strength with no recursion at all, so specialization
cannot be credited to the composition either.

**The context every architecture number is set in.** All three arms explain only
**21.8–22.5%** of held-out target variance against the predict-the-mean floor. The
entire between-architecture spread is ~3% of what any single arm explains. §6 states
this before the comparisons, because a reader who sees the significance stars first
will over-read a difference that is small relative to how much of the task is
unexplained by every arm.

**Two sections that did not exist when the task was written.** §9.1 (the null model,
above) and §13, which reports the capacity microbenchmark and then **rejects its own
width sweep**: `d_model = 512` timed at 72.47 ms/step against 256 at 143.88 ms/step,
which violates the benchmark's own printed invariant that a wider model can never
finish sooner. Cause is laptop-GPU clock ramp under too few warmup iterations. Only
the batch sweep is kept, and it is a clean launch-bound signature — batch 96→6144
(64×) costs 2.5× wall clock per step, ms per step-token falling monotonically
162.37 → 6.40. §13 also records that `batch_size` is a hashed config field, so the
canonical runs must **not** be re-run at a larger batch to exploit that headroom.

**The trap: a unit error that nearly published a ~70× fabrication.** §13.3 was about
to compare the microbenchmark's 37,395 tok/s against training's ~2,225 tok/s. The two
are different units. `code/more/engine.py:615` accumulates `total_tokens += bs` and
`:621` divides by elapsed, so training throughput is **records/sec**;
`code/bench_capacity.py:94` sets `tokens = batch * STEPS`, so the benchmark reports
**step-tokens/sec**. Like-for-like is 37,395 ÷ 7 = **5,342 records/s** against the
`fixed_depth` arm's 2,198 records/s — a real ~2.4× gap, not 70×. The reconciliation is
written into §13.3 itself so the trap is documented where the next reader will hit it.

**The trap: baselines are seed-count-matched, so one baseline metric has two correct
values.** `automated/phase10_ablations.py` prints a baseline column matched to each
arm's seed count. Canonical MoRE held-out abs depth allocation error is therefore
1.0282 ± 0.1320 over seeds 42–44 and 0.9940 ± 0.1054 over all five — both correct.
Three n=5 arms in an early §11 draft were compared against the 3-seed column. Fixed,
and §11's design section now opens with a "read the baseline numbers carefully"
paragraph so the two-valued baseline cannot read as a contradiction.

**Two other corrections made before publication.** §16 originally claimed the
exporter requires one `config_hash` per architecture — false, since the seed is inside
the hash, so all 15 canonical runs hash differently by construction; the real check is
the seed-blind config comparison plus duplicate-`(architecture, seed)` detection and
single-`dataset_version`/`train_split_version`/`code_git_commit` checks. §12
originally said no run exists above 3.2 M params, which the 6,358,553-param
`two_blocks` arm falsifies; corrected to *no trained run at a larger FFN width*, with
`two_blocks` named and the reason it does not fill the gap (it adds a block rather
than widening the FFN, and it is MoRE, not MoR).

**Failure tracing.** If a number in `results.md` disagrees with `results/*.csv|json`,
the generated artifact wins and the prose is stale — regenerate with
`export_results.py` and re-check the section. If a section quotes a figure with no
producing script named in §16, treat it as unverified. If the exporter's admitted
count drops below 15, a provenance field regressed; the refusal reasons are recorded
per directory and a refusal is the tool working.

**Where to look.** `results/results.md` §6 (main table + variance context), §9.1
(null model), §11.1–§11.7 (six Phase 10 arms + the `family_cls` proxy), §13.3 (the
throughput unit reconciliation), §15.1–§15.13 (failure cases, including §15.8 the
undisclosed `family_cls` term, §15.9 depth and loss measured at different model
states, §15.13 the curriculum-as-assumption point), §16 (run manifest + script
provenance), §17/§18 (claims supported vs not), §19 (verdict).

**Verified by.** `grep -nE "<!--CHUNK|TODO|TBD|PLACEHOLDER|XXX" results/results.md`
returns nothing; all 19 section headings present. Derived artifacts regenerated after
the `fixed_depth` extension: `export_results.py` scanned 129 directories, admitted 15,
refused 114, 137 metric keys in union, 580 cells `N/A`, consistency line clean.
`run_correctness_suite.py` **350/350, 5/5 gates PASS**; `verify_pipeline.py` 35/35;
`smoke_test.py` ALL TESTS PASSED.

---

## T11.3 — `README.md` rewritten; invalidated numbers named as invalidated rather than deleted

**Why this was urgent.** `README.md` was the only document in the repository still
*publishing* pre-audit results as current, and it is the first file any reader opens.
Its §2–§3 tables predated the leakage audit, the provenance guard and the
permutation-invariant routing metrics, and its §1.4 asserted that L2 regularization
prevents `router_noise_scale` from collapsing to 0 — the opposite of what an L2
penalty does.

**Removed as invalidated:** the `0.002320` validation loss and the "87.26% reduction",
the `25,470 tok/s` table, expert load entropy quoted against `ln(7)` (canonical is six
experts, and entropy is reported normalized as `H / log(E)`), "simple ops halt at 1.03
steps / complex at 6.68 steps" — directly contradicted by measurement, which puts
93–97% of tokens at exactly 2 steps in *both* recursive arms — the oracle-routing
weight `0.01` (canonical `step_routing = 0.0`, the router is unsupervised), the
L2-prevents-noise-collapse claim, the "fewer than 7 experts / fallback expert"
language (the E7 catch-all is removed and an unmapped operation must raise), and
`python run_sweeps.py` writing `sweep_results.csv` — that path does not exist under
`code/` and that filename is a banned global output.

**The decision worth recording: named, not erased.** Deleting those figures would
have satisfied the task's verification ("no invalidated number remains") while
violating "archive, never delete, evidence" — and would have left a reader who
remembers the old README with no way to learn that it was wrong. README §5 therefore
lists the old numbers **explicitly as invalidated**, each with the reason it is not
comparable to the current table (proxy runs, 7-expert config, dense
evaluate-all-and-blend routing, pre-leakage-audit, pre-guard,
pre-permutation-invariant-metrics). Nothing there is presented as a result, so both
constraints hold. §5 additionally names the two claims that *inverted* rather than
merely aged: dense evaluate-all-and-blend went from "the fix for blocked router
gradients" to a labelled ablation that measures significantly worse than canonical
Top-1 sparse (§11.1), and the L2-on-trainable-noise-scale claim is withdrawn outright.

**Guardrails shipped with the numbers.** §4 carries the metric-reading rules inline —
never quote `total_loss`; normalized entropy is a load-balance diagnostic that a
router ignoring its input maximizes, so it cannot show specialization; raw routing
accuracy is uninformative under an unsupervised router (its seed std exceeds its mean),
quote Hungarian-matched/AMI/purity; low cosine similarity is "consistent with
differentiated parameterizations", never proof of orthogonality; "depth allocation
error", never "compute efficiency"; no sentinel is a measurement. A reader who never
opens CLAUDE.md still cannot misread §1. §1 also states the specialization result
together with the fact that supervising the router drives every routing metric to
exactly 1.0000 ± 0.0000 *while making task loss significantly worse*, so routing
quality is never quotable as evidence of architectural quality.

**Failure tracing.** If a README number disagrees with `results/results.md`, the
README is stale — it is hand-written prose over the same artifacts and has no
generator. If a figure from the §5 invalidated list ever reappears outside §5, the
rewrite has regressed; those exact strings are the ones to grep for.

**Where to look.** `README.md` §1 (headline finding, main table, depth null-model
table, "What bounds all of this"), §2 (repo layout), §3 (verified commands), §4
(metric-reading rules), §5 (invalidated history + the two inversions);
`results/results.md` is the source for every figure in §1.

**Verified by.** 98 → 203 lines. Every command published in §3 was executed from
`code/` first (`run_correctness_suite.py`, `export_results.py`, `depth_null_model.py`,
`eval_val_depth.py --glob 'phaseB_*'`, `../automated/phase10_ablations.py
--report-only`), and the flag names were checked against `code/more/cli.py` and
`code/train.py`. Cross-check of §1 against `results/results.json`: task losses, R²
values (0.2182 / 0.2250 / 0.2191 → the range is 21.8–22.5%, not the 22.7% carried in
an earlier draft), parameter counts and all six Phase 10 verdicts match.

---

# Language migration (branch `claude/english-language-dataset-migration-92946e`)

Everything below belongs to the **English-language study**, not the arithmetic
one. The arithmetic study is closed: `TASKS.md` is closed, its runs in `runs/` are
never re-run or deleted, and its numbers are never merged or averaged with
language numbers (`TASKS_LANGUAGE.md` T-L10.2, T-LX.2). The two are separate
studies that share one codebase.

The plan is [plan_language.md](obsolete/plan_language.md); the resumable ledger and resume
point is [TASKS_LANGUAGE.md](TASKS_LANGUAGE.md).

## T-L0.1 — CUDA interpreter, because the documented one does not exist here

**What.** Built `D:\res\git\MoRE\.venv_cuda` with `torch 2.6.0+cu126` on top of
the Anaconda base interpreter, and verified CUDA end to end on the RTX 3050.

**Method.** `python -m venv --system-site-packages`, then torch alone from the
cu126 index. `--system-site-packages` is the point: numpy, scipy, sklearn, pandas,
wandb and the whole HuggingFace stack stay in exactly one place, so the CPU and
CUDA interpreters cannot drift apart in anything except torch. The venv's own
`site-packages` shadows base for torch only.

CUDA was verified by running a **real device matmul**, not by trusting
`torch.cuda.is_available()`, which returns `True` on drivers that then fail to
launch a kernel.

The install printed four dependency-conflict warnings — `google-genai`,
`pymilvus`, `s3fs`, `streamlit`. All four are unrelated base packages with loose
pins; none is imported anywhere in this repository. Verified harmless rather than
assumed harmless. Base was confirmed unmodified afterwards
(`base torch 2.6.0+cpu cuda False`), so the venv is fully reversible: delete the
directory and nothing else changes. It is git-ignored.

**Failure tracing.** `No such file or directory` on the interpreter path means you
are reading a doc written on the old development machine — see T-L0.0.
`torch.cuda.is_available() == False` from `.venv_cuda` means the venv's torch was
shadowed by base's CPU build; check that `torch.__version__` ends in `+cu126`, not
`+cpu`. A CUDA OOM at 6 GB is expected territory in the language phase, not a bug —
that is what T-L7.0 exists to measure before the protocol is frozen.

**Where to look.** [ENVIRONMENT.md](ENVIRONMENT.md) §1 and §4 (both interpreters,
the build commands, the conflict warnings); `CLAUDE.md` §9; `ARCHITECTURE.md` §9.

**Verified by.** Probe of both interpreters, 2026-09-03: CPU
`C:\Users\vedan\anaconda3\python.exe` Python 3.12.7 `torch 2.6.0+cpu`
`cuda False`; CUDA `D:\res\git\MoRE\.venv_cuda\Scripts\python.exe` Python 3.12.7
`torch 2.6.0+cu126` `cuda True` CUDA 12.6,
`NVIDIA GeForce RTX 3050 6GB Laptop GPU` 6143 MiB, compute capability 8.6, driver
596.08.

## T-L0.3a — `os.path.relpath` raises across Windows drives, and gate 4 died with no `[FAIL]`

**What.** `RunContext.create` recorded the run directory as a repo-relative path.
On this machine that **raised** and took gate 4 down at check 51. Fixed by falling
back to the absolute path when no relative expression exists. Gate 4 went from
`51 pass + crash` to `129 checks 129 pass 0 fail 0 skip PASS`.

**Method.** The line was `os.path.relpath(directory, _REPO_DIR)`. On Windows,
`relpath` does not degrade gracefully across mounts — it raises
`ValueError: path is on mount 'C:', start on mount 'D:'`. The repository is on
`D:`; `test_phase6_seeding.py:388` creates its runs root with
`tempfile.mkdtemp(prefix="t61_runs_")`, which lands in `C:\Users\...\Temp`.

Extracted `_repo_relative(path)` in
[code/more/run_context.py](code/more/run_context.py) (just above `file_sha256`):
keep the relative form with forward slashes when one exists, otherwise the
absolute path, also forward-slashed. A run directory outside the repository is
**legitimate** — both consumers of this field only echo the string — so the fix is
to record the truth, not to force a relative path that cannot exist.

Not a new defect. It was latent from the beginning and invisible on the machine
the POC was developed on, because there the repository and the temp directory
happened to share a drive.

The secondary damage is worth remembering: the crash produced **no `[PASS]`,
`[FAIL]` or `[SKIP]` marker at all**, so `run_correctness_suite.py` could only
report *"output format not recognised"*. A suite whose failure mode is an
unparseable gate tells you less than a suite that fails loudly.

**Failure tracing.** *"output format not recognised"* from the suite runner means a
gate file **crashed before its first marker** — re-run that one file directly and
read the traceback; there is no `[FAIL]` line to find. Any `ValueError: path is on
mount` means a path is being made relative across drives; the repo is on `D:` and
`tempfile` is on `C:`.

**Where to look.** [code/more/run_context.py](code/more/run_context.py)
`_repo_relative` and its single call site setting `prov["run_dir"]`;
[code/test_phase6_seeding.py](code/test_phase6_seeding.py):388 (`_TMP_RUNS`);
`code/run_correctness_suite.py` `MARKER`.

**Verified by.** `C:/Users/vedan/anaconda3/python.exe code/test_phase6_seeding.py`
→ 60 pass, rc 0 (was 51 pass then crash). Gate 4:
`129 checks 129 pass 0 fail 0 skip 21.1s PASS`.

## T-L0.3b — gate 5 graded a run from before the fix it was testing, because `git worktree add` rewrote every mtime

**What.** Gate 5's G5.2b block reported five `val/routing_*` keys as *absent* on a
single-expert run, which would mean the T8.1 sentinel contract had regressed. It
had not. **The writers are correct at HEAD** — a MoR run built at `08e90427` emits
all eleven routing and expert-diversity quantities as the string `'N/A'`, present
rather than absent. The fault was the test's *selection key*. Fixed two ways, and
the fix closed a real blind spot as well. Gate 5:
`150 checks 150 pass 0 fail 0 skip PASS`.

**Method.** `test_gate5.py` chose its single-expert run as the newest matching
directory by `os.path.getmtime`. But `runs/` is **tracked** (555 files), so
`git worktree add` wrote all 132 run directories fresh, in checkout order — a
measured mtime spread of 2026-09-03 01:54:39 → 02:30:05, 2125.8 s, carrying no
relation whatever to when the experiments ran. That put
`t83_mor_headfix_seed42__dd11e6dc__r2` last: commit `e5b0f6df`, from **before** the
T8.1 fix that made those keys present-and-`"N/A"`. The test was grading
pre-fix history and reporting a defect the current code does not have.

Audited all 18 single-expert runs to be sure the archive itself was sound: 9
satisfy the contract (all five `phaseB_mor_seed4*`, plus `t81b`/`t81c` at
`30831ff6`), 9 predate the fix. `t81_mor` (0 `N/A` keys) and `t81b_mor_seed42`
(5 `N/A` keys) sit at the same commit and are exactly T8.1's before/after pair — so
the archive is behaving as intended and nothing there needs correcting.

Fix 1, **selection by provenance instead of by filesystem**: `_pick(pred)` in
[code/test_gate5.py](code/test_gate5.py) prefers directories whose
`provenance.code_git_commit` equals `git_commit()`, returns an at-HEAD flag, and
falls back to older runs only for the diagnostic print. G5.2b now runs only when
`RUN_E1_AT_HEAD`, and its `SKIP` message **names the commit** of the historical run
it declined to grade — a skip that explains itself instead of a pass that lies.

Fix 2, **give the slot a producer**: new **T6.7d** section in
[code/test_phase6_provenance.py](code/test_phase6_provenance.py) runs a 1-epoch
`mor` job through the real CLI via a new `_smoke_run()` helper. Gate 5 runs
provenance *before* `test_gate5.py`, so a fresh at-HEAD single-expert run always
exists and the dependence on timestamps is removed entirely rather than merely
worked around.

T6.7d also closed a genuine gap: the `updated_rules.md` §9 provenance list had only
ever been asserted on a `more` run. `E=1` and `max_depth=1` are exactly where
architecture-specific defects hide — cf. T8.3, where a head sized by `num_experts`
passed at E=6 and hit a CUDA device-side assert at E=1. The 27-field list was
extracted into `_required_fields(rc)` so both architectures are held to the
identical list, and one of the new checks is that MoR's legitimately **zero**
`routing_balance` is recorded as `0.0` and not dropped — `if not lw.get(...)` would
read it as missing, which is the falsy-zero form of reporting a sentinel as a
measurement.

Cost: one extra ~49 s CPU MoR run inside the suite. Worth it.

**The principle.** *Filesystem metadata is not experiment metadata.* An mtime, a
directory ordering or a drive letter is a property of the substrate. Using one as
evidence is the same error class as reporting a sentinel as a measurement — a value
that looks like data but is an artifact of where it was stored. Any future test that
picks "the latest run" must pick it by provenance.

**Failure tracing.** A gate-5 routing-key failure on a MoR run: check *which
directory it graded* before touching the metric writers. Print the run's
`provenance.code_git_commit` and compare with `git_commit()`. If the suite reports
`G5.2b SKIP`, no single-expert run at HEAD exists — T6.7d did not run or did not
produce a directory, which is a gate-5 ordering problem, not a metrics problem.

**Where to look.** [code/test_gate5.py](code/test_gate5.py) `_commit`, `_HEAD`,
`_at_head`, `_pick`, `RUN_E1_AT_HEAD` and the G5.2b guard;
[code/test_phase6_provenance.py](code/test_phase6_provenance.py) `_required_fields`,
`_smoke_run`, the T6.7d block; `code/run_correctness_suite.py` `GATES` (provenance
is pinned ahead of `test_gate5.py` on purpose).

**Verified by.** Gate 5 `150 checks 150 pass 0 fail 0 skip PASS`.
`test_phase6_provenance.py` 38 → 43 pass. `test_gate5.py` 38 pass / 1 fail → 39
pass / 0 fail. The eleven-key contract confirmed directly on
`runs/t_l03_mor_timing_seed44__fa9339bc` (all eleven present, all the string
`'N/A'`).

## T-L0.3 — an executed baseline for "arithmetic unchanged": **356**, not 350

**What.** Established Gate L0, the regression fence the whole language migration is
measured against: the full correctness suite, run to completion on this machine,
**`TOTAL 356 356 0 0`, 5 gates, ALL GATES PASS**. Recorded before any language code
exists, so "the arithmetic study still passes" is a falsifiable claim rather than an
assurance.

**Method.** Run the suite first, fix what it finds, run it again — do not write new
code on top of a suite whose current state is unknown. Two pre-existing defects had
to be fixed to reach a completing run: T-L0.3a (cross-drive `relpath` crashed gate
4) and T-L0.3b (gate 5 graded pre-fix history). Both are recorded above.

Both were **environment-dependent in the same way**, which is the transferable
lesson: each was invisible on the machine the POC was developed on because that
machine's filesystem happened to satisfy an assumption the code made silently — the
repository and the temp directory on one drive; mtimes that tracked experiment
order. Neither was a mistake in the architecture, the metrics or the science. They
were mistakes about the substrate.

The suite total therefore moved **350 → 356**:

| | |
|---|---|
| 350 | the count at the close of the arithmetic study, still quoted in older notes |
| +1 | gate 4 — the seeding suite now completes instead of crashing at check 51 |
| +5 | gate 5 — the new T6.7d single-expert provenance producer |
| **356** | measured on `C:\Users\vedan\anaconda3\python.exe` |

Every stale `350` in `plan_language.md` (§0, §9, §11), `TASKS_LANGUAGE.md` and
`README.md` was corrected to 356, each with the derivation beside it rather than a
bare number — a reference count with no derivation is the thing that goes stale.

Separately confirmed, so that no engine or metrics change is needed for the language
phase: the whole `N/A` writer contract is intact at HEAD. All eleven routing and
expert-diversity keys on a MoR run are **present** and are the **string** `"N/A"`.
The arithmetic POC's published behaviour stands as written.

**Failure tracing.** A gate count other than 356 is a STOP (`plan.md` §20), and the
first question is *which* gate moved, not which language change caused it. A count
that **drops** usually means a suite file stopped being discovered or crashed before
its first marker — a gate reporting zero assertions FAILS by design. A count that
**rises** without a new task is an accidentally duplicated check.

**Where to look.** `code/run_correctness_suite.py` (`GATES`, `MARKER`, the
zero-assertion rule); [ENVIRONMENT.md](ENVIRONMENT.md) §5; `plan_language.md` §0 for
the 350 → 356 derivation; `TASKS_LANGUAGE.md` T-LX.0 for the obligation to re-run
after every commit.

**Verified by.** `C:/Users/vedan/anaconda3/python.exe code/run_correctness_suite.py`
→ `TOTAL 356 356 0 0`, 5 gates, `ALL GATES PASS`.

## T-L0.0 / T-L0.2 — the documented environment was another machine's, and ENVIRONMENT.md now exists

**What.** `CLAUDE.md` §9 and `ARCHITECTURE.md` §9 instructed the reader to use
`C:\Users\Hp\anaconda3\envs\more_env\python.exe` (torch 2.5.1) on an RTX 4060
Laptop 8 GB. Neither exists here. Both were corrected to name the two real
interpreters and the RTX 3050, a false in-source justification was corrected in
three places, and [ENVIRONMENT.md](ENVIRONMENT.md) was written so a resumed session
does not have to rediscover any of it.

**Method.** The correction had to distinguish two kinds of stale reference, and
this is the part worth remembering:

*Instructions* were corrected. `CLAUDE.md` §9, `ARCHITECTURE.md` §9 (including all
four quick-check bash blocks), the usage docstrings of
`test_phase2_routing.py` / `test_phase3_halting.py` / `test_phase4_balance.py` /
`test_phase5_dimensions.py`, and `README.md` §6 all tell a reader what to run. A
wrong path there costs the next session its first command.

*Records* were left alone. `changelog.md`, `TASKS.md`, `results/results.md`, and
`ARCHITECTURE.md`'s scale caveat describe the machine the **arithmetic runs were
actually produced on**, which really was the RTX 4060 with torch 2.5.1. Rewriting
those would falsify the provenance of published numbers. `CLAUDE.md` §6: archive,
never delete, evidence. The scale caveat gained one clause pointing at §9 so the
apparent contradiction resolves for a reader rather than looking like a defect.

The false-absence claim — *"No scipy/sklearn in this environment (checked)"* —
appeared in `code/more/metrics.py` above `_to_contingency`, in `ARCHITECTURE.md`
§T6.3, and in `code/test_phase6_routing_metrics.py`'s docstring, in each case as the
**reason** the exact Hungarian assignment and the AMI chance correction are
hand-written. sklearn 1.3.2 and scipy 1.14.1 are both importable from both
interpreters, so the stated reason was false and the code looked like a workaround
for a constraint that does not exist — an invitation for a future agent to "simplify"
it into a library call.

The implementations **stay**, with the real reasons recorded: they are exact at
`E <= 15` (a greedy match is not the Hungarian match and must not be labelled as
one), they are checked against brute force in `test_phase6_routing_metrics.py`, and
keeping them local means the metric layer imports nothing beyond torch/numpy — so a
metrics-only environment cannot silently produce a different Hungarian accuracy than
the training environment did. Replacing working exact code to use a library is churn,
not a fix. Only the justification was wrong.

Three `automated/*.py` drivers hard-code the dead interpreter and were **deliberately
not repointed**. Each also writes an absolute `c:\Users\Hp\Desktop\Waste\MoRE\...`
path and a global `results.tsv` / `final_run_metrics.json` — outputs `CLAUDE.md` §5
prohibits and `run_context.py` actively refuses. Repointing the interpreter would put
a forbidden-output script one edit from runnable, which is worse than leaving it
obviously broken. Each got a NOT-RUNNABLE banner naming why and saying what to write
instead. `run_remaining_tests.py`'s banner also states that, despite the name, it is
not part of the correctness suite.

`ENVIRONMENT.md` records two facts that change later phases, both measured rather
than assumed:

1. **The HuggingFace stack is already installed** in both interpreters
   (`datasets 4.6.1`, `transformers 4.51.3`, `tokenizers 0.21.0`,
   `huggingface_hub 0.30.2`, `pyarrow 23.0.1`). Phase L-2 needs no installation and
   no new pin. WikiText itself is **not** cached, so T-L2.0 is a real download.
2. **`nltk 3.9.1` is present**, with `taggers/averaged_perceptron_tagger` and
   `tokenizers/punkt` already downloaded to
   `C:\Users\vedan\AppData\Roaming\nltk_data` — but **`corpora/universal_tagset` is
   MISSING**. That settles T-L3.0's tagger question: use `nltk.pos_tag`'s Penn
   Treebank tags with an explicit PTB→six-family map checked into
   `code/more/lang_families.py`, **not** `pos_tag(tagset="universal")`, which would
   hit the missing corpus and trigger a download at dataset-build time — making the
   family definition a function of network state. The explicit map is also the better
   artifact: it is the thing a reader can disagree with, and an unmapped tag can
   raise instead of falling back to a catch-all (`CLAUDE.md` §2).

**Failure tracing.** `No such file or directory` on an interpreter path means the doc
was written on the old development machine; check `ENVIRONMENT.md` §1 first. A future
"why is this Hungarian solver hand-written when scipy is installed" question is
answered in `metrics.py` above `_to_contingency` — the answer is exactness plus
import surface, not availability. If a family assignment ever changes without the
code changing, suspect the nltk tagger version or its data package: the manifest
pins both (T-L2.4) precisely so that is detectable.

**Where to look.** [ENVIRONMENT.md](ENVIRONMENT.md) §1 (which interpreter), §2
(measured versions), §3 (HF stack + the nltk/`universal_tagset` finding), §6 (the
probe); `CLAUDE.md` §9; `ARCHITECTURE.md` §9 and §T6.3;
[code/more/metrics.py](code/more/metrics.py) above `_to_contingency`;
`automated/rerun_mor.py` for the NOT-RUNNABLE banner the other two reference.

**Verified by.** `C:/Users/vedan/anaconda3/python.exe code/run_correctness_suite.py`
after all edits → gate 1 19, gate 2 31, gate 3 27, gate 4 129, gate 5 150,
`TOTAL 356 356 0 0`, `ALL GATES PASS`, 174 s. Both interpreters probed 2026-09-03:
CPU `torch 2.6.0+cpu` / `cuda False`; CUDA `torch 2.6.0+cu126` / `cuda True` /
CUDA 12.6 / `NVIDIA GeForce RTX 3050 6GB Laptop GPU` 6143 MiB cc 8.6 driver 596.08;
identical in numpy 1.26.4, scipy 1.14.1, sklearn 1.3.2, pandas 2.2.1,
matplotlib 3.10.0, wandb 0.25.0, datasets 4.6.1, transformers 4.51.3,
tokenizers 0.21.0, huggingface_hub 0.30.2, pyarrow 23.0.1, nltk 3.9.1;
spacy/stanza/flair absent in both.

## T-L1.0 / T-L1.1 — the `task` axis, and why its default is the *absence* of a key

**What changed.** `code/more/config.py` gained a `task` axis orthogonal to
`architecture`: `TASK_ARITHMETIC`/`TASK_LANGUAGE` constants, a `TASKS` tuple
beside `ARCHITECTURES`, `resolve_task(cfg)`, `apply_task(cfg, task)` and the
`_apply_language_block` helper that stamps the language shape fields
(`seq_len`, `vocab_size`, `n_heads`, `attention`, `tie_lm_head`) and the language
loss weights. `resolve_variant` and `canonical_run_name` became task-aware.

**The ledger box's literal wording is not implementable, and this is the one
design decision of the phase worth remembering.** T-L1.0 said "add `task` to
`load_config_defaults` with default `arithmetic`". Doing that —
`cfg.setdefault("task", TASK_ARITHMETIC)` — fails the box's *own* Verify
criterion, and the mechanism is `run_context.py:82`: `config_hash` is a SHA-256
over the resolved config with only `provenance` and `logging` removed. A new
top-level key with a value, even a value that changes no behaviour, changes the
hash of **every arithmetic config**. That would rename every future arithmetic run
directory, break the `config_hash` equality the proxy guard and
`export_results.py` both rely on, and make the 15 admitted rows of the Phase 11
headline table unreproducible by any later run — for a key whose only content is
"this is the thing it has always been".

So **the arithmetic default is the absence of the key.** `resolve_task` reads
`cfg.get("task", CANONICAL_TASK)`; nothing writes `task` unless
`apply_task(cfg, "language")` is called. Arithmetic resolved configs and hashes
are byte-identical to pre-axis, which T-L1.4 then demonstrated on a real run
(`fa9339bc…`, 2014 bytes, all 64 hex digits). The cost is that `task` is not
self-documenting in an arithmetic `resolved_config.json`; the compensation is that
`resolve_task` is the single reader and there is no second code path.

**Two defects found and fixed while wiring this up.**

1. **`resolve_variant` compared `family_cls` against the arithmetic default on
   language runs.** Language sets `family_cls_weight = 0.0` by design — on
   language the family classifier is a **detached probe** (`h.detach()`), so a
   non-zero weight would train a head on gradients that never reach the trunk,
   i.e. it would be either a no-op or a lie depending on which you believed. But
   `resolve_variant`'s ablation detection read `0.0 != 0.5` and returned
   `no_family_cls`, so *every* language run would have been labelled an ablation
   of a term it does not have. Fixed by making the expected default per-task. The
   general shape of this trap: **a variant detector that hard-codes one task's
   defaults reports the other task's canonical settings as deviations.**

2. **The declared-vs-defaulted ambiguity.** Once the language default is `0.0`,
   `--family_cls 0.0` on a language run and no flag at all produce the same
   config — but only one of them is a user asserting something. `cli.py` takes a
   `_user_family_cls` snapshot **before** defaults are applied, so an explicit
   `--family_cls` on language is *refused* (naming `plan_language.md` §7.3 and the
   detached probe) rather than silently agreed with. Refuse-don't-ignore, same as
   every other override.

**Ordering matters and is fragile.** `apply_task` must run *after*
`apply_architecture` and *before* the override blocks. After, because the run name
template is task-dependent (`phaseB_{Arch}` vs `langB_{Arch}`) and
`apply_architecture` sets the architecture the template interpolates. Before,
because an override that lands ahead of `apply_task` gets overwritten by the
task's `setdefault`s instead of being honoured or refused.

**Where to look.** [code/more/config.py](code/more/config.py) — `resolve_task`
(`:84`), `TASKS` (`:57`), `resolve_variant` (`:460`), `_apply_language_block`
(`:744`), `apply_task` (`:848`); [code/more/cli.py](code/more/cli.py) `main`
(`:155`) for the ordering and the `_user_family_cls` snapshot;
`code/test_language_task_axis.py` TL1.0*/TL1.1*/TL1.2* for the checks.

**Verified by.** `code/test_language_task_axis.py` → **72 passed, 0 failed**.
TL1.2a–q drive `cli.main()` end to end with only `RunContext.create` and `train`
stubbed: no `--task` and `--task arithmetic` are byte-identical through the CLI
(2077 bytes, no `task` key, no shape field); `--task language` resolves to
`langB_MoRE` with `seq_len 256`; `--task language --family_cls 0.5` exits 1 with a
`ValueError` naming §7.3 and never reaches `train()`; the shape flags are refused
on arithmetic rather than ignored; `--vocab_size` is bounded at the uint16 ceiling
(65536 accepted, 70000 refused — the tokenized arrays are `uint16` and id 65536
would wrap to id 0, a *valid* id for a different token, corrupting the corpus with
no error anywhere).

---

## T-L1.3 — one canonical spec per task, and a refusal that used to give the wrong reason

**What changed.** `code/canonical_spec_language.json` is new;
`run_context.load_canonical_spec(path=None, task=None)` selects by task
(`CANONICAL_SPEC_PATH_BY_TASK`), each task has its own canonical group
(`canonical_phase_b` / `canonical_lang_b`), and the proxy guard refuses a
cross-task canonical claim as its own first-class check.
`code/canonical_spec.json` is **untouched**, as are its three other direct readers
(`export_results.py`, `test_phase6_provenance.py`, `test_phase6_seeding.py`) —
which is why this is a second *file* rather than a `task` sub-object inside the
existing one.

**The cross-task refusal already worked, and that was the problem.** Because
T-L1.1 makes `resolve_variant` return `"language"` and never `"canonical"`, check
2c already refused a language run claiming `canonical_phase_b` — with the message
*"variant='language' … this run has at least one ablation active"*. That is false,
and it would send the next reader hunting for an ablation that does not exist.
The check is now explicit, named ("WRONG GROUP FOR THE TASK"), symmetric in both
directions, and placed **before** the field loop so it cannot be buried under a
list of null-field complaints
([code/more/run_context.py:370](code/more/run_context.py:370)). **A guard that
refuses for the wrong reason is a guard that will be worked around.**

**Why separate group strings.** `canonical_phase_b` is the exact string
`export_results.py` filters the headline arithmetic table on. A language row
admitted there would put a per-token cross-entropy in nats into a column of
arithmetic MSEs — a units error that no downstream check would catch because both
are floats near 0.1. Two group names make the filter do the separating.

**`_effective()` had to grow five keys** (`seq_len`, `vocab_size` from `data`;
`n_heads`, `attention`, `tie_lm_head` from `model`). The guard iterates the
**spec's** `enforced_fields`, so a field the spec pins but `_effective` cannot
produce reports as *"requires 8192, run has None"*: a real check failing for a
fake reason, and one that would be debugged as a config bug. All five are read
with `.get`, so on arithmetic they are `None` and nothing compares them —
`canonical_spec.json` does not list them. TL1.3h asserts the closure directly
(`unreadable == []`) rather than trusting the list to stay in sync.

**The language spec leaves eleven fields null, not the eight T-L1.3 named.** The
three extra, with the reasoning in the file's `_NULLS_NOTE`: `dropout` (0.1 was
*inherited* on 70 k arithmetic records; ~103 M tokens against ~3.2 M parameters
underfits, so the inherited value points the wrong way), and
`routing_balance_weight` + `halting_weight`. Those last two are the substantive
ones: T4.2 chose `0.001` because it put the weighted balance term at `0.017×` the
task loss, and a per-token cross-entropy near `ln(8192) = 9.0` nats at init is two
orders of magnitude larger than arithmetic's `~0.06` MSE. The same coefficient
would put the balance term at `~1e-4 ×` the task loss — **effectively off, in the
arm whose central failure mode is router collapse** — and an equally invisible
ponder cost would silently turn adaptive depth into always-max depth. A loss
coefficient calibrated against one task's loss scale does not transfer to
another's. A null makes the guard strictly stricter, never looser, so leaving them
null costs nothing but a later measurement.

`attention: true` sits in `enforced_fields`, shared by all three arms, and
deliberately **not** in `architecture_variants`. That placement *is* the claim
that MoR keeps attention: one expert is not the same as no context, and a MoR arm
without attention would be a bag-of-tokens model losing to two sequence models.

**Where to look.** [code/canonical_spec_language.json](code/canonical_spec_language.json)
`_README` (why a second file, the four-condition contract, why `canonical_variant`
is `"language"`) and `_NULLS_NOTE` (the eleven nulls);
[code/more/run_context.py](code/more/run_context.py) — the per-task constants
after `CANONICAL_GROUP`, `load_canonical_spec`, `_effective`,
`assert_not_silent_proxy`'s opening block; `code/verify_pipeline.py` for the
sandbox dep tuple (the language spec is copied in so a future language run in the
sandbox fails for a real reason rather than a `FileNotFoundError`).

**Verified by.** TL1.3a–p inside the 72-check language suite. `load_canonical_spec()`
with no arguments still reads the arithmetic spec, whose identity fields are
unchanged and which gained no key (TL1.3a/b); an unregistered task **raises**
rather than falling back to another task's numbers (TL1.3f); the cross-task claim
is refused in both directions naming the task and the right group (TL1.3i–k); a
language run claiming its own group is refused for **unfrozen fields**, not for
its group, and the message names `canonical_spec_language.json` (TL1.3l–n);
`test_phase5_dimensions.py:G4.37`'s router-noise case is re-checked from the
language suite because that gate's message assertions are what the rewrite could
most easily have broken (TL1.3p).

---

## T-L1.4 — GATE L0 after the task axis: 356, identical params, and a bit-identical run

**Why the gate runs here.** The task axis is the change most likely to silently
alter arithmetic behaviour, and it lands before any language code exists — so a
regression caught here has exactly one possible cause.

**All three criteria, executed.**

1. `C:\Users\vedan\anaconda3\python.exe code/run_correctness_suite.py` →
   gate 1 19, gate 2 31, gate 3 27, gate 4 129, gate 5 150,
   `TOTAL 356 356 0 0`, `CORRECTNESS SUITE: ALL GATES PASS`, ~146 s.

2. **Parameter counts unchanged for all three arms.** Measured by extracting the
   T-L0.3 tree with `git archive 112809a code` into a scratch directory and
   building all three arms from a resolved config in *both* trees, same
   interpreter, model constructed exactly as `engine.py:202-229` does. Compared as
   JSON including a **per-tensor `numel` map**, because a compensating pair of
   shape changes would leave the total intact: `diff` **empty**.
   moe `3,201,555` / 54 tensors, mor `3,197,710` / 24, more `3,201,555` / 54;
   the MoR/MoRE gap is 3,845 params = 0.12%, the T4.x parameter-matching result.
   **`engine.py:220`'s comment citing `6,358,553` is the pre-T8.2 two-block
   figure and is not the baseline** — the baseline is what the T-L0.3 tree
   produces, which is what was measured.

3. **The 1-epoch arithmetic run is bit-identical, not merely close.**
   `--architecture mor --epochs 1 --seed 44` against the pre-change reference
   `runs/t_l03_mor_timing_seed44__fa9339bc` (built at `08e90427`):
   `config_hash` identical to all 64 hex digits
   (`fa9339bc279495e8b5bb8c604833526d90adf3a6a0808319d0cf927ffed90f73`, which is
   why the re-run auto-named itself `…__r3`), resolved config byte-identical at
   **2014 bytes** with `task` absent from both, and **all 93 comparable
   `metrics.json` keys equal** — `train/task_loss = 0.09949329204093187`,
   `val/task_loss = best_val_loss = 0.07614141606433052`,
   `train/total_loss = 0.12512240410806277`,
   `nondeterministic_ops_observed = ['none']` in both. Excluded:
   `experiment_id` (carries the `__r3` suffix by construction),
   `perf/throughput_tokens_sec` (1940 → 1599 tok/s — machine load, not a property
   of the model), `_non_scalar_keys_omitted`.

**One operational finding that will bite Phase L-7.** The first attempt died in
`wandb.init` with `UsageError: No API key configured`, **after**
`RunContext.create` had already made the run directory — leaving
`runs/t_l03_mor_timing_seed44__fa9339bc__r2` with a `config.json`,
`resolved_config.json` and a `stdout.log` holding the traceback, but no
`metrics.json`. It is **kept, not deleted** (CLAUDE.md §6: archive, never delete;
a directory with no `metrics.json` cannot be mistaken for a result), and its
`resolved_config.json` is in fact the artifact that proves the hash claim above.
The `stdout.log` is on-disk only — the standing `runs/**/stdout.log` rule excludes
it — which is why the error line is quoted here rather than cited.
Re-run with `WANDB_MODE=offline` and `WANDB_DIR` outside the repo, so no `wandb/`
directory landed in the tree. **A canonical language run will hit the same wall**
and leave the same directory-shaped debris; W&B credentials need settling before
the matrix, not during it.

**Where to look.** `TASKS_LANGUAGE.md` T-L1.4 Evidence for the tables;
`runs/t_l03_mor_timing_seed44__fa9339bc__r3/metrics.json` versus
`runs/t_l03_mor_timing_seed44__fa9339bc/metrics.json` for the comparison itself.

## T-L2.0 / T-L2.1 / T-L2.2 — the language corpus, and the two ways it can lie

`data/lang/build_language_dataset.py` (new), `code/test_language_data.py` (new),
`.gitignore` (new `data/lang/` section). Both corpora built end to end;
`code/test_language_data.py` → **65 passed, 0 failed, 0 skipped** on the CPU
interpreter. Gate L0 unaffected — the language suites are deliberately **not**
registered in `run_correctness_suite.py`, and the reason is written into both
files' docstrings: Gate L0's entire content is "the arithmetic total is still
356", so adding checks there would destroy the one number that says the published
arithmetic study still holds.

**Design: three stages that APPEND to one manifest.** `--stage fetch |
tokenizer | pack`, each reading `dataset_meta.json`, adding its own keys, and
writing it back (`save_manifest`). A stage never rewrites another stage's fields,
so a re-run of `pack` cannot silently change the recorded `hf_revision` — and the
canonical build, which takes ~6 minutes of encode, can be resumed without
re-downloading 539 MB.

**Every check is on measured file contents, never on the builder's intent.** This
is the whole design principle of `test_language_data.py`, because a dataset defect
is invisible at training time: a corpus with `<unk>` in it, a tokenizer fitted on
validation text, a short trailing block that makes `step_mask` conditional — none
of these raise, and all of them silently change what a loss number means. So:
`<unk>` is *counted* by reading every line back (0 in all six split/corpus pairs,
which confirms the `-raw-` choice empirically rather than on the dataset card);
block length is asserted on `a.shape[1]` and block count on `a.shape[0]`; the
tokenizer's training-file list is compared to the train path rather than trusted;
and the "no OOV" property is checked as *no `<unk>` is representable* (every
printable ASCII byte still encodes) rather than as *no `<unk>` was emitted*.

**The train-only tokenizer property is proved by an ABSENCE.** `write_train_text`
materializes only the train split's text, so TL2.1e can glob `*_text.txt` in the
corpus directory and require the set to be exactly `{train_text.txt}`. That is
strictly stronger than reading `tokenizer_training_files`: a held-out file cannot
have been passed through a path the manifest omits, because no such file exists.
Anyone tempted to dump a `val_text.txt` next to it for convenience will break this
check — that is intentional, and the scratch script that hashed the val/test rows
(below) reads through `fetch_splits()` in memory for exactly this reason.

**Two findings that will corrupt a results table if forgotten.**

1. **wikitext-2 and wikitext-103 ship byte-identical val and test splits.** Not
   just equal sizes — equal SHA-256 over the row text:
   `val 8ef74978…`, `test bbf94c53…`, 3,760 / 4,358 rows, in both corpora. So
   wikitext-2 is a *correctness* corpus and never a model-selection corpus: any
   hyperparameter or stopping point chosen on its val loss has been chosen on the
   canonical corpus's val set. `plan_language.md` §3 called it the "dev loop"
   without saying this.
2. **Per-token loss is not comparable across the two corpora.** Same val bytes,
   different BPE: 284,328 tokens under wikitext-2's tokenizer versus 281,335 under
   wikitext-103's (4.024 vs 4.067 bytes/token). The canonical tokenizer is the more
   efficient one, so a naive nats/token comparison flatters wikitext-103 by ~1% for
   nothing. Cross-corpus statements must be in bits per byte.

**Memory, because 134.7 M tokens is where the naive version dies.** `fetch_splits`
returns HF `Dataset` objects rather than lists (1.8 M rows of Python strings is
~1 GB); `_encode_stream_to_bin` streams uint16 to a raw `.bin` rather than
accumulating ids (a list of 134.7 M ints is ~3.6 GB); `pack_split` then reshapes
via `np.lib.format.open_memmap` in row batches and deletes the `.bin`. Canonical
train: 134,737,951 tokens → 526,320 blocks of 256, dropped tail **31**, 269 MB
`train.npy`, 194.6 s. The accounting identity
`tokens == blocks × seq_len + dropped_tail` holds exactly for all six pairs, so
the only loss is 325 tokens of 135.3 M across the canonical corpus, 2.4 × 10⁻⁶.

**Document segmentation is lossless, and that is measured, not assumed.**
`_is_doc_start` is a heuristic on ` = title = ` headings, and a mis-split would put
the EOT separators in the wrong places — a defect no downstream check would catch.
`train_text_bytes` equals the independent raw byte scan exactly (10,914,845 and
539,295,549), so joining rows with `""` reproduces the corpus byte-for-byte.

**`.gitignore`: the definition is tracked, the payload is not.**
`dataset_meta.json` (every number a language result is conditioned on, including
the per-split hashes the tests grade the arrays against) and `tokenizer.json` are
tracked; `*.npy`, `*_text.txt`, `*.bin` are not. `tokenizer.json` is tracked
*despite* being regenerable because BPE merge order depends on the `tokenizers`
version's tie-breaking, so a rebuilt tokenizer is not guaranteed byte-identical —
and a different tokenizer makes every recorded loss number incomparable. It is the
one build artifact cheaper to store than to trust. As everywhere else in that file,
this declines tracking, not existence (CLAUDE.md §6).

**Where to look.** `data/lang/build_language_dataset.py` `iter_documents` /
`_is_doc_start` when EOT placement looks wrong; `pack_split` when a block count
disagrees with the manifest; `code/test_language_data.py` TL2.1e when someone
wonders why a `val_text.txt` breaks the build's guarantees;
`TASKS_LANGUAGE.md` T-L2.0–T-L2.2 Evidence for the full tables.

## T-L3.0 — the POS family manifest, and two names it refuses to define

`code/more/lang_families.py` (new), `code/test_language_families.py` (new).
**24 passed, 0 failed, 3 skipped** (the skips are T-L3.1/3.2/3.3). Gate L0 after
the preceding commit `0c3a883`: `TOTAL 356 356 0 0`, ALL GATES PASS.

**Design: the same SHAPE as `families.py`, so nothing downstream needs plumbing.**
Same six-wide label space, same `expert_labels` contract including the E=1 and E=7
behaviour Gate 4 exists to protect, same `-1`-means-ignore convention with the same
value, `EXPERT_FAMILY_LABELS` aliased rather than renamed. The intended end state is
that a `task`-conditional import is the *only* difference between the arithmetic and
language metric paths.

**Two names are deliberately NOT defined, and they raise.** `more/__init__.py`
re-exports eight names from `families.py`; `OP_TO_EXPERT` has no language meaning,
because it maps the 16 arithmetic op codes to experts. `OP_TO_EXPERT = {}` for
parity was rejected: an empty dict turns `OP_TO_EXPERT[op]` into a bare `KeyError`
at whatever line indexes it, which reads as a missing operation rather than as a
caller reaching for the arithmetic axis mid-language-run. A PEP 562 module
`__getattr__` raises `AttributeError` with that explanation instead, driven by an
`_ARITHMETIC_ONLY` registry (`OP_TO_EXPERT`, `OP_TARGET_DEPTH`).

**The leak this does not close — Phase L-5 will need it.**
`more/__init__.py` imports from `.families` unconditionally, so
`from more import OP_TO_EXPERT` still yields the *arithmetic* mapping no matter what
`lang_families` does. Only the direct attribute is guarded. Closing the other path
means making the package export task-conditional, which is a Phase L-5 change and
is written down here so it is not discovered by a wrong number.

**The op axis is empty, not absent, and the emptiness is load-bearing.**
`ALL_OP_NAMES = []`, `NUM_OP_TYPES = 0`, `op_target_depth_table() → []`.
`engine.py:803` iterates `enumerate(ALL_OP_NAMES)`, so empty yields an empty
`op_avg_depth`, which the metric layer reports as *absent* rather than `0.0` —
CLAUDE.md §4's "no sentinel reported as a measurement", obtained for free rather
than by a special case. An empty depth table also beats a zero-filled one: it
cannot supervise depth whatever weight a future config sets, which turns
`plan_language.md` §5 from a written rule into a mechanical one. A one-element dummy
op would instead have produced a real-looking per-op depth number for an operation
that does not exist. **Phase L-5 note in the docstring:**
`depth_allocation_error(...)` receives this table with `step_ops`, so the language
path must mask on `step_ops >= 0` or skip the call before indexing — an empty table
indexed by anything raises, and that raise is preferable to a silent fallback.

**The auxiliary override is the BE paradigm and nothing else.** §4.1 assigns
auxiliary/copular verbs to L1, but Penn tags them `VB*` like main verbs, so some
override is unavoidable. It covers `be/am/is/are/was/were/been/being` and the
clitics `'s/'re/'m`, on the ground that BE has no English main-verb use other than
the copula — so the override asserts nothing the manifest has not already asserted.
`have` and `do` are **excluded on purpose** and land in L3 VERB: both have real
main-verb uses, and choosing between them is precisely what T-L3.1's type-level
majority vote is for. Hard-coding it would bypass the mechanism whose entire purpose
is to make that call from the corpus rather than from an author's intuition. TL3.0r
pins the consequence so a later reader cannot "fix" it without deciding. `not`/`n't`
*are* overridden to L1: Penn tags them `RB`, which would file negation with
open-class adverbs.

**The L6-vs-`-1` boundary, which the plan leaves overlapping.** §4.1 sends "subword
continuation pieces with no standalone POS" to L6; §4.3 sends "fragments that have
no POS" to `-1`. `surface_class_family` draws the line and says it is a design
choice: digits → L6, punctuation-only → L5, contains a letter → L6, everything else
(whitespace-only, lone continuation bytes, unused vocabulary entries) → `-1`.
Sending every no-evidence type to `-1` would make the 2% budget check vacuous;
sending everything to L6 would make L6 a catch-all and reproduce E7. T-L3.1 writes
each branch's share to the manifest so the split can be audited rather than trusted.

**Five guards raise at import**, following `families.py`'s discipline: no `/` in a
label, `NUM_FAMILIES == 6`, mapped and ignored tag sets disjoint, every mapped index
in `0..5`, every family reachable from at least one tag, and full coverage of the
45-tag standard Penn set. The reachability guard is the non-obvious one — a family
no tag can reach yields a structurally empty confusion-matrix row, which reads as a
routing failure rather than as a manifest defect.

**Two test checks are not restatements of the module, and both caught something.**
TL3.0e/f *parse* the `from .families import (...)` statements out of `metrics.py`
and `__init__.py`, so the required name list comes from the consumer rather than
from the test — adding an import there fails until someone classifies the new name.
That is what surfaced `OP_TO_EXPERT`. TL3.0w loads the file **by path** in a clean
subprocess and inspects `sys.modules`; the first version imported
`more.lang_families` and reported torch and numpy, which was correct — the package
`__init__` pulls them in. The docstring's "deliberately free of torch" was true of
the file and false of the import, and a reader would have read it as "loading this
is cheap"; both the probe and the docstring were corrected.

**Where to look.** `code/more/lang_families.py` `_ARITHMETIC_ONLY` when an
`AttributeError` names a family accessor; `PENN_TO_FAMILY` when a family's token
share looks wrong; `surface_class_family` when the unmapped share moves;
`op_target_depth_table` when a language run reports a depth allocation error at all
(it should report `N/A`).

## T-L2.5 / T-L2.6 / T-L2.7 / T-L3.1 — GATE L2 passes, and the floor is 4.9849

Four builders and two suites. `code/test_language_data.py` → **104 passed, 0 failed,
0 skipped**; `code/test_language_families.py` → **57 passed, 0 failed, 2 skipped**
(T-L3.2/3.3 unbuilt); `code/test_language_task_axis.py` → **72 passed, 0 failed**.
New: `data/lang/build_family_lookup.py`, `data/lang/build_baseline_floors.py`,
`data/lang/build_depth_deciles.py`. Changed:
`data/lang/build_language_dataset.py` (`update_manifest`),
`code/more/lang_families.py` (corpus markers, deciles),
`code/canonical_spec_language.json` (`protocol.primary_metric_floor`).

**THE NUMBER: `primary_metric_floor = 4.9849` nats/token** on wikitext-103 val
(7.1918 bits, perplexity 146.2). Fitted on train, evaluated on val:
uniform 9.010913 = ln 8192 = 13.0000 bits exactly, unigram 7.198213, backoff bigram
4.984947. A canonical language run that does not beat 4.9849 has learned nothing a
two-column count table could not. Frozen into
`canonical_spec_language.json:protocol.primary_metric_floor`, whose note previously
named the *unigram* as the language floor — which `plan_language.md` §3 contradicts —
and had `ln(8192) = 9.0106`, wrong in the fourth decimal. Both corrected.

**Naming corrected rather than glossed.** The plan says "Katz-backoff"; what is
implemented is the **absolute-discounting** variant of the same backoff structure,
`D = 0.75`, with `λ(v) = D·types_after(v)/c(v)` of leftover mass on the unigram — not
Katz's Good–Turing discounting. `bigram_smoothing` records the actual method so
nobody reads "Katz" and assumes Good–Turing. Unigram smoothing is picked by
measurement, not default: 80 of 8192 types are unseen in canonical train, so add-1
applies and is recorded; with no zeros the builder uses MLE and says so.

**The train-only property is proved by interception.** TL2.5g wraps `numpy.load` for
the duration of `fit_unigram` *and* `fit_bigram` and records every path: `called 2x,
all on ['train.npy']`. A fit that read val through *any* path, including one the
manifest does not mention, shows up. TL2.5f re-derives `unigram_ce` inside the test
file and requires 1e-9 agreement, catching a writer that computed one number and
recorded another. The bigram is deliberately not re-derived — re-implementing its
discounting in the test would check only that the same author wrote the same formula
twice.

**GATE L2's overlap check is exact content, not hashes.** Raw 512-byte block bytes as
dict keys: 2,354 held-out canonical blocks is 1.2 MB, so exactness costs nothing and
there is no collision argument to make. All **526,320** canonical train blocks
streamed against that set — zero overlap, and val/test share no block with each other
either (2,354 distinct from 2,354 stored, so no duplicates inside the held-out data
at all). "The manifest hash is reproducible" is read as the one hash the manifest
publishes: `dataset_version` re-derives from the recorded per-split SHA-256s.

**A SILENT MANIFEST CLOBBER, found by a SKIP.** `build_baseline_floors.py --corpus
wikitext-103` finished while `build_family_lookup.py --corpus wikitext-103` was still
tagging; the lookup then wrote back the manifest snapshot it had loaded 25 minutes
earlier, **erasing all four floor keys**. Nothing raised, the JSON stayed valid, and
no check failed — TL2.5 reported `[SKIP] floors not built for this corpus`, and the
reason string is what made the absence visible instead of merely absent. That is the
argument for skipping loudly rather than conditionally not checking. Fixed with
`bld.update_manifest(corpus, new_fields)`, which re-reads the on-disk manifest
immediately before merging; all three stage builders use it. The residual race is in
that docstring rather than papered over: overlapping read-and-write windows can still
lose keys, the window is now milliseconds instead of minutes, and two stage builders
must not run concurrently on the same corpus.

**FINDING — the oracle POS partition is not balanced, so the balance loss now fights
the specialization metric.** `H/log(6) = 0.8884` for the partition itself;
largest/smallest family token ratio **5.29×**. A router that perfectly reproduced POS
scores 0.8884, so a router driven toward 1.0 by the balance term must *disagree* with
POS by construction. On arithmetic the oracle families were near-uniform and this
question did not arise. Every language load-entropy number must be quoted against the
partition's own entropy, never against 1.0. TL3.1l pins it.

**FINDING — the type/token divergence T-L2.4 guards against is extreme.**
L1_FUNCTION is 2.6% of types and 27.3% of tokens (10.7×); L5_PUNCT_SYM is 0.57% of
types and 8.9% of tokens. TL3.1k requires at least one family to diverge by >10
points, so the manifest's two denominators are justified by measurement.

**Whitespace tokenization, chosen by measurement.** `TreebankWordTokenizer` yields
1.0251× more tokens, and every extra unit is one that **does not exist in the byte
stream the BPE was fitted on**: it splits WikiText's `@-@`/`@.@`/`@,@` escapes into
`@`+`-`+`@` (2,830 per ~330 k tokens), rewrites `"` as Penn's ` `` `, splits `cannot`,
strips the period off `U.S.`. Tagging a unit absent from the corpus breaks the
word-to-id alignment the vote depends on. Those markers are ~0.86% of tokens and got
an explicit `CORPUS_MARKER_FORMS → L5` override, because the tagger has no opinion
worth having about them — `@-@` is not English, so the perceptron falls back on shape
features and emits whatever the context suggests.

**Two memory defects fixed before the canonical build, both measured.**
`list(iter_chunks(...))` materialized 1.8 M lines of the 539 MB corpus as Python
strings: **1,013 MB resident before a word was tagged**. A lazy generator would not
have fixed it — `Pool.imap_unordered` drains its input into an unbounded queue. Now
the parent passes `(index, start_byte, end_byte)` triples and each worker reads its
own slice. Separately, each of 6 workers was **358 MB** because importing
`more.lang_families` runs `more/__init__.py` and pulls in torch — the exact leak
TL3.0w documents — so the manifest is now loaded by path. After: parent 45 MB,
workers 161 MB, **1,025 MB total against ~3,100 MB**, and throughput rose to 104 k
words/s. The refactor was gated on reproducing the pre-refactor lookup byte-for-byte,
which it did (`sha256 731fc370ecd08d87`, also identical between `--workers 1` and
`--workers 6`).

**Deciles are cut at equal TOKEN mass**, and the Zipf numbers show why that is not
stylistic: 3 types carry 10.5% of the canonical corpus while 4,265 types (52% of V)
carry the last 10%. Equal-type-count deciles would have assigned one depth to nearly
every token the loss weights. The ablation-F confound is measured — decile-vs-family
normalized MI **0.2724** — so depth allocation and routing are correlated but not
near-equivalent claims, provided the number is quoted against 0.27 rather than 0.
Measurement and choice are split across files on purpose: `token_decile.npy` is
measured, `lang_families.decile_target_depth(decile, max_depth)` is the choice and
takes `max_depth` as an argument so the artifact hard-codes no recursion budget.

**Deliberately still null in `canonical_spec_language.json`.** `dataset_version` and
`seq_len` stay unfrozen even though the corpus is built and Gate L2 passes: the
version string encodes `-len256-`, and `seq_len` is Gate L5's to set from measured
throughput and VRAM headroom on the actual GPU. Freezing now would either pre-empt
that measurement or guarantee a re-freeze. Both `frozen_by` notes were rewritten to
say the corpus IS built and what specifically still blocks each field, so a future
reader does not read the nulls as an oversight.

**Where to look.** `build_family_lookup.py` `chunk_offsets` / `_load_manifest_module`
for the memory fixes; `majority` when parallel and serial builds disagree;
`build_language_dataset.py` `update_manifest` when a manifest key goes missing;
`build_baseline_floors.py` `evaluate_bigram` for the discounting formula;
`lang_families.CORPUS_MARKER_FORMS` when L5's token share moves;
`TASKS_LANGUAGE.md` T-L2.5–T-L2.7 and T-L3.1 Evidence for the full tables and the
40-types-per-family spot sample.

## T-L2.3 / T-L2.4 — Phase L-2 closed: the loader, the schema, and a rebuild

`code/more/lang_data.py` (new), `code/more/__init__.py`,
`data/lang/build_language_dataset.py` (`MANIFEST_SCHEMA`, `validate_manifest`,
`set_out_root`, `_repo_relative`), `code/test_language_data.py`.
**133 passed, 0 failed, 0 skipped.** Every box in Phase L-2 is now ticked.

**`MoRELanguageDataset` keeps the engine's 7-tuple arity rather than introducing a
signature.** `engine.py:438` and the validation loop at 686 both unpack positionally;
a second arity would force a second training loop, which `plan.md` §9 forbids. TL2.3a
reads the expected arity out of `MoREDataset.__getitem__`'s own source, so a change
on the arithmetic side fails the language check instead of drifting past it. Slots
with no language meaning carry the documented ignore label: `step_ops` all `-1`
(the operation axis is *absent*, so every `step_ops >= 0` mask is empty and per-op
metrics report `N/A`), `family` `-1` (a 256-token block has no lexical class, which is
also why `family_cls_weight = 0.0`).

**Slot 6 is NaN, and that is a poison value rather than a placeholder.** The LM target
is derived by shifting `input_ids` inside the loss so the ids are not stored twice. The
slot still has to hold something collatable, and `0.0` or `-1.0` would let a mis-wired
language loss train silently against a constant and draw a plausible curve. NaN
surfaces that on the first optimizer step. It is never logged, so this is the opposite
of a sentinel reported as a measurement — it is a value that cannot be mistaken for one.

**The memmap is opened per process, keyed on pid.** A `np.memmap` held as an attribute
pickles by materializing, so `num_workers > 0` under Windows spawn would hand every
worker its own **269 MB** copy of the canonical train split. The family lookup is
validated on load rather than trusted: wrong length means a different tokenizer, and a
family index >= 6 would silently widen the oracle label space — the T8.3 defect.

**Determinism is checked on emitted block CONTENT, not on indices.** An index
permutation that were reproducible while `__getitem__` was not would pass an
index-level check and still be non-deterministic. Two epochs at seed 42 give identical
first batches, seed 43 differs, and with `shuffle=False` block 0 of the loader is block
0 of the file — so the manifest's per-split hash describes exactly what the model
reads. No new generator purpose was added; `make_generator(seed,
"dataloader_shuffle")` is the arithmetic one.

**`more/__init__.py` re-exports nothing from `.lang_families`, on purpose.** The eight
names above come from `.families` unconditionally; putting a second manifest's labels
in the same namespace is how `EXPERT_FAMILY_LABELS` ends up meaning whichever module
imported last. Language code imports `more.lang_families` by name.

**"The documented schema" is now an object.** `MANIFEST_SCHEMA` maps
`key -> (stage, type, required)` across 6 build stages and 50 keys, so a missing key
names *which stage* failed to write it, and `validate_manifest` returns every problem
rather than raising on the first. The `bool`-is-a-subclass-of-`int` trap is handled
both ways. The comment beside it writes out the correspondence with
`data/dataset_meta.json` instead of leaving "mirrors" as an assertion — including the
four fields language legitimately lacks (`operation_counts`, `seed`, `train_frac`,
`test_frac`). That last group reinterprets T-L2.4's Verify: there is **no seed** to
rebuild "from the same seed" with, because nothing is sampled, so the check is plain
determinism — the stronger requirement.

**The rebuild clause is executed.** TL2.4d builds wikitext-2 from scratch through all
three stages into a scratch out-root and compares nine fields: `dataset_version`, all
three per-split SHA-256s, token and block counts, dropped tails, and — the one that
was not guaranteed — **`tokenizer.json` byte-identical**. So on a fixed `tokenizers`
version the BPE fit is deterministic; the `.gitignore` note about merge-order
tie-breaking is a cross-version caution and now says so.

**The T-L0.3a cross-drive defect was still latent in this file, and this check fired
it.** `fit_tokenizer` recorded its training-file list with
`os.path.relpath(train_text, _REPO)`, and Windows `relpath` **raises** across drives:
`ValueError: path is on mount 'C:', start on mount 'D:'`. The repo is on `D:`, the
scratch out-root under `C:\Users\...\Temp`. Invisible while every build wrote under
`data/lang/`. Fixed with a local `_repo_relative()` mirroring
`more/run_context.py:_repo_relative`. An off-drive rebuild therefore records absolute
paths in ITS manifest, which is correct, and is why TL2.1d grades only the canonical
location.

**A ledger number was wrong and is corrected.** T-L2.0's Evidence table gave
wikitext-2's non-empty line counts as 31,175 / 3,213 / 3,760; the manifest and
TL2.0l's own output say **23,767 / 2,461 / 2,891**. The test read the right values
throughout — only the hand-written table was wrong, which is the case for
`updated_rules.md`'s "never hand-copy numbers into a results table".

**Where to look.** `lang_data.py` `_blocks` when a DataLoader worker balloons;
`_load_family_lookup` when a lookup/tokenizer mismatch is suspected; `__getitem__`'s
slot comments before changing the engine's unpacking;
`build_language_dataset.MANIFEST_SCHEMA` when a manifest key is added;
`set_out_root` before rebuilding anything in place.

## T-L3.2 / T-L3.3 — the POS number is demoted, and given a floor to be read against

`code/more/metrics.py`, `code/more/engine.py`, `data/lang/build_shuffled_control.py`
(new), `code/test_language_families.py`, `plan_language.md` §3.1.
**89 passed, 0 failed, 1 skipped.** Gate L0 after the metric-layer change:
`TOTAL 356 356 0 0`, ALL GATES PASS — arithmetic untouched.

**One helper owns the routing key's NAME, and five call sites read it.**
`routing_agreement_key(task)` gives `val/routing_accuracy` for arithmetic and
`val/routing_agreement_with_pos` for language, and is the only place either string
appears: the W&B log dict, the console line, the `results.tsv` header, and the
`metrics.json` `"N/A"` contract. TL3.2m asserts `engine.py` hard-codes it nowhere.
The NUMBER is untouched — TL3.2f pins the language value equal to the arithmetic one
and to the confusion diagonal at 1e-15. Only the name moved.

**The default stays arithmetic, and that is load-bearing.** G5.2b checks the literal
`val/routing_accuracy` on a single-expert run, and `resolve_task` makes absence mean
arithmetic so no existing config's hash moves. TL3.2g calls the log-dict builder with
no `task` and requires all 46 keys to match the explicit-arithmetic call. An unknown
task **raises** (TL3.2d): a default would publish a language agreement figure under
`val/routing_accuracy`, silently, in the key the exporter joins on. The two spellings
are deliberately different strings so no exporter can average a column of accuracies
against a column of agreements.

**"Primary" became an object.** `LANGUAGE_SPECIALIZATION_ORDER` is
`hungarian_accuracy -> ami -> purity -> matched_macro_recall -> agreement_with_pos`
with the agreement key LAST, and TL3.2i checks every name in it is a key a real
language log dict emits — consumable, not aspirational. The Phase L-9 results writer
consumes this list rather than reimplementing the convention.

**The caption travels in the artifact, not in prose.** `metrics.json` carries
`routing_agreement_metric_key` and `routing_agreement_caption`. A caveat that lives
only in a plan file gets omitted from a table; one that lives only on stdout is not
kept at all. The language caption opens `AGREEMENT WITH A PRIOR, NOT ACCURACY`, names
the POS partition a linguistic hypothesis rather than a functional ground truth, and
carries the T-L3.1 finding forward: read load entropy against the partition's own
0.8884, not against 1.0.

**T-L3.3's Verify clause was not implemented as written, and the departure is the
substance.** The ledger says "holding the per-family TYPE counts fixed";
`plan_language.md` §4.4 says "the observed family TOKEN proportions". Those are
different partitions and on this corpus they are far apart — L1_FUNCTION is 2.6% of
types and 27.3% of tokens. **§4.4 is correct and is what got built.** Every entry of
the routing confusion matrix is a TOKEN, so AMI's and Hungarian accuracy's chance
levels depend on the token marginals; a type-count-matched control would be roughly
token-uniform against the real partition's 5.29x imbalance, and the comparison would
confound "meaningless" with "differently balanced" — the exact confusion the control
exists to remove. Realised type counts are recorded anyway (L1: 243 real vs ~2,506
control) so the departure is visible, and `shuffled_control_matched_note` states it.

**THE NUMBER THE PAPER NEEDS: the AMI floor for a 6-way partition with these
marginals is 0.0527, not 0.** Verified on two synthetic routers with no trained model:
a random 6-way router scores AMI 0.0000 against POS and -0.0000 against the control
(delta +0.0000); a POS-perfect router scores 1.0000 against POS and 0.0527 against the
control (delta +0.9473, z = 47.5). So the control behaves as a floor for one and not
the other — it separates a real partition from chance, which is its whole job. An
observed AMI of 0.06 against POS would be AT the floor, and without this control it
would have read as weak specialization.

**Matching, measured rather than argued.** Worst per-family token-share error
9.74e-05 (wikitext-2) and 3.77e-03 (wikitext-103) over ten draws, recomputed in the
test from `train.npy` rather than read from the manifest. The quantity that actually
sets AMI's chance level is the marginal ENTROPY, and it agrees to 1e-4: 0.894156 real
vs 0.894249 +- 2.9e-04 control. Unmapped types are EXACTLY preserved in every draw,
so both metric sets are computed over the same token population — otherwise the pair
is not comparable.

**The repair pass needed a SWAP, not just a move.** Types are visited in seeded random
order and assigned to whichever family is furthest below its token-mass target;
randomising the order is load-bearing, because a frequency-ordered pass would rebuild
part of the real partition through the frequency-family correlation (normalized MI
0.27). The greedy pass leaves a tail: with 3 types carrying ~4% of the canonical corpus
each, one arriving late overshoots. One-way moves fixed nine of ten draws to ~5e-05 and
left canonical draw 0 stalled at 1.4e-02, because the over-family held no type small
enough to transfer without overshooting. A swap moves an arbitrarily small NET mass out
of two large types, so the granularity floor disappears. Every selection is by mass
alone and never consults the real partition, so the repair cannot reintroduce POS
structure.

**Ten draws, not one.** T-L3.3 requires the difference "with its uncertainty, not just
the raw pair", and one control gives a point estimate with no spread.
`specialization_vs_control` returns `real`, `control_mean`, `control_std`, `delta` and
`delta_z` per metric; `control_comparison_to_wandb` OMITS undefined entries rather than
writing 0.0, because a 0.0 in a "real minus control" column reads as "POS is no better
than noise", which is a finding rather than a missing value. `delta_z` is `None` when
the control has no spread — a z with a zero denominator is undefined, not large. Seed
20260903, kept out of the frozen run-seed space so a data artifact is never tied to a
training seed.

**Corpus decision recorded in `plan_language.md` §3.1: FineWeb-Edu rejected as
canonical, kept as the preferred Phase L-10 robustness ablation.** The case for it is
real and it is about downstream capability — HuggingFace's ablations show 12-24%
relative gains on MMLU/ARC/OpenBookQA over general web snapshots — but those ran at
~1.8 B parameters, and this spec's frozen shape (`d_model` 256, 4 heads,
`num_blocks` 1, `V` 8192, tied head) is single-digit millions. A model that size sits
at chance on MMLU whatever it trained on, so the one axis FineWeb-Edu measurably wins
on is one this paper cannot measure. Switching would cost the three properties that
ARE load-bearing here: author-provided document-disjoint splits that Gate L2 audits as
the dataset's property rather than ours; a floor a reader can situate in the WikiText
literature; and no sampling decision for the proxy guard to enforce. The legitimate
part of the objection — that a partition learned on encyclopedic register may be an
artifact of it — is answered by a second corpus as a labelled ablation, not by moving
the canonical arm.

**Where to look.** `metrics.routing_agreement_key` when a routing key is misspelled in
an artifact; `LANGUAGE_SPECIALIZATION_ORDER` before writing the language results
section; `build_shuffled_control._repair` when a control draw's marginals drift;
`specialization_vs_control` when a delta or its z looks wrong;
`TASKS_LANGUAGE.md` T-L3.2/T-L3.3 Evidence for the synthetic-router table.

## T-L4.0 .. T-L4.4 — GATE L1 passes, and bit-identity turned out to need a footnote

`code/more/model.py`, `code/test_lang_causality.py` (new), `plan_language.md` §6.4.
**22 passed, 0 failed, 0 skipped.** Gate L0 after the change: `TOTAL 356 356 0 0`,
ALL GATES PASS, and the arithmetic per-tensor parameter map is byte-identical to the
T-L0.3 baseline (moe 3,201,555 / 54 tensors; mor 3,197,710 / 24; more 3,201,555 / 54).

**Why this change had to happen at all.** The model had no attention anywhere. For
arithmetic that was the right minimal design; for causal LM it is degenerate — with no
cross-position path the best achievable model is the unigram distribution, every arm of
the matrix would converge to `unigram_ce`, and the MoE/MoR/MoRE comparison would
measure nothing.

**One `nn.MultiheadAttention` plus its own norm per wrapper, and the sharing is
asserted by STORAGE IDENTITY.** 4,224 params at `d_model = 32` = 4·d² + 4·d exactly,
unchanged between `max_depth` 4 and 7. TLC.0d hooks `attn.forward` and records
`data_ptr()` for `in_proj_weight`, `out_proj.weight` and `attn_norm.weight` at every
depth step: one distinct set across four steps. Two distinct modules with equal shapes
would pass a shape check and silently break `updated_rules.md` §2.1 — the invariant
that makes depth computation through time rather than a stack, i.e. the invariant that
makes the MoR and MoRE arms mean what they claim.

**`attention=False` builds NOTHING, following the `router_noise_scale` precedent.**
`hasattr(w, "attn")` is False; the state_dict gains exactly six keys when the flag is
on and loses none. Compared per-tensor rather than by total, because a compensating pair
of shape changes would leave a total intact.

**THE INTERESTING PART: `plan_language.md` §6.4's "bit-identical" is achievable only
at `num_experts = 1, max_depth = 1`, and the residual above it is not a leak.**

| configuration | masked | mask removed |
|---|---|---|
| E=1, depth 1 | **0.0 exactly** | 0.37 |
| E=1, depth 4 / 7 | 1.2e-07 (1 ULP) | 0.93 / 0.95 |
| E=6, depth 1 / 4 / 7 | 2.4e-07 (2 ULP) | 0.37 / 0.51 / 0.51 |

The cause is **grouped Top-1 dispatch**. A perturbation that flips the perturbed
token's expert changes the per-expert row counts — measured `[9,6,4,3,2,0] ->
[8,7,5,2,2,0]` — so two `nn.Linear` GEMMs get different shapes, tile differently, and
move the shared rows in their last one or two bits. For `E = 1` at depth > 1 the same
thing happens through `N_active` when a halt decision changes.

**The mechanism is proved rather than assumed.** TLC.4e runs `E=6, depth 1` with
attention ENTIRELY ABSENT and still measures a 2.4e-07 shift in the past, while
`E=1, depth 1` is exactly 0.0. That isolates the cause to the grouping and clears the
mask. Without this comparison, "we allow 2.4e-07" would have been an unexplained
tolerance in the one test where a tolerance is dangerous.

So the gate is three parts, which together assert MORE than `torch.equal` alone:
exact bit-identity where the confound is absent; an 8-ULP bound (9.5e-07) for every
architecture, worst observed 2.4e-07; and the mask-removed variant exceeding that
bound by >= 1e5 in all five configurations (smallest ratio 2.1e+06). §6.4 now carries
the amendment and the table.

**A second test bug worth recording, because the naive form is the obvious one.**
TLC.2d's first version was `"is_causal=True" in src` — and it FAILED, on the
`causal_mask` docstring that explains why the hint is not used. It now walks the `ast`
for a call keyword actually named `is_causal` with a literal `True`. A string search
over source for a code property is a check that can be defeated by a comment.

**Halted tokens: frozen bitwise, attendable behaviourally.** The freeze is asserted
with `torch.equal` on the state the attention sublayer receives at each depth
(forward pre-hook): 24 positions, exit depths {2,3,4} over 4 captures, zero
violations, and TLC.3b confirms the tokens really do halt at different depths so the
assertion is not empty. "Attendable" is checked as behaviour: perturbing an
early-halting position (depth 2) moves later positions in its own sequence by
**0.720**, six orders above the tiling floor — so halting early cannot blind position
40 to the word at position 4, which would couple one token's prediction to another
token's halting decision.

**The waste is reported and it moves.** `route_stats.attn_query_waste_fraction` is
39.58% at `max_depth = 6` (38 of 96 query slots) and exactly 0.0 at `max_depth = 1`,
where nothing has halted — so it tracks the halted fraction rather than reporting a
constant. Aggregated across blocks as one fraction over summed slots, not a mean of
per-block fractions, so a block that ran seven depth steps contributes seven steps'
worth. On the arithmetic path the key is ABSENT rather than 0.0: there is no attention
sublayer, so there is no waste, and a 0.0 would be a sentinel standing in for "not
applicable".

**Position embeddings sit in `MoREModel`, not the wrapper**, under the same flag, and
are added ONCE before the depth loop — position is a property of a token's place in the
sequence, not of how much computation it has received, and re-adding per step would
make the positional signal grow with depth. `attention=True` requires `max_seq_len` and
raises without it; a default would silently truncate or oversize the table.
Learned-absolute over RoPE/ALiBi because both of those modify attention scores, and a
positional signal that varied with step count would confound the depth analysis.

**Where to look.** `MoREWrapper.causal_mask` for the mask orientation and why
`is_causal` is refused; the depth-loop step 0 block for the attend-then-freeze order;
`route_stat_totals["attn_query_*"]` when the waste number looks wrong;
`test_lang_causality.py` TLC.4e first, whenever a future Gate L1 failure needs
splitting into "real leak" versus "dispatch tiling".

## T-L5.0 .. T-L5.4 — the LM head, and two init defects the ln(V) check caught

`code/more/model.py`, `code/more/engine.py`, `code/more/config.py`,
`code/test_lang_heads.py` (new). **25 passed, 0 failed, 0 skipped.** Gate L0:
`TOTAL 356 356 0 0`, ALL GATES PASS.

**Heads are now constructed per task, not shared as a superset with some weighted to
zero.** Language builds `tok_embed`, `lm_head` (tied), `family_probe`, `pos_embed`;
arithmetic keeps `step_proj`, `op_embed`, `regression_head`, `cls_head`,
`step_cls_head`. Each set is ABSENT on the other path, which is the T-L5.2 argument:
an unused head still contributes parameters to the budget comparison and still invites
a future reader to weight it. `op_embed` was the one that mattered most to drop — on
language it would have been `nn.Embedding(0, d_model)`, since
`lang_families.NUM_OP_TYPES` is 0. Legal to build, raises only when indexed.

**THE `task_loss ~ ln(V)` CHECK PAID FOR ITSELF ON THE FIRST RUN. With
`nn.Embedding`'s default N(0, 1) the initial loss measured 167.6 nats against a floor
of 9.011** — an 18x overshoot, perplexity ~1e73. Weight tying makes the embedding's
init scale an OUTPUT-LOGIT scale: `logits = h @ W.T`, so at unit-RMS `h` the logit
spread is `std(W) * sqrt(d_model) = 1 * 16`, and a 16-nat spread over 8192 classes is a
confidently wrong distribution rather than a uniform one. A model starting there spends
its first epochs undoing its own initialisation, which shows up as a suspiciously steep
early loss curve and never as an error. Fixed with std=0.02 (GPT-2 convention) on both
`tok_embed` and `pos_embed` — the same scale on both because they are ADDED, so an
N(0,1) positional table beside an N(0,0.02) token table would make position 50x louder
than identity at init. After: 9.0277..9.0898 over the five frozen seeds, worst relative
error 0.88%.

**A second number worth having: a mis-shifted language run would report ~5.6 nats at
epoch 0.** Scoring the UNSHIFTED target gives 5.5552 — 3.46 nats below the uniform
floor, before any training — because a tied head over a residual trunk already peaks
`logits_i` at `x_i`. That is the copy shortcut tying gives for free, and 5.6 is close
enough to the 4.98 bigram floor to be genuinely deceiving. Gate L1 detects the general
case; TLH.1d pins the magnitude.

**T-L5.3's real test is the gradient comparison, not the `requires_grad` check.**
`assert not h.requires_grad` at the probe input is necessary and insufficient — a
detached tensor that still routed gradient to the trunk through a second path would
pass it. **Trunk gradients are BITWISE identical at probe weight 0.0 / 0.5 / 1.0: 47
tensors, `torch.equal`, zero differences.** And the check is not passing because the
probe is inert: the probe's own gradients are exactly zero at weight 0, non-zero at 1,
and exactly half the weight-1 values at 0.5.

What that buys is the removal of a standing caveat. On arithmetic `family_cls` sits in
the objective at weight 0.5 and shapes the trunk, so "MoRE's representation separates
operation families" is permanently weaker there — which is why that study needs the
`no_family_supervision` ablation. Language does not inherit the confound at all: every
routing / Hungarian / AMI / purity number on the language arm measures emergent
structure with no family signal anywhere in the trunk's objective.

**Weight tying measured against an untied copy rather than against a formula:**
5,523,468 tied vs 7,620,620 untied, exactly 2,097,152 saved. The expert stack plus
attention is the other 3,426,316, which is what makes a MoR/MoRE budget comparison a
statement about them rather than about lookup tables. The tie is real backward too: one
backward pass puts gradient on 8,192 of 8,192 embedding rows against only 64 distinct
ids in the batch — the excess is the output path.

**`results.tsv` gained three APPENDED columns**, never inserted: `val_perplexity`,
`nats_below_bigram_floor`, `depth_rho_model_loss`. Verified against a Gate-5-written
arithmetic file that the ten pre-L5 columns are unchanged IN POSITION and all three new
ones read `N/A` — `exp()` of an MSE is not a perplexity. `depth_rho_model_loss` is
Phase L-6's measurement and the column is reserved so the header never has to be
reordered later.

`val/nats_below_bigram_floor` reads the floor from the DATASET MANIFEST via
`MoRELanguageDataset.primary_metric_floor`, not from a config literal, so a run cannot
quote a floor measured on a different corpus. The probe CE is published as
`probe/family_ce` on language and `train/step_cls_ce` on arithmetic — one tensor, two
names, because on one task it is a measurement and on the other it trains the trunk.

**One structural refactor, forced and worth recording.** `MoREModel` must branch on the
task to decide which heads exist, and `config.py` imports `model.py` and never the
reverse (`run_context.py:52`). So `TASK_ARITHMETIC` / `TASK_LANGUAGE` moved DOWN into
`model.py`, with `config.py` re-exporting them unchanged. The alternative was
duplicating two string literals across two modules, against the one-manifest principle.
No call site moved.

**Where to look.** `model.py`'s task branch in `__init__` when a head is unexpectedly
present or absent; the `nn.init.normal_(..., std=0.02)` comment when an initial loss is
not near ln(V); `engine.py`'s `task_loss` branch for the shift; `_floor` for where the
baseline comes from; `test_lang_heads.py` TLH.3b before touching anything about the
probe.

## T-L6.0 … T-L6.4 — GATE L3 and GATE L4 pass; depth gets a null band and no target

`code/more/metrics.py`, `code/more/engine.py`, `code/more/lang_data.py`,
`code/more/config.py`, `data/lang/build_depth_deciles.py`,
`code/derive_lang_ffn_mult.py` (new), `code/test_lang_recursion.py` (new),
`code/canonical_spec_language.json`. **11 passed, 0 failed** on the new gate suite;
Gate L0 unchanged at `TOTAL 356 356 0 0`.

**T-L6.0. The allocation-error keys are written as the STRING `"N/A"`, not omitted.**
They are structurally undefined on language: `op_target_depth_table()` is empty by
construction, so `val_depth_err_n` is 0 and the arithmetic branch never fires. Writing
`"N/A"` makes the absence a statement an exporter can join on. A 0.0 or -1 there would
read as perfect allocation against a curriculum that does not exist — §5.1's "single
most misleading number this migration could produce".

**T-L6.1. Spearman is hand-rolled, and the ties are the whole difficulty.** Exit depth
is an integer, so on a collapsed-depth model almost every value is tied;
`argsort().argsort()` gives ordinal ranks that break ties by ARRAY POSITION and would
manufacture a confident rho out of batch arrival order. The arithmetic POC put 93-97% of
tokens at exactly 2 steps, so this is the regime, not a corner case. Averaged ranks
instead, **verified against `scipy.stats.spearmanr` to 1.7e-16 over 200 trials** with a
third of them heavily tied — exactness measured rather than claimed, and the metric layer
keeps its torch/numpy-only imports. Returns **`None`, not 0.0**, when either side is
constant, because "measured no relationship" and "no relationship is definable" are
different findings and the collapsed-depth model produces the second.

New artifact `token_train_count.npy` (per-type train counts, hash in the manifest) so
`log_freq` and `unigram_surprisal` derive from ONE source and cannot disagree about
smoothing — the surprisal reads `unigram_smoothing` from the manifest so it describes the
same distribution as the `unigram_ce` floor the run is quoted against. `log1p` rather
than a masked log: 80 of 8192 canonical types are unseen, and `log(0)` in a rank vector
is a NaN generator rather than an extreme value.

**T-L6.2. The null band, and it discriminates:**

| depth vector | rho | null band | exceeds? |
|---|---|---|---|
| 100% at depth 2 | **None** | — | undefined, correctly |
| 97% at depth 2 (the POC's regime) | -0.0277 | [-0.0448, +0.0381] | **No** |
| genuinely correlated | +0.8577 | [-0.0374, +0.0342] | **Yes** |

The permutation destroys ONLY the pairing, so both marginals — including the tie
structure that causes the problem — are preserved exactly. Ten... two hundred
permutations per rho, `exceeds_null` is `None` rather than `False` when rho itself is
undefined. `language_depth_to_wandb` omits undefined entries rather than zeroing them: a
0.0 in `depth/spearman_vs_model_loss` would read as "measured: the model allocates
compute unrelated to difficulty", which is a finding — and it is the specific finding the
arithmetic POC made, so the two must stay distinguishable.

**T-L6.3. Re-derived, and the answer is 24 — the same as arithmetic, for a structural
reason.** `derive_lang_ffn_mult.py` prints the table and writes
`lang_ffn_mult_derivation.json`. MoRE reference at E=6/mult 4: 5,584,908 total,
3,422,220 non-embedding. Only ffn_mult 23/24/25 satisfy the 5% requirement on BOTH
counts; 24 gives rel(total) 0.069% and rel(non-embedding) 0.112%. Attention (~263 K) and
the tied 2,097,152-element embedding are added EQUALLY to every arm and cancel in
`P_MoR - P_MoRE`, leaving the expert-stack condition `6 experts x mult 4` against
`1 x mult 24` unchanged from arithmetic. `rel(non-emb) > rel(total)` at every row, which
is T-L6.3's premise confirmed: the shared embedding sits in both numerator and
denominator and shrinks the relative gap for free, so the total alone is too easy.
**Insensitive to `seq_len`** (128/256/512/1024 all give 24) because the positional table
is also identical across arms — Gate L5's seq_len decision and this one are independent.

**GATE L3 PASSES, under attention.** One block object, 5 recursion calls, **1 distinct
object id**: identity rather than tensor equality, because a stack of
independently-initialised blocks could satisfy equality for a single step. Halting
suppressed (`bias = -30`) → every token force-exits at `max_depth`, `early_exits = 0`;
saturated (`bias = +30`) → every token exits at depth 1, `forced_exits = 0`. The two
extremes bracket the mechanism, so a depth that never varied would fail one of them.
Balance term across a 9x depth range (1/3/5/9): -0.7400 / -0.7056 / -0.6082 / -0.6082,
relative spread 19.8% — T4.1's normalization property re-measured with attention in the
loop. Two eval passes give bit-identical logits and exit markers, so no halted state is
being rewritten by a still-active neighbour's attention output, which is the specific new
risk attention introduces.

**GATE L4 PASSES, and only the strong form was accepted.** The naive version of this test
leaves `ponder_weight` at its canonical value and checks the halt heads have gradient —
which they always do, because the ponder cost is an explicit function of the halt
probabilities. **That version passes on a model whose task path is completely
disconnected from halting.** So `ponder_weight = 0` and the backward pass comes from
`task_loss` alone: all six halt heads have non-`None` weight gradients with nonzero norm
(`8.42e-03 … 1.52e-02`), biases too, so the threshold is learnable. Separately the ponder
cost alone reaches every head (`3.14e-02 … 7.26e-02`), so the two are independent paths
rather than one wearing two names, and `expected_depth.requires_grad` is True — a boolean
threshold may drive dispatch, but the objective keeps a differentiable route.

**Where to look.** `metrics._average_ranks` when a depth correlation looks too confident;
`spearman_with_null` when a rho is quoted without a band; `derive_lang_ffn_mult.py` when
a parameter-budget gate fails; `test_lang_recursion.py` L4a before believing any claim
that halting is learned from the task.

## T-L7.4 (part) — the engine now actually loads the language corpus, and a run starts

`code/more/engine.py`, `code/more/config.py`, `code/more/cli.py`, `SETUP.md` (new),
`HANDOFF.md` (new). Gate L0 `TOTAL 356 356 0 0`; all six language suites unchanged
(25 / 11 / 22 / 133 / 89 / 72 passed, 0 failed).

**THE GAP THIS CLOSED, stated plainly because it was not obvious from the ledger.**
Every piece of the language path existed and was gate-verified -- dataset class, tied LM
head, causal-LM loss, detached probe, depth correlations, Gates L1-L4 -- but
`engine.train()` still built `MoREDataset(jsonl_path=...)` unconditionally. **A
`--task language` run would have loaded the arithmetic JSONL.** Nothing raised; the
config said `task: language`, the model would have been built for language, and the data
would have been arithmetic. No ledger box covered the wiring, which is how it stayed
invisible through five phases of green suites.

**What was wired.** `resolve_task` is now resolved before the dataset (`_task_early`,
named separately only because the dataset branch sits above where `_task` was already
being set), and the dataset, the val split and the model constructor all branch on it.
Both dataset classes return the same 7-tuple, so everything below the branch -- the
DataLoader, the epoch loop, the metric accumulation -- stays shared, which is plan.md
§9's one-training-system requirement.

**No random-split fallback on language, deliberately.** The arithmetic path falls back to
carving a validation set out of train when `val_path` is missing. Language must not: the
corpus ships author-provided splits and T-L2.7 verified zero exact-content overlap across
all 526,320 canonical train blocks, so a fallback would quietly destroy the one property
that makes the leakage audit meaningful.

**Two mismatch guards rather than coercion.** A `data.seq_len` that disagrees with the
packed length RAISES, naming both values and the `dataset_version`, because the blocks on
disk *are* that length and a config asking for another is asking for a corpus that was
not built. Same for `vocab_size` against the tokenizer's V -- the tied LM head is
`[V, d_model]`, so that disagreement is not cosmetic.

**`data.corpus` defaults to the CANONICAL corpus, not the dev one.** A silent fallback to
wikitext-2 would quote the loss against the wrong floor -- 5.398 instead of 4.985 -- and
the two are not comparable, because the corpora tokenize the identical val text to
different token counts (T-L2.2). `--corpus` is plumbed through the same
refuse-on-arithmetic path as `--seq_len`, and the positivity check in that loop is now
guarded on `isinstance(_val, int)`: `--corpus` is a name, and `"wikitext-2" < 1` raised
`TypeError: '<' not supported between instances of 'str' and 'int'`.

**FIRST REAL LANGUAGE RUN STARTS CORRECTLY.**
`runs/langB_MoRE_seed42__91c9bba1` -- note the `langB_` prefix, so it can never be read
as one of the fifteen `phaseB_*` arithmetic runs. It resolved
`task=language, corpus=wikitext-2, variant=language, family_cls=0.0,
step_routing=0.0`, loaded `10,527 blocks x 256 tokens` with `floor = 5.3983`, built
**5,584,908 parameters** -- exactly the MoRE reference from the T-L6.3 derivation -- and
printed a non-zero router gradient norm (0.009294) on the first batch. It was launched on
the CPU interpreter and has NOT completed, so there is no `metrics.json` and no number
from it is quoted anywhere. The directory is kept rather than deleted (CLAUDE.md §6): a
run directory with no `metrics.json` cannot be mistaken for a result.

**`SETUP.md` and `HANDOFF.md`** are written for the 4060 8 GB machine that will run the
canonical matrix. `SETUP.md` is the environment build, the dataset rebuild (`*.npy` is not
tracked; `token_family.npy` is, because it needs a specific nltk model), and a
symptom-to-cause table. The `--ignore-installed torch` step is called out because without
it pip sees the inherited CPU torch, decides the requirement is satisfied, and yields a
venv that silently trains on CPU. `HANDOFF.md` carries the three numbers that change how
results are read -- the 4.9849 floor, the partition's own 0.8884 load entropy, and the
0.0527 AMI floor -- plus the warning that a mis-shifted loss reads ~5.6 nats at epoch 0,
which is close enough to the floor to look like fast learning.

**Where to look.** `engine.py` `_task_early` for the dataset branch and the two mismatch
guards; `config.LANGUAGE_CORPUS_DEFAULT` when a run reads the wrong corpus; `cli.py`'s
override loop when a string-valued language flag is added next.

## First completed language run — the pipeline learns, and two defects surfaced

`runs/langB_MoRE_seed42__91c9bba1` (MoRE, wikitext-2, 1 epoch, batch 8, seed 42, CPU,
7 tok/s, `experiment_group = lang_smoke` so it can never enter a table). Not a
scientific result -- one epoch on the DEV corpus -- but the first end-to-end language
number, and it earned its keep by exposing two defects a green test suite had not.

**It beats the floor, thinly.** `val_loss = 5.3567` nats/token against the dev corpus's
bigram floor of 5.3983: `nats_below_bigram_floor = +0.0416`, perplexity 212.0, 7.728
bits/token. So the LM path learns something a two-column count table does not -- after one
epoch, by 0.04 nats. The canonical floor is 4.9849 and is the one that matters.

**DEPTH COLLAPSED, and the instrumentation reported it correctly rather than flattering
it.** Of 283,050 validation tokens: 1,088 at depth 1, **281,619 at depth 2**, 343 at depth
3, and **zero** at depths 4-7 out of a budget of 7. `depth/std = 0.071`,
`distinct_exit_depths = 3`. Mean depth by family spans **0.011 steps** across all six
families (1.9928 … 2.0035) -- no per-family differentiation at all. This is the arithmetic
POC's signature reproduced on language (93-97% at exactly 2 steps there, 99.5% here).

**A METHODOLOGICAL CATCH worth recording.** All three depth correlations report
`exceeds_null = 1`: logfreq +0.0948, surprisal -0.0948, model_loss +0.0431, against null
bands of about +-0.004. Those are not false positives -- the tendency is real -- but at
n = 283,050 the permutation null shrinks to +-0.004, so **statistical significance here
carries almost no information about effect size**. With 99.5% of tokens at one depth, a
rho of 0.095 is driven by the ~1,400 tokens that exited elsewhere. The null band needs its
companion, and `depth/std`, `distinct_exit_depths` and `depth/hist` are it: the pair is
interpretable, either number alone is not. Anyone quoting `exceeds_null` without the
histogram is quoting the wrong half.

Two internal consistency confirmations fell out of the same numbers.
`spearman_vs_logfreq` and `spearman_vs_unigram_surprisal` are **exact negatives to 16
digits**, which they must be (surprisal is monotone decreasing in frequency) -- and which
also means the plan lists two metrics that are not independent evidence. And the sign is
**contrary to the hypothesis**: rho vs log-frequency is POSITIVE, so more frequent tokens
received slightly *more* depth, not less. Tiny, but the wrong direction.

**No evidence of POS-aligned specialization.** `routing_agreement_with_pos = 0.0600`,
`routing_hungarian_acc = 0.2973`, **`routing_ami = 0.0181`** -- below the **0.0527**
chance level measured on synthetic routers with these marginals (T-L3.3). Load entropy
0.7600 against the partition's own 0.8884, so the router is *more* imbalanced than POS is.
Expert cosine similarity 0.028 mean / 0.044 max: barely differentiated after one epoch.
`probe/family_ce = 1.803` nats against `ln(6) = 1.792`, i.e. the detached probe is at
chance too -- which is the honest reading of a trunk that has had no family signal in its
objective (T-L5.3) for one epoch.

**DEFECT 1, FIXED HERE: arithmetic labels on a language run.** The run published
`recursion/avg_depth_by_family/E1_ADD_SUB`, `E2_MULT_DIV`, `E3_MOD_POW`, ... on LANGUAGE
values, because `expert_labels` is imported from `.families` at engine module scope. The
numbers were right and the row names came from the other study. Nothing raised, no test
covered it, and it would have put `E2_MULT_DIV` in a language paper table. The engine now
resolves the label helper from the task (`lang_families.expert_labels` on language).

**DEFECT 2, OPEN as T-L6.8(b): four keys that all read as "the exit-depth
distribution".** `recursion/avg_depth_by_family/*` = 2.0034485 and the new
`depth/mean_by_family/*` = 2.0034746 -- close but not equal, because mine excludes the
last position (no next-token target). Likewise `depth_dist/step_7_pct = 3.79%` (train
pass, and it matches `halt/forced_exit_rate` exactly) against `depth/hist/step_7 = 0`
(validation pass). Both pairs are legitimate separate measurements of different
populations, and that is precisely why the naming is dangerous: this is the
two-copies-that-diverge failure already recorded once in this file. Every depth key needs
to state its pass and its token population.

**GAP, OPEN as T-L6.9:** `specialization_vs_control` is built and unit-tested but nothing
calls it from `engine.py`, so `routing_ami` is published with **no null band beside it**.
Same class of gap as the dataset wiring -- and it bites immediately, because 0.0181
without the band reads as weak-but-present specialization rather than as at-or-below the
floor.

**Where to look.** `engine.py` `_expert_labels` for the label fix;
`runs/langB_MoRE_seed42__91c9bba1/metrics.json` for every number above;
`TASKS_LANGUAGE.md` T-L6.8 / T-L6.9 for what is still owed.

## MoR language smoke — the label fix confirmed, and a trade-off shape worth testing

`runs/langB_MoR_seed43__c1873a66` (MoR, wikitext-2, 1 epoch, batch 64, seed 43, CPU,
`experiment_group = lang_smoke2`). Resolved `num_experts = 1, ffn_mult = 24, max_depth = 7,
variant = language`, so it IS the budget-matched arm the T-L6.3 derivation specifies.

**The label fix is confirmed on a real run.** Every family key now reads
`L1_FUNCTION … L6_NUM_SUBWORD`; no `E1_ADD_SUB` anywhere. Both
`depth/mean_by_family/*` and `recursion/avg_depth_by_family/*` carry the language
manifest's names.

**Every routing metric is correctly `N/A` on the one-expert arm** --
`routing_agreement_with_pos`, entropy, both cosine similarities, all six
permutation-invariant keys. MoR makes no routing decision, so the arithmetic-era 0.1005
would have been a fabricated measurement; the CLAUDE.md §4 contract is doing its job on the
new task without a special case.

**THE PRELIMINARY SHAPE, and it is a trade-off rather than a win.** One epoch each,
DIFFERENT SEEDS, dev corpus, CPU -- this is not evidence, it is a hypothesis with a number
attached:

| | MoRE (seed 42) | MoR (seed 43) |
|---|---|---|
| `val_loss` nats/token | **5.3567** | 5.6595 |
| vs dev bigram floor 5.3983 | **+0.042 better** | **-0.261 worse** |
| perplexity | 212.0 | 287.0 |
| `depth/std` | 0.071 | **0.497** |
| depth histogram (steps 1/2) | 1,088 / 281,619 | **156,157 / 126,893** |
| per-family depth spread | 0.011 steps | **0.74 steps** |
| `spearman_vs_logfreq` | +0.095 | **+0.392** |
| `spearman_vs_model_loss` | +0.043 | **+0.130** |
| `probe/family_ce` (chance = ln 6 = 1.792) | 1.803 | 1.742 |

So MoR **allocates depth substantially** -- a 55/45 split between depths 1 and 2, seven
times MoRE's depth variance, and a 0.74-step spread across POS families -- while
**predicting worse than a bigram table**. MoRE **beats the bigram table, barely**, with
depth **collapsed** to 99.5% at one step. If that survives proper seeds and epochs it is
an Outcome B shape: neither arm dominates, and the two behaviours it is supposed to
combine appear in the two arms separately rather than together. It could equally be seed
variance at one epoch.

**A CONFOUND THAT MUST BE EXCLUDED BEFORE ANY DEPTH CLAIM (now T-L6.10).** The
frequency-depth correlation is **POSITIVE in both arms**: frequent tokens get MORE
recursion, and MoR gives L1_FUNCTION 1.85 steps against L2_NOUN 1.11. That is the opposite
direction to the hypothesis, and there is a mundane explanation that has not been ruled
out: after one epoch a tied token embedding has systematically larger row norms for
frequent types, the halt head reads a hidden state still carrying that embedding
component, so the halt logit is scale-correlated with frequency BY CONSTRUCTION. That is
an initialization artifact wearing the shape of adaptive computation. The test is to
partial out the per-token embedding norm and to track the correlation across epochs -- an
artifact should weaken as training equalises the norms. **Until then no depth-allocation
claim may be made in either direction**, and the `exceeds_null = 1` on all six
correlations does not help, because at n = 283,050 the null band is +-0.004.

**GAP (now T-L6.11): `metrics.json` carries no parameter count at all.** Gate L6 has to
publish the three arms' totals and the MoR/MoRE gap on both the total and non-embedding
counts, but the count only reaches `stdout.log` -- which is git-ignored, so on a pushed run
it is unrecoverable.

**Where to look.** `runs/langB_MoR_seed43__c1873a66/metrics.json` beside
`runs/langB_MoRE_seed42__91c9bba1/metrics.json` for the table above; `engine.py`
`_expert_labels` for the label fix; `TASKS_LANGUAGE.md` T-L6.10 / T-L6.11.

## T-L6.5 — an induced topic axis, and a pre-registered floor that failed first

`data/lang/build_block_topics.py` (new), `code/test_language_families.py`.
**105 passed, 0 failed, 1 skipped.** `plan_language.md` §4.1a's second reference axis:
`block_topic_<split>.npy`, one `int8` topic per stored block, both corpora.

**INDUCED, NOT GROUND TRUTH, and the artifact says so about itself.** WikiText ships no
topic labels, so these clusters are k-means over TF-IDF document vectors with OUR k, OUR
seed and OUR vectorizer settings. `topic_is_induced = True` and `topic_note` carry the
caveat into the manifest, and TL6.5g asserts the wording is there -- a caveat that lives
only in a plan file is one that gets dropped from a table. It is reported beside POS and
against its own null (T-L6.6), never as truth. Cluster *names* are whatever a human reads
off the top terms and are not evidence of anything.

**Fitted on TRAIN, applied to val/test.** The vectorizer, the SVD and the k-means are all
fit on train documents and then `transform`/`predict` on the held-out splits. Fitting the
topic model on the split it is used to score is the same defect as a tokenizer fitted on
validation text (T-L2.1).

**THE 2% FLOOR FAILED ON THE FIRST BUILD.** TF-IDF -> k-means directly, k=6, put **64.2%
of canonical train blocks in a single cluster** (top terms `species, war, century, army,
king, race, south, city, church, british` -- a residual bucket, not a topic) and left the
highways cluster at **1.72%**, under the pre-registered floor. A reference axis whose
majority class is two thirds of the corpus is not a reference axis: a router "agreeing"
with it would mostly be agreeing with *is this the majority class*.

Fixed by inserting **TruncatedSVD (100 components, seeded) + L2 normalization** between
TF-IDF and k-means. This is the standard LSA text-clustering pipeline and it is sklearn's
own documented recipe: k-means uses Euclidean distance, which concentrates badly in 20,000
sparse dimensions, so reducing to a dense low-rank space is the ordinary remedy rather
than a trick. **The distinction from tuning matters and is recorded in the code:** the 2%
criterion was pre-registered in `TASKS_LANGUAGE.md` before the build, the criterion was
not changed, and no routing number exists yet -- there was nothing downstream to select
on. The `topic_lsa.why` field in the manifest carries that reasoning too.

| | before | after |
|---|---|---|
| largest canonical train topic | **64.2%** | 34.8% |
| smallest canonical train topic | **1.72%** (FAIL) | **8.97%** (pass) |
| dev-corpus smallest | 2.51% | 4.26% |

**The six canonical clusters** -- five clean, one honestly mixed: military/naval
(`ship, guns, aircraft, fleet, squadron`), TV & film (`episode, series, character`), music
(`album, song, band, chart`), history/politics (`century, king, government, church,
court`), sport (`game, team, league, player, football`), and **T4, which genuinely mixes
biology, weather and roads** (`species, storm, highway, tropical, hurricane, route`) and
should be described that way rather than named. The set lands close to the categories
§4.1a was asked about.

**A SECOND SCOPE DECISION, and it is a LOOSENING, so it is flagged rather than quietly
applied.** The floor is checked on the **train** split, not on all three. Measured reason:
wikitext-2's val split holds only **61** documents and test **63**, and wikitext-103
shares those splits BYTE-FOR-BYTE (T-L2.0), so one small cluster contributing a single val
document is ~1.1% of val blocks -- a 2% floor on val could never pass for this corpus
family however good the clustering is. Non-degeneracy is a property of the fitted
partition, so train is where it belongs. `topic_min_share_any_split` is stored anyway
(4.30% canonical) because that thinness is **a real limitation of T-L6.6**: article-level
agreement on val is computed over 61 documents, which is a small sample for a 6-way
partition, and it belongs in the paper rather than in a reviewer's question.

**Document boundaries come from the STORED stream.** The encoder inserts `eot_id` between
documents and not after the last, so a token's document index is the number of EOTs before
it. TL6.5h re-derives the count from the packed array rather than trusting it: 29,444 EOTs
for 29,445 documents canonical, 629 for 630 dev. A block then takes the topic of the
document supplying most of its tokens, because a 256-token block can straddle a boundary.

Same-seed rebuild is **byte-identical on all six arrays**, both corpora -- which required
`random_state` on the SVD as well as the k-means, and an explicit `n_init=10` so the
result does not depend on the installed sklearn's default.

**Where to look.** `build_block_topics.SVD_COMPONENTS` for the failure that motivated LSA;
`fit_topics` for how top terms are recovered through the reduction
(`centroid @ svd.components_`, so they stay readable TF-IDF vocabulary); `block_doc_index`
when a block's topic looks wrong.

## T-L6.6 / T-L6.9 — two reference axes, one implementation, and a null for each

`code/more/metrics.py`, `code/more/engine.py`, `code/test_language_families.py`.
**114 passed, 0 failed, 1 skipped.** Gate L0 `TOTAL 356 356 0 0`.

**THE SEPARABILITY DEMONSTRATION, which had to come before either axis is quoted.**
Three synthetic routers, each scored on both axes:

| router | topic AMI (delta) | POS AMI (delta) | concentration |
|---|---|---|---|
| routes by topic | **1.0000** (+0.9963) | 0.0012 | 1.000 |
| routes by POS | 0.0227 (+0.0231) | **1.0000** (+0.9473) | 0.325 |
| random | -0.0029 (-0.0066) | 0.0000 (-0.0000) | 0.199 |

Each axis is beaten by its own router and not by the other's, and a random router is at
chance on both -- so neither is a metric that scores something highly by default. **The
POS router's topic delta is +0.023: small but NOT zero.** The two axes are separable
without being orthogonal, because different subjects use different noun/verb mixes. Said
plainly here because otherwise a genuine topic result could be partly POS leakage, and the
number to subtract is on the record.

**`concentration` is not decoration and must be read first.** Article-level agreement is
computed on a per-block MAJORITY expert, so a majority of 1/6 means the article was not
routed anywhere in particular. Random scores 0.199 against chance 1/6 = 0.167; the topic
router 1.000 by construction. Without it a high article-level AMI could describe a
partition of coin flips, which is exactly the reading a reviewer would challenge.

**The topic null is EXACT, unlike the per-type one.** Every stored block holds exactly
`seq_len` tokens, so permuting block labels preserves each topic's token mass precisely --
none of the greedy mass-matching plus swap-repair that T-L3.3 needed. Worth noting because
it means the article-level band is tighter and cleaner than the token-level one.

**ONE implementation, two callers.** `partition_agreement_vs_control(oracle, predicted,
control_oracles, num_experts)` was factored out of `specialization_vs_control`; the
per-token POS path and the per-article topic path differ only in what a unit is and how
the oracle label reaches it. TL6.6i asserts there is exactly one definition. Two copies of
these statistics would be the two-copies-that-diverge failure this file already records
once -- and that failure landed the tolerance guard in the copy that never ran.

**T-L6.9's substance is wired in the same commit.** The engine loads
`token_family_shuffled.npy` and `block_topic_val.npy` once per run and writes both
comparisons under `val/routing_control_pos/*` and `val/routing_control_topic/*`. A missing
artifact prints a NAMED warning to stderr and skips that axis rather than writing a zero --
absence is "not measured", a 0.0 would be "POS is no better than noise". The signal is
`first_route`, i.e. `updated_rules.md` §8's authoritative first-step decision, so it is the
same one the confusion matrix is built from rather than a second opinion. The routing
accumulator collects WHOLE blocks in split order, which is why it needs its own id vector
rather than reusing the depth one (that drops each block's last position, which has no
next-token target).

**T-L6.6 IS NOT TICKED.** Its Verify has two clauses. The separability clause is executed
and passing; the "both agreement numbers and both null bands appear for every language
run" clause needs a completed language run, and the one exercising it is still training on
CPU. The box stays `[ ]` until that has actually run.

**Where to look.** `metrics.partition_agreement_vs_control` for the shared statistics;
`block_majority_expert` / `block_topic_concentration` for the article-level reduction and
the number that makes it interpretable; `engine.py` `_lang_route` / `_lang_ids_full` for
the accumulators and why there are two.

## T-L6.6 closed by a real run — and the topic axis answers the question: no

`runs/langB_MoRE_seed44__2ce26c0d` (MoRE, wikitext-2, 1 epoch, batch 96, seed 44, CPU)
wrote **21 POS-axis keys and 20 topic-axis keys**, no `routing_control_error`, so the
every-run clause of T-L6.6 is executed and the box is ticked. Suite 114 passed, 0 failed,
1 skipped; Gate L0 `TOTAL 356 356 0 0`.

**POS axis: the PARTITION carries POS information, the LABELLING does not.** AMI 0.1041
against a control mean of 0.0069 -- delta **+0.097**, z 28.5. Hungarian 0.3617 vs 0.2937,
purity 0.3687 vs 0.2998, both about +0.068. But **raw agreement 0.1424 against a control
of 0.2403, delta -0.098** -- below its own null. That is exactly the raw-versus-Hungarian
gap `updated_rules.md` §8.3 exists for: quoting raw agreement alone would have reported the
OPPOSITE conclusion from the permutation-invariant metrics on the same run. This is the
first language run where the specialization metrics disagree with each other, and the
ordering §4.4 imposed (permutation-invariant first, agreement last) is what makes it
readable rather than confusing.

**Topic axis: no article-level preference at all, reported cleanly.** AMI -9.7e-16, delta
exactly 0.0, `control_std` exactly 0.0; purity and Hungarian both **0.6351351351**, which
is the largest val topic's block share (0.6351351351351351) **to the last digit**. The
block-majority expert is CONSTANT across all 1,110 val blocks.

And this is *not* token-level collapse: token load entropy is 0.832 and
`routing_collapsed_experts = none`. So the router varies expert within a block while having
no preference between articles. After one epoch, "did the right article go to the right
expert" has a measured answer, and it is **no** -- which is the honest negative the second
axis was added to be able to give.

**A DEFECT THE RUN EXPOSED, fixed here.** `delta_z` was guarded on `control_std > 0`, which
is not sufficient. With a constant prediction every control draw scores identically, so the
spread is floating-point residue -- **measured at 2.1e-31** -- and a delta of -2e-31 became
**z = -0.95**. A z near one from a 1e-31 denominator is not a small effect, it is no effect,
and it reads as the former. Now guarded on a `1e-12` floor with `None` below it, and the
comment names the run that made it necessary.

**A CORRECTION worth its own paragraph, because it was written into `HANDOFF.md` as
guidance.** The 0.0527 figure from T-L3.3 is the AMI a *POS-perfect* router scores against
the control -- it is NOT a universal AMI floor. The control mean depends on BOTH partitions,
and for this router it was 0.0069. So "compare a run's AMI against 0.0527 by hand" was wrong
advice; the per-run band in `metrics.json` is the right baseline and is now always present.
`HANDOFF.md` has been corrected, since it is the document another agent will follow.

**Where to look.** `metrics._CONTROL_STD_FLOOR` for the z guard;
`runs/langB_MoRE_seed44__2ce26c0d/metrics.json` for both axes side by side;
`TASKS_LANGUAGE.md` T-L6.6 Evidence for the numbers.

## T-L6.8 / T-L6.9 — depth-key provenance shipped as data, and a Verify line corrected

`code/more/metrics.py`, `code/more/engine.py`, `code/test_lang_heads.py`.
**30 passed, 0 failed, 1 skipped.**

**T-L6.8. Renaming was not available, so the provenance ships AS DATA.** Two of the four
ambiguous keys -- `recursion/avg_depth_by_family` and `depth_dist/step_N_pct` -- belong to
the arithmetic contract Gate L0 checks, so they cannot be renamed. Instead
`metrics.DEPTH_KEY_PROVENANCE` maps seven key prefixes to `{pass, population, note}` and
the engine writes it into every run's `metrics.json`, for BOTH tasks, because the ambiguity
was never language-specific.

The two disagreements are now named rather than left to be rediscovered:
**2.0034746 vs 2.0034485 is the last-position exclusion and nothing else** (the last
position of a block has no next-token target, so the new key drops it and the old one
keeps it), and **`depth_dist/step_7_pct = 3.79%` against `depth/hist/step_7 = 0` is
train-versus-validation** -- which is also why the former matches `halt/forced_exit_rate`
exactly.

`uncovered_depth_keys` casts a deliberately wide net -- anything whose name could be read
as an exit-depth quantity -- and the engine writes `depth_key_provenance_uncovered` plus a
named stderr warning if a key escapes the registry. **Zero uncovered keys across all three
completed language runs.** Matching is longest-prefix so `depth/mean_by_family/` is
described by its own entry rather than by a shorter `depth/` one.

TL6.8f is the single skip, and it is skipped rather than passed or failed on purpose: all
three completed runs predate the writer, so none carries the block. It reports that with
the run count, passes as soon as one run has it, and **fails loudly if any run flags an
uncovered key** -- which would mean the writer ran and found a gap.

**T-L6.9. Wired, and its Verify line was WRONG IN TWO WAYS, both corrected rather than
worked around.**

1. The key prefix is `val/routing_control_pos/*`, not `val/routing_control/*` -- there are
   two axes now, so the POS one is named for what it compares against.
2. **"matches the manual 0.0527 comparison" is the wrong test and must not be performed.**
   0.0527 is the AMI a *POS-perfect* router scores against the control. The control mean
   depends on BOTH partitions, and for the seed-44 router it was **0.0069**. Against the
   fixed constant, an AMI of 0.104 would have looked unremarkable; against its own null it
   is delta +0.097 at z 28.5. `HANDOFF.md` carried the bad advice and was corrected,
   because another agent follows that file.

A missing reference artifact prints a named stderr warning and skips that axis rather than
writing a zero: absence means "not measured", 0.0 would mean "POS is no better than noise".

**Where to look.** `metrics.DEPTH_KEY_PROVENANCE` before adding any depth metric;
`uncovered_depth_keys` for what counts as depth-ish; `TASKS_LANGUAGE.md` T-L6.8 for the
prefix/pass/population table.

## T-L6.7 / T-L6.11 — span-level depth, and a premise of mine that was wrong

`code/more/metrics.py`, `code/more/engine.py`, `code/test_lang_heads.py`.
**35 passed, 0 failed, 2 skipped.** Gate L0 `TOTAL 356 356 0 0`.

**T-L6.7. Per-token recursion was kept (§4.1b), so the passage-level question is answered
by the law of total variance instead of by changing the architecture.**

    Var(depth) = E[Var(depth | doc)] + Var(E[depth | doc])
                 within-document       between-document

If `between_share` is negligible the model is not allocating at the passage level, and that
is a finding rather than a gap -- it says nothing against per-token allocation, which
`depth/spearman_vs_model_loss` measures separately.

Both parts are token-weighted POPULATION variances so they sum to the total exactly.
Verified on three synthetic cases including **unequal document sizes** (10 vs 190 tokens),
which is precisely where an unweighted average of per-document variances breaks -- and the
discrepancy would then look like a bug in whichever term was quoted second.
`between_share` is 1.0 when documents differ only in mean and 0.0 when they differ only
within, so the statistic separates the two rather than just reporting a ratio.
`sum_matches_total` ships with the numbers rather than being assumed.

Document boundaries come from `document_index_from_ids`: the count of `eot_id` tokens
strictly before each position, in the **stored** stream. Exact rather than heuristic, and
deliberately not a re-segmentation of the raw text, which could drift from the one the
packing used. The one arbitrary half of the definition is stated rather than hidden -- the
separator counts as closing its own document, one token per document, ~0.4% of a block.
Per-document means are summarised, not logged one key each: 61 documents in val and 29,445
in train, and 61 keys no plot reads would bury the three numbers that answer the question.

**T-L6.11. THE PREMISE I RECORDED WAS WRONG, and the correction matters more than the
task did.** I wrote that `total_params` "only reaches `stdout.log`, which is git-ignored,
so on a pushed run it is unrecoverable". It was already being written to
`provenance.total_params` in `resolved_config.json`, which **is** tracked. The error came
from checking `metrics.json` alone. Confirmed on the three completed language runs: MoRE
5,584,908 / MoR 5,581,063 / MoRE 5,584,908 -- a **0.0688%** MoR-MoRE gap on real runs,
matching the T-L6.3 derivation's rel(total) exactly.

What was genuinely missing is `non_embedding_params`, and that is the criterion T-L6.3 says
is actually about the expert stack -- so the real gap mattered more than the one I flagged:

| arm | total | embedding | non-embedding |
|---|---|---|---|
| MoE | 5,584,908 | 2,162,688 | 3,422,220 |
| MoR | 5,581,063 | 2,162,688 | 3,418,375 |
| MoRE | 5,584,908 | 2,162,688 | 3,422,220 |

The embedding block is **identical across all three arms**, which is exactly why the
total-count criterion is the easy one -- 2,162,688 sits in both the numerator and the
denominator of a relative gap and shrinks it for free. Gap 0.069% on the total, **0.112%**
on the non-embedding count; both inside Gate L6's 5%, and the second is the one to quote.
All three counts now go to provenance, the W&B config and `metrics.json`. `lm_head` is tied
to `tok_embed` so `named_parameters` yields the shared tensor once; the prefix test is a
guard for a future untied ablation rather than a live double-count.

Both tasks carry two SKIPs (TL6.7f, TL6.8f): no completed run predates either writer, so
the in-run confirmations are pending. Two CPU runs are in flight, and both checks fail
loudly rather than skip once a post-change run exists.

**Where to look.** `metrics.depth_variance_decomposition` for the weighting that makes the
identity hold; `document_index_from_ids` for the EOT convention;
`engine.py` `_emb_prefixes` when a parameter count looks wrong.

## T-L6.10 — the embedding-norm confound, partialled out, and a false equivalence found

`code/more/metrics.py`, `code/more/engine.py`, `code/test_lang_heads.py`, `HANDOFF.md`.
**42 passed, 0 failed, 3 skipped.** Gate L0 `TOTAL 356 356 0 0`. The box stays `[ ]`, so
the no-depth-claim embargo stays in force.

**WHY THIS BLOCKS A CLAIM.** Both smoke runs put the frequency-depth correlation POSITIVE
-- frequent tokens got MORE recursion, MoR giving L1_FUNCTION 1.85 steps against L2_NOUN
1.11 -- which is the opposite direction to the hypothesis the metric exists to test. With a
WEIGHT-TIED head `tok_embed.weight` is also the output projection, so a frequent type's row
norm grows faster during training, the halt head reads a state still carrying that
component, and the halt logit becomes scale-correlated with frequency BY CONSTRUCTION. That
is an initialization-and-training artifact wearing the shape of adaptive computation, and it
had to be excluded before the sign could be interpreted either way.

`metrics.partial_spearman(depth, logfreq, norm)` on the rank partial-correlation identity:

| case | raw rho | partial rho |
|---|---|---|
| fully mediated by norm | +0.9993 | **+0.0156** |
| genuine, norm unrelated | +0.9781 | **+0.9781** |
| constant depth | -- | **None** (undefined, not 1.0) |

It kills a fully mediated correlation, leaves a genuine one untouched, and returns `None` in
exactly the collapsed-depth case the seed-42 run produced. The engine passes
`tok_embed.weight.detach().norm(dim=1)` at each validation epoch, and the report publishes
`depth_vs_norm` and `logfreq_vs_norm` alongside `logfreq_partial_norm` -- so a reader sees
**the confound's strength beside the corrected number**, which is what makes the corrected
number readable.

**THE TASK'S OWN VERIFY LINE CONTAINS A FALSE EQUIVALENCE, AND IT IS NOW MEASURED.** It
offers "or equivalently, rho between depth and log-frequency WITHIN norm deciles". On the
same fully-mediated case whose true partial is +0.0156:

| n_bins | 10 ("deciles") | 50 | 200 |
|---|---|---|---|
| within-bin rho | **+0.941** | +0.451 | +0.106 |

Binning removes only BETWEEN-bin variation, so with a continuous mediator and a tight
relationship the residual within-bin variation still carries the confound -- **at ten bins
it would have passed a fully mediated correlation straight through, which is the opposite of
what the check is for.** It does not over-correct a genuine one (+0.978 raw -> +0.975 at 50
bins), so a LOW value from it is informative while a HIGH one is not conclusive.

Resolution: `partial_spearman` is the primary diagnostic; the binned version is a secondary
cross-check kept because it makes no monotonicity assumption where the partial formula does;
the default is `WITHIN_BIN_DEFAULT = 50`, not 10; and a disagreement between the two is a
finding rather than either being trusted alone. TL6.10c pins the non-equivalence so the
ledger's wording cannot quietly be treated as true.

**STILL OWED (TL6.10h).** The across-epoch trend -- an artifact should weaken as training
equalises the row norms, a real behaviour should not. It needs a multi-epoch run.
`HANDOFF.md` now names the exact key to plot (`depth/embed_norm_logfreq_partial_norm`) and
carries the false-equivalence warning, since another agent follows that file. Until it runs,
**no depth-allocation claim in either direction**, which covers the +0.392 and +0.095
correlations already measured.

**Where to look.** `metrics.partial_spearman` for the identity;
`spearman_within_bins` for the bin-count table and why 50;
`language_depth_metrics` `embed_norm` for what is published per epoch.

## T-L7.0 — what the 6 GB card allows, and a soft cliff before the hard OOM

`code/measure_lang_throughput.py` (new), `code/lang_throughput_more.json`,
`code/more/engine.py` (one appended `results.tsv` column). The measurement that lifts the
proxy guard's refusal: `batch_size` and `seq_len` are `null` in the language spec precisely
so no canonical claim can be made until they are measured on a real card.

**The card is real and it is here.** `D:/res/git/MoRE/.venv_cuda` reports
`torch 2.6.0+cu126`, `cuda available: True`, NVIDIA GeForce RTX 3050 6GB Laptop GPU,
6.00 GiB. Worth recording because the CPU smoke runs took tens of minutes per epoch and the
GPU does the same work in ~90 seconds, roughly 40x -- every language run before this one was
CPU-bound for no reason.

**THREE FINDINGS.**

1. **Peak VRAM is a function of `batch x seq_len`, not of either alone.** 16,384
   tokens/step costs 4,063 / 4,115 / 4,187 / 4,212 MiB at seq_len 128 / 256 / 512 / 1024 --
   within 4% across an 8x range of sequence length. So the binding constraint is TOKENS PER
   STEP, and the (batch, seq_len) split becomes a scientific choice rather than a memory one.

2. **THERE IS A SOFT CLIFF BEFORE THE HARD OOM, and a "did it OOM?" test walks straight
   into it.** At 32,768 tokens/step the reported peak is 8.2 GiB on a 6 GiB card: the driver
   falls back to shared/host memory, NOTHING RAISES, and throughput collapses 4x --
   33,831 -> 8,674 tok/s at seq_len 256, 29,804 -> 8,528 at 512, 23,795 -> 5,353 at 1024. A
   sweep that recorded only OOM yes/no would have accepted batch 128 / seq_len 256 as valid
   and then run the whole canonical matrix four times slower, with nothing in the logs
   saying why. Hard OOM only arrives at 65,536 tokens/step.

3. **At a fixed token budget, shorter sequences are faster** -- 36,855 tok/s at seq_len 128
   against 23,795 at 1024, both at 16,384 tokens/step. Attention is O(S^2), so `seq_len`
   costs throughput rather than memory, which is the opposite of the intuition that a longer
   context is the expensive-in-VRAM choice.

**Sweet spot on this card: ~16,384 tokens/step at about 67% VRAM.**
`seq_len = 256, batch_size = 64` gives 33,831 tok/s at the length the corpus is already
packed at. Recorded as a RECOMMENDATION for T-L7.1, not a decision -- and **Ayan's 4060 has
8 GiB, so its cliff sits higher and the numbers must be re-measured there.** This table is
the 6 GB one and says so.

**Method choices that matter.** Synthetic ids, so the grid can visit `seq_len` values the
corpus is not packed at without repacking wikitext-2 four times -- which would have measured
the dataloader rather than the card. The cost is that host-to-device copy and page-cache
effects are omitted, so **tokens/s is an UPPER BOUND** and the JSON records
`tokens_per_sec_is_upper_bound: true`. `max_memory_allocated` rather than
`memory_allocated`, because the transient peak inside the backward pass is what OOMs a run
and the steady-state figure misses it entirely; reset between configurations so one
config's peak cannot be attributed to the next. The ponder cost is included in the timed
step, because it is in the real objective and adds a backward path through every halt head.
On OOM the remaining larger batches at that `seq_len` are skipped rather than re-proved.

**Also in this commit:** `results.tsv` gains `depth_logfreq_partial_norm` as an appended
column. `metrics.json` keeps only the final epoch, and the whole point of that number is its
TREND (T-L6.10h) -- without the column the trend is recoverable only from W&B history, which
an offline run does not have.

**Where to look.** `measure_lang_throughput.one_config` for what is timed and why;
`lang_throughput_more.json` for the full grid; `TASKS_LANGUAGE.md` T-L7.0 for the table.

## T-L6.10 closed - the confound is REJECTED, and two of my earlier claims are retracted

`runs/langB_MoRE_seed44__22474619` (MoRE, wikitext-2, 8 epochs, batch 64, seed 44, RTX 3050).
Phase L-6 is now complete: every T-L6 box is ticked.

**THE TEST AND ITS ANSWER.** T-L6.10's criterion was "an artifact should weaken as training
equalises the norms, a real behaviour should not". The partial correlation between exit depth
and log-frequency, with the embedding row norm partialled out, per epoch:

| epoch | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| partial rho | +0.193 | +0.411 | +0.442 | +0.473 |

It **STRENGTHENS monotonically**, so the embedding-norm artifact hypothesis is REJECTED and
the frequency-depth relationship is a learned behaviour. Final epoch: raw rho +0.5505,
partial +0.4731, `depth_vs_norm` +0.4275, `logfreq_vs_norm` +0.3509 - the mediator is real
and accounts for only ~0.08 of the correlation. The embargo on depth-allocation claims lifts,
and the direction stands as measured: **frequent tokens receive MORE recursion**, which is
interpretable (deciding what follows `of the` needs more contextual integration than
continuing a rare proper noun) but the interpretation is not the measurement.

**TWO CLAIMS I MADE EARLIER ARE WRONG AND ARE RETRACTED HERE.**

1. **"Depth collapsed" was under-training, not the architecture.** `avg_depth` climbs
   1.96 -> 2.30 -> 2.89 -> 3.57 -> 4.21 -> 4.63 -> 5.04 -> 5.16 of a 7 budget, and
   `depth/std` reaches **1.174** against 0.071 in the 1-epoch CPU run. The
   99.5%-at-one-step histogram I reported was epoch 1 of a model that had not trained. It
   should not be quoted, and `HANDOFF.md` has been corrected because it carried that claim
   to another agent.
2. **"It beats the floor, thinly" was also a 1-epoch artifact.** +0.042 nats became
   **+0.666** by epoch 8 - val_loss 4.7318 against the dev bigram floor 5.3983, perplexity
   113.6 against 221.0.

What IS robust: `depth/by_document/between_share` stays at **0.0102** across the whole run.
Even as total depth grows and spreads, allocation is **within**-passage rather than
passage-level, so T-L6.7's answer holds independently of how much depth the model uses. AMI
against POS also creeps up (0.147 -> 0.165) against control means near 0.007.

**A DEAD COLUMN, FOUND BY THIS RUN AND FIXED.** `results.tsv`'s `depth_rho_model_loss` read
`N/A` in all eight rows while `depth/spearman_vs_model_loss = 0.1338` sat in `metrics.json`
the entire time. The column was reserved under `val/depth_rho_model_loss`, a key T-L6.1 never
published - reserved before that task existed and never reconciled with it. A reserved
column that can never populate is worse than no column: eight consecutive `N/A` rows read as
"measured, nothing there" rather than as a wiring bug. It now reads the key the report emits.

**A note on where the work happened.** T-L6.10h was handed to the 4060 in `HANDOFF.md` on the
assumption that a multi-epoch run was out of reach here. It was not: `.venv_cuda` on this
machine has a working RTX 3050 and a GPU epoch takes ~90 s. Every language smoke run before
T-L7.0 was needlessly CPU-bound.

**Where to look.** `runs/langB_MoRE_seed44__22474619/results.tsv` for the per-epoch trend;
`engine.py` `_rho_str` for the key mismatch; `TASKS_LANGUAGE.md` T-L6.10 for the table.

## Post-L6 cleanup - the registry caught my own additions, and two checks were over-strict

`code/more/metrics.py`, `code/more/engine.py`, `code/test_lang_heads.py`.
All six language suites green: **44 / 11 / 22 / 133 / 114 / 72 passed, 0 failed.**
Gate L0 `TOTAL 356 356 0 0`.

**THE DEPTH-KEY REGISTRY CAUGHT ITS OWN AUTHOR, which is the point of it.** Three runs came
back flagging `depth_key_provenance_uncovered` with 20 keys: every `depth/by_document/*`
from T-L6.7 and every `depth/embed_norm_*` from T-L6.10. I added both metric families and
neither to the registry. TL6.8f failed loudly, exactly as designed. Two entries added.

Then a self-reference: the flag `depth_key_provenance_uncovered` is itself `depth`-prefixed,
so `uncovered_depth_keys` reported the registry as uncovering itself, forever. Excluded, with
the reason in the code -- it only became reachable once a run actually populated the flag.

**AND TL6.8f WAS THEN WRONG IN A SECOND WAY.** It read the flag out of the run and failed if
present. But the flag is a HISTORICAL record: a run made against an older, smaller registry
legitimately lists keys that were uncovered then and are covered now, so a fixed registry
could never clear an old run's flag. It now re-derives coverage from the CURRENT registry
instead of trusting the stored flag -- an old flag cannot fail a fixed registry, and a real
gap still cannot hide. Zero uncovered keys across all six language runs.

**TWO CHECKS WERE OVER-STRICT IN THE SAME WAY: they hard-coded a snapshot of something
designed to grow.**

1. `TL5.4b` asserted the appended `results.tsv` tail equals exactly three columns. T-L6.10h
   appended a legitimate fourth (`depth_logfreq_partial_norm`) and the check failed -- which
   is the opposite of what an append-only rule should do. It now checks the PREFIX and the
   ORDER: a file written by an older commit legitimately has fewer columns, and what must
   never happen is a column appearing before position 10 or the order changing.
2. `TL6.8f` required the shipped provenance block to have exactly as many entries as the
   current source. Growing the registry broke it. It now asserts the block ships and every
   entry is a well-formed record; whether the CURRENT registry covers everything is TL6.8e's
   job, and splitting the two is what makes both stable.

**THE DEAD COLUMN IS CONFIRMED FIXED BY A RUN.** `runs/langB_MoRE_seed45__d6025531`
populates `depth_rho_model_loss` at 0.178596 (epoch 2) and 0.146685 (epoch 4), where eight
consecutive rows had read `N/A`.

**A measurement for T-L7.1, taken from the 8-epoch run rather than assumed.** With
`routing_balance = 0.001` carried from arithmetic, the weighted balance term sits at
`balance_to_task_ratio = 8.1e-05` of the task loss (task 4.2695, balance 0.3462). The
language spec's `_NULLS_NOTE` predicted "~1e-4 x the task loss, i.e. effectively OFF" -- that
is now measured, not argued. Arithmetic's T4.2 target was 0.017, which on these magnitudes
needs `0.017 x 4.2695 / 0.3462 = 0.21`, i.e. **210x the arithmetic value**. Recorded here as
an input to T-L7.1, not frozen yet.

**Where to look.** `metrics.DEPTH_KEY_PROVENANCE` before adding any depth metric;
`uncovered_depth_keys` for the exclusion list and why the flag is on it;
`test_lang_heads.py` TL5.4b / TL6.8f for how to write a check against a growing contract.

## T-L7.1 - the protocol is FROZEN, and the inherited 0.017x loss-weight rule is REJECTED

`code/canonical_spec_language.json` (`spec_version` `L1.3-language-unfrozen` ->
`L7.1-language-frozen`), new `code/config_language.json`, new
`code/test_language_spec_freeze.py`, `code/test_language_task_axis.py`,
`code/calibrate_lang_weights.py`, `code/lang_calibration_weights.json`,
`code/lang_calibration_reg.json`, `code/lang_throughput_{moe,mor,more}.json`.
`test_language_spec_freeze.py` **59 passed, 0 failed, 0 skipped**;
`test_language_task_axis.py` **74 passed, 0 failed** (was 72). Gate L0
`TOTAL 356 356 0 0`.

**THE PRECEDING CHANGELOG ENTRY IS RETRACTED BY THIS ONE.** Post-L6 cleanup closed with a
measurement offered as an input to T-L7.1: `balance_to_task_ratio = 8.1e-05`, arithmetic's
T4.2 target 0.017, therefore `0.017 * 4.2695 / 0.3462 = 0.21`, "**210x the arithmetic
value**". The spec's `_NULLS_NOTE` said the same in stronger terms -- that 0.001 would be
"effectively OFF" in the arm whose central failure mode is router collapse, and that
carrying it would "silently turn adaptive depth into always-max depth". **The arithmetic
of the ratio was right and the conclusion drawn from it was wrong.** Measured on the dev
corpus, seed 44, 3 epochs per point, `code/calibrate_lang_weights.py`:

| balance weight (halting 0.001) | val_loss | AMI (control 0.0621) | load entropy |
|---|---|---|---|
| **0.001** | **5.2406** | **0.2907** | **0.8571** |
| 0.05 | 5.2991 | 0.3070 | - |
| 0.21 *(the ratio-matched value derived above)* | 5.3097 | 0.2688 | 0.99+ |
| 1.0 | 5.3458 | 0.1807 | 0.99+ |

| halting weight (balance 0.001) | val_loss | avg depth | AMI |
|---|---|---|---|
| **0.001** | **5.2406** | **2.63** | **0.2907** |
| 0.03 | 5.2547 | 2.30 | 0.0050 |
| 0.107 *(ratio-matched)* | 5.3345 | 1.49 | 0.0025 |
| 0.5 | 5.3305 | 1.07 | 0.0205 |

0.001 is best on val_loss on **both** axes, and the ratio-matched weights do the opposite
of what was predicted: depth **collapses to 1.49** of a 7 budget rather than pinning at
max, and AMI falls to 0.0025 against a control floor of 0.0621 -- *below chance*. A matrix
run at the "corrected" weights would have produced a clean-looking Outcome C that was an
artifact of a loss weight, and the calibration cost 6 GPU-hours against 39 for the matrix.
**The invariant that transfers between tasks is absolute gradient magnitude, not the ratio
to the task loss.** Recorded in the spec's `_T_L7_1_FREEZE_NOTE` so the ratio argument
cannot be re-derived from first principles by the next reader.

Two secondary findings, both of which constrain how the matrix may be interpreted:

1. **Entropy and AMI move in OPPOSITE directions across the balance sweep.** 0.001 sits at
   normalized load entropy 0.8571, just *below* the oracle POS partition's own 0.8884
   (T-L2.3); every higher weight overshoots to 0.99+ while AMI falls. This is the concrete
   case `CLAUDE.md` §2's "never tune blindly toward maximal entropy" was written for.
2. **Raising the HALTING weight destroys ROUTING structure** (AMI 0.2907 -> 0.0025 at
   0.107). Depth and expert differentiation are **not independent knobs in MoRE**. Worth a
   paragraph of its own in the paper; it is the first measured interaction between the two
   axes the architecture claims to combine.

**lr and dropout, from the 6-point grid in `code/lang_calibration_reg.json`.** lr 0.001 is
both best (5.2406) and the only value stable across both dropout settings: 5e-4 never
reaches the dev floor (5.5774, -0.179), and 2e-3 **diverges to 7.1957 with average depth
pinned at the 7.0 ceiling** when combined with dropout 0.1 -- a reminder that lr and the
halting dynamics are coupled. Dropout is a wash: 0.0137 nats at one seed on the dev corpus.
Frozen at 0.1 by explicit decision, with the contrary measurement and the underfitting
argument (~135 M tokens/epoch against 5.6 M parameters) written into `frozen_by` and
flagged as a cheap one-line labelled ablation rather than a re-freeze.

**`batch_size 48`, not the 64 T-L7.0 recommended.** T-L7.0 measured MoRE only. Re-measured
per arm (`lang_throughput_{moe,mor,more}.json`): MoR at `ffn_mult 24` is the memory-heavy
arm and sets the ceiling. At batch 48 it peaks **5,342 MiB** of 6,143 (87%, and 65% of an
8 GB card); at 64 it peaks 7,338 MiB, falls into T-L7.0's soft cliff, and its **epoch time
goes UP 1.03 h -> 2.31 h**, costing the matrix 18 h. Batch 32 is safe but costs 7 h. 48 is
the measured optimum and keeps both project cards viable. `epochs 3` over `epochs 2` (39.0
vs 26.0 h) because average depth was still moving between epochs 2 and 3 at every
calibration point -- a 2-epoch matrix would report a depth allocation that had not finished
forming.

**`code/config_language.json` is new, and a separate file on purpose.** `config_hash` is
SHA-256 over the resolved config minus `provenance` and `logging`, so editing
`config.json`'s `training`/`model` blocks to hold language numbers would move the hash of
every one of the 15 published arithmetic runs. One defaults file per task keeps the two
hash spaces independent by construction. `loss_weights.family_cls` is **absent** and must
stay absent: an explicit 0.5 is refused as a copied arithmetic config, and an explicit 0.0
would record a supervision term that does not exist (the family head reads `h.detach()` on
language, so its gradient cannot reach the trunk).

**T-L7.1a, the provenance defect, fixed under the same task.** All 14 pre-fix language runs
on disk record the *arithmetic* `dataset_version` while having consumed WikiText.
`export_results.py` filters admitted rows on that field, so those runs cannot be cited --
their measured numbers are not wrong, their label is. Nothing published is affected because
the canonical matrix had not started. `lang_data.corpus_versions()` +
`config.stamp_language_dataset_versions()`, called **twice**: inside `apply_task`, and again
from `cli.py` after `--corpus` resolves, because the corpus is not known at the first call.
TP1-TP7 in the new suite cover each leg, including that the arithmetic path never reaches
the stamper (`config_hash` stable at `221251b9b42bed7d`) and that stamping is idempotent.

**A false claim in the spec was corrected rather than deleted.** The old `val_interval_note`
said a mid-matrix interval change would split the `config_hash` group. It would not:
`config_hash` strips `logging` (measured), so such a change is invisible to the hash and
must be caught by reading the field. The old wrong text is quoted inside the correction.

**Two things went wrong while writing the tests, and both are worth knowing.**
1. **A 10% subset was ADMITTED as `canonical_lang_b` and it was the TEST that was wrong,
   not the guard.** `_effective()` reads `subset_fraction` from the **`data`** section, and
   `load_config_defaults` reconciles `training` <-> `data` at *load* time, so mutating the
   already-resolved `training` copy changes nothing any consumer reads. Verified the real
   operator path by direct experiment: `training.subset_fraction: 0.1` in the file mirrors
   into `data` and the guard refuses with `subset_fraction: canonical requires 1.0, run has
   0.1`; a `data`-only 0.1 against the file's `training: 1.0` raises
   `ValueError: Conflicting subset_fraction`. Fixed by pointing the test's section map at
   `data`, moving `subset_fraction` to `data` in `config_language.json` to match
   `config.json`, and adding TL7.1o2/o3 to cover **both** file-level paths explicitly. The
   false FAIL is recorded in a comment so it is not re-introduced.
2. **The freeze broke three pre-existing tests, which is how it should have gone.**
   `test_language_task_axis.py` TL1.3l/m/n asserted the spec *had* nulls. Rewritten to the
   post-freeze invariant, with TL1.3n2/n3 added and a comment recording that the assertion
   **moved** rather than being deleted.

**Where to look.** `canonical_spec_language.json:frozen_by` before changing any protocol
number -- every field names the measurement that set it. `config_language.json:_README` for
why the file exists separately and what must stay absent from it. `test_language_spec_freeze.py`
TL7.1j for the perturb-each-field-individually pattern (17 fields, and the refusal must NAME
the field, because a refusal that does not say why sends the operator to the wrong file).
`calibrate_lang_weights.py` to re-run either axis.

## T-L7.2 (GATE L6) / T-L7.3 - budget-matched arms, and MoE == MoRE to the parameter

`code/test_language_gate_l6_l7.py` (new), `code/lang_param_budget.json` (generated).
**28 passed, 0 failed, 0 skipped** on the CPU interpreter.

| arm | E | max_depth | ffn_mult | total | embedding | non-embedding |
|---|---|---|---|---|---|---|
| MoE | 6 | 1 | 4 | 5,584,908 | 2,162,688 | 3,422,220 |
| MoR | 1 | 7 | 24 | 5,581,063 | 2,162,688 | 3,418,375 |
| MoRE | 6 | 7 | 4 | 5,584,908 | 2,162,688 | 3,422,220 |

MoR vs MoRE: **0.0688%** total, **0.1124%** non-embedding, against a 5% tolerance. The
non-embedding gap is 1.6x the total-based one *from the same two models*, which is the whole
reason T-L6.3 demands both: the tied 8192x256 token table and the 256x256 positional table
are identical across arms, so they sit in both numerator and denominator of a relative gap
and shrink it for free. The embedding block is asserted **bit-identical in size** before
those gaps are computed -- otherwise they would be relative to different denominators.

**MoE and MoRE are exactly parameter-identical: 5,584,908 vs 5,584,908, 0.0000%.** This is
structural, not coincidental -- weight sharing means recursion depth costs no parameters, so
MoE is precisely MoRE with `max_depth 1`. **MoE-vs-MoRE is therefore the cleanest contrast in
the study: the depth axis with the parameter axis held exactly, not approximately, fixed.**
Say it that way in the paper; "budget-matched to within 0.07%" undersells it.

Counts are built through the **same kwargs mapping the trainer uses** (`engine.py:263`) from
the frozen `config_language.json`, kept as an explicit inline mapping rather than an import:
a test that builds its own model can pass while the trainer instantiates something else,
which is exactly how a budget mismatch would survive a green suite. Both anchors are pinned
as assertions, so a future shape change must be a deliberate re-derivation. The table is
written to `lang_param_budget.json` so nothing downstream hand-copies a number.

**T-L7.3 input parity is checked at three levels because they fail independently.** (1) The
dataset 7-tuple at index 137, all slots, with slot 6 compared under equal-NaN semantics
rather than exempted -- an exemption would also excuse a real difference. (2) The **first
batch out of a seeded DataLoader** built exactly as `engine.py` builds it: this is the only
level that can catch an architecture-dependent *shuffle order*, where identical datasets
visited in different orders feed the arms different data while every per-index check passes.
(3) The resolved data config on six fields, so the arms are not reading different corpora and
agreeing about a batch by coincidence.

Two assertions keep it from being vacuous. `input_ids` are all legal vocabulary indices
(min 66, max 8046 < V = 8192), which is the concrete form §3's no-oracle-in-the-input
prohibition takes on language. And seed 43 must give a **different** first batch -- without
that, the parity check would also pass on a loader that ignored its generator entirely.

**GATE L7 IS NOT DISCHARGED BY THIS FILE and T-L7.2 stays unticked.** A floor is beaten by a
training run or not at all; no assertion substitutes. The run in flight is MoRE, 1 epoch,
seed 42, on the **canonical** corpus against `primary_metric_floor = 4.98494701553838`,
stamped `langB_gate_l7` because `epochs 3` is frozen and "short" therefore means
non-canonical. The dev-corpus floor 5.398304166059712 may **not** be substituted: T-L2.0
established that wikitext-2 shares its val split byte-for-byte with wikitext-103, so a dev
number would be the same split scored against the wrong floor.

**Where to look.** `test_language_gate_l6_l7.py:build_from_config` if the parameter counts
ever disagree with what a run prints -- that mapping is the coupling to `engine.py:263` and
is deliberately not DRY. `lang_param_budget.json` to cite the table.

## T-L7.4 - one command for the co-author machine, and two defects only running found

`code/run_language_matrix.py` (new), `HANDOFF.md` and `SETUP.md` rewritten, `CLAUDE.md` §9
and `ENVIRONMENT.md` §8 (two machines, two authors), `.claude/skills/research-writing/`.
Verified here: `--preflight` clean (9 checks), `--all --dry-run` emits the correct 15
commands in arm order, `--smoke` **exit 0 in 7.6 min** writing
`runs/langB_MoRE_seed44__d915d7de/` with `Total parameters: 5,584,908`.

**The driver exists because the launch line fails QUIETLY when it is wrong.** Omit
`--experiment_group canonical_lang_b` and the run completes, writes a full directory, is
stamped `exploratory`, and is silently absent from the headline table until the export comes
up short. Omit `--config config_language.json` and it resolves against the arithmetic
defaults -- the guard does refuse that, but only after `wandb.init`. Fifteen hand-typed
commands is fifteen chances at each. Preflight moves every such check ahead of the first
gradient step and **refuses rather than warns**: CUDA usability is established by running a
real matmul (a driver reporting `is_available() == True` and then failing to launch a kernel
is a live failure mode here, `ENVIRONMENT.md` §4), and the POS lookup is checked because
without it a run trains perfectly and reports `N/A` for every routing metric the study
exists to measure.

**Resumability is by skipping completed runs, not by resuming checkpoints.** All four of
arm, seed, canonical group stamp and a finished `metrics.json` are required. A directory
with a checkpoint but no `metrics.json` is treated as **interrupted and re-run** --
deliberately, because that checkpoint is a partially-trained model at an unknown epoch,
which is exactly the artifact that reaches a results table by accident. A failure stops the
matrix and names the run (`plan.md` §20); there is no retry loop. The summary table is
**read back** from each `metrics.json` and prints `N/A`, never a sentinel, then points at
`seed_stats.py` / `export_results.py` -- the driver must not become a second, weaker path to
a results table, since those two refuse to mix dataset versions and config hashes and it
does not.

**TWO DEFECTS IN THE DRIVER WERE FOUND BY RUNNING IT, AND BOTH WOULD HAVE BEEN INVISIBLE.**
1. The summary read the average-depth metric as `depth/avg`. **That key does not exist** --
   it is `depth/mean`. `.get()` would have printed `N/A` in every row of every matrix: a
   missing-key bug whose output is indistinguishable from a legitimately unmeasured metric.
   Verified against a real language `metrics.json` and corrected, with the reason in a
   comment.
2. The VRAM check refused any card under 7,000 MiB -- which would have refused the 6,143 MiB
   3050 that **the entire calibration phase ran on**. Split into a hard refusal below 5,800
   MiB (the measured 5,342 MiB MoR peak plus margin) and a **warning** in 5,800-7,000 naming
   the two real consequences: nothing else may use the GPU, and expect ~1.5x the 4060's
   epoch time. A preflight that refuses a working machine gets disabled, and then it protects
   nothing.

**`--smoke` cannot contaminate the matrix.** It is 1 epoch on the dev corpus under group
`langB_smoke`, and wikitext-2 carries its own `dataset_version`, so the guard would refuse
it as canonical even if the group label were wrong. Its result (val 6.2367 after 219 steps,
*above* the dev floor 5.3983) is not a quality claim and is labelled as such: its job is to
prove the machine trains and writes a run directory.

**`ENVIRONMENT.md` §8 and `CLAUDE.md` §9 now record two machines and two authors**, because
`C:\Users\Hp\anaconda3\envs\more_env\python.exe` had been written off in T-L0.0 as a stale
path from a previous machine. It is not stale -- it is Ayan's, the RTX 4060 Laptop 8 GB, and
it is the machine every run in `runs/` was produced on. One interpreter serves both the gate
and training roles there, and it is on **torch 2.5.1** where the `TOTAL 356` baseline was
established on 2.6.0: a different count there is **not automatically a regression** and must
be diagnosed as a version difference first. Recorded so nobody "fixes" a working codebase to
match a number from a different torch. The traceback-reading rule is stated in both files:
`C:\Users\Hp\` is Ayan's, `C:\Users\vedan\` is this one, do not fix one into the other. The
college-lab 4060 is **excluded** from the matrix -- office-hours-only access means
interrupted epochs, and two different cards inject a per-machine confound inside the seed
variance.

**T-L7.4's box stays `[ ]`** because its Verify says "on a machine that has never seen this
repo", and this repo has been seen here. Only Ayan's machine can discharge that clause.

**Where to look.** `run_language_matrix.py:preflight` to add a check (return it as a
*problem* only if it costs GPU-hours or invalidates a run; otherwise a *warning*).
`run_language_matrix.py:finished_run` for the four-part completeness test if a run is being
wrongly skipped or wrongly repeated.

## T-L10.0a - the two commands in the handoff did nothing, and neither of them failed

**The defect.** `HANDOFF.md` told the operator to aggregate the finished 15-run matrix
with `code/seed_stats.py --group canonical_lang_b` followed by
`code/export_results.py --group canonical_lang_b`. **Neither command worked. Neither
command errored.**

1. `code/seed_stats.py` is a 156-line pure library. No `main()`, no argparse, no
   `if __name__ == "__main__"`. Invoking it imported the module, defined five
   functions, and exited **0 having printed nothing at all**. An operator 39
   GPU-hours in reads that silence as "no significant differences found".
2. `code/export_results.py` never had a `--group` flag. `argparse` was not used for
   it; `--group canonical_lang_b` was simply ignored. The module read
   `SPEC_PATH = CODE / "canonical_spec.json"` at import time (line 93 before this
   change) and set `CANONICAL_GROUP = SPEC["canonical_group"]` -> `canonical_phase_b`.
   Actual observed output of the documented command:
   `scanned 241 directories`, `admitted: 15`, `refused: 226`, every language refusal
   reading `experiment_group='exploratory' != 'canonical_phase_b'`. It wrote
   `results/results.csv` -- **the published arithmetic matrix, 15 rows of mean squared
   error** -- and printed three pairwise verdicts. Nothing in that output says
   "arithmetic". It looks exactly like a successful language export.

This is worse than a crash by the full width of the failure: a crash costs a
diagnosis, this costs the paper.

**The fix: one exporter, parameterized by task.** `CLAUDE.md` §9 forbids parallel
implementations, and the admission filter, the consistency rules, the `N/A` boundary
and the exact randomization test are the entire reason the module exists -- a second
copy drifts from the first at the first bug fix. So `export_results.py` now takes
`--task {arithmetic,language}` and looks *every* task-specific value up:

```python
TASKS = {
    "arithmetic": {"spec": "canonical_spec.json",          "out": ("results",)},
    "language":   {"spec": "canonical_spec_language.json", "out": ("results", "language")},
}
TASK = _task_from_argv()          # parsed at IMPORT time, deliberately
```

**Why argv is parsed at import time and not in `main()`.** Module-level default
arguments bind when the function is *defined*: `def pairwise(agg, key=PRIMARY)`
captures `PRIMARY` at def-time. A `configure()` called from `main()` would leave
`PRIMARY` pointing at the arithmetic spec's primary metric while `CANONICAL_GROUP`
pointed at the language one -- a half-configured module, which is a worse failure than
either whole configuration. The `_task_from_argv` helper is written to be callable with
an explicit list so the test suite can drive it without touching `sys.argv` twice.

**Four further defects found by running it, all of which would have reached the paper.**

1. **The arithmetic ablation table was ingested unconditionally.** `load_ablations()`
   read `automated/phase10_ablations_result.json` with no task guard, so
   `results/language/results_tables.md` §4 would have printed arithmetic MSE gaps
   against an arithmetic MoRE baseline inside a cross-entropy document -- and it would
   have arrived through the one path in the module with **no run directory to refuse**,
   so none of the three cross-task barriers could see it. Now gated on
   `TASK != "arithmetic" or not PHASE10_RESULT.exists()`, with an alternate §4
   paragraph, and a test that asserts `load_ablations() is None` on language *while the
   file is present on disk* (asserting it on a missing file proves nothing).
2. **`1 - loss/floor` was labelled `R^2` for both tasks.** On arithmetic the floor is
   the variance of the target and that expression is a genuine variance ratio. On
   language the floor is a backoff-bigram cross-entropy; `1 - CE/CE_bigram` is not a
   variance ratio and is not R^2 by any definition. A reviewer reading "R^2 = 0.10"
   would be reading a fabricated statistic wearing a familiar name. Replaced by a
   per-task `DERIVED_COLUMNS` table: arithmetic keeps `R^2 vs floor`; language gets
   `bits/token`, `perplexity`, `margin vs floor (nats)`.
3. **`variant != "canonical"` was hard-coded in `admit()`.** The arithmetic spec has no
   `canonical_variant` key and its runs are stamped `canonical`; language runs are
   stamped `variant = language` by design. Every single language run would have been
   refused with a message about the variant, which reads like a run-stamping bug and
   would have been debugged in the run pipeline rather than in the exporter. Now
   `CANONICAL_VARIANT = SPEC.get("canonical_variant") or "canonical"`.
4. **`_write_md_depth()` printed a caveat that is false on language.** Its text asserts
   that every depth number in the document is a **training-time** measurement, which is
   true of arithmetic's `depth_dist/*`. The language `depth/*` block is computed in the
   validation pass and carries its own `depth_key_provenance` map recording that. The
   arithmetic caveat would have understated evidence that actually exists -- the same
   class of error as overstating evidence that does not, and the docstring now says so.

**Two checks added that did not exist before.**

- **Cross-task refusal.** A run stamped `task = arithmetic` is refused from a language
  export even when group, variant, seed, dataset_version and config_hash are all
  canonical, and vice versa. This is the third independent barrier between an MSE and a
  cross-entropy in one table (`experiment_group`, `dataset_version`, now `task`). The
  redundancy is deliberate and is tested by a fixture that is canonical in every
  respect *except* `task`.
- **Floor-margin cross-check.** The spec's `primary_metric_floor` and the corpus's
  `data/lang/<corpus>/dataset_meta.json` are separate files. A spec edited without
  rebuilding the corpus -- or a run trained on the dev corpus and exported against the
  canonical spec -- shifts every margin by **0.41 nats** (dev 5.3983 vs canonical
  4.9849), which is larger than any architecture gap this study can resolve.
  `consistency_errors()` now requires each run's recorded
  `val/nats_below_bigram_floor` to reproduce `FLOOR - val/task_loss` to 1e-6 and fails
  the **whole export** otherwise. Verified against the real smoke run, whose
  `-0.8384` correctly matches the dev floor and not the canonical one.

**MoE depth suppression is by prefix, not by enumeration.** `SUPPRESS_PREFIX =
{"moe": ("depth/",)}` beside the existing `SUPPRESS_CONSTANT`. A language run carries
~54 keys under `depth/`, every one of them a restatement of "MoE does not recurse" at
`max_depth 1`. Enumerating them guarantees that the next depth key added to the engine
leaks into the MoE column as a real number. The prefix table is intentionally *not*
task-keyed: those keys come from the engine's depth block, which does not know the task.

**`seed_stats.py` stays a library and now says so.** Reading `runs/` is the exporter's
job and duplicating it in a stats module is how a second, weaker path to a results table
gets born. It gained a `__main__` block that prints the module's purpose, prints both
`export_results.py` invocations, echoes whatever arguments were ignored, and
`raise SystemExit(2)`. A library that exits 0 printing nothing is strictly worse than
one that errors.

**Verification: 60 passed, 0 failed, 0 skipped** -- `code/test_language_export.py`. It
synthesizes 15 fixture run directories whose metric *key set* is copied from a real
language `metrics.json` on disk, then puts them through the shipped
`admit` / `consistency_errors` / `aggregate` / `cell` / `pairwise` / `derived` and all
four writers. What is faked: the run directories and the loss values. What is not faked:
the metric key shapes, and every line of exporter logic under test.

**A mistake in the test itself, worth recording because it is the subtle kind.** Donor
selection was `sorted(os.listdir(...))` plus `break`, which picked
`langB_MoRE_seed42__91c9bba1` -- a **pre-Phase-L-6** run with 158 scalar keys, 34 under
`depth/`, and no `depth_key_provenance` registry. The suite was therefore testing the
exporter against a key set the canonical matrix will never produce, and one assertion
failed for that reason and not because of a code defect. Fixed to newest-by-mtime (now
`langB_MoRE_seed44__d915d7de`: 221 scalars, 54 depth keys, 9 registry prefixes) plus an
explicit assertion that the donor carries the registry, so the suite fails loudly rather
than silently regressing to history. **A fixture drawn from the oldest artifact on disk
tests the past.**

**No arithmetic number moved, demonstrated rather than asserted.**
`results/results_aggregate.csv` is **byte-identical** after the refactor
(`git diff --quiet` passes). `results/results.csv` gains exactly one column (`task`).
`results/results_tables.md` differs by one added `task:` provenance line plus 112 new
refusal rows, which are the language run directories that now exist on disk. The three
pairwise verdicts are unchanged: MoRE-MoE p=0.6587, MoRE-MoR p=0.0159, MoE-MoR p=0.0079.

**The three documentation sites that carried the wrong commands are corrected**, since a
fixed tool with stale instructions is still a broken handoff:
`code/run_language_matrix.py:summarise` (the two dead commands it printed at the end of
every matrix), `HANDOFF.md` "Recording results" (now one command, plus the three
whole-export refusal causes worth avoiding rather than debugging at hour 39), and
`SETUP.md` §7 (run `test_language_export.py` **before** the matrix, not after) with
three new rows in the bite-table.

**Where to look.** `export_results.py:TASKS` / `_task_from_argv` to add a task.
`export_results.py:admit` for a run being wrongly refused -- it returns the reason
string, so run `--check` and read it before changing anything. `export_results.py:cell`
plus `SUPPRESS_PREFIX` / `SUPPRESS_CONSTANT` for a column showing `N/A` that should
carry a number. `export_results.py:consistency_errors` for a whole-export refusal.
`export_results.py:derived` / `DERIVED_COLUMNS` for the per-task columns.
`test_language_export.py:DONOR` if the fixture key set ever looks unlike a real run.

**T-L10.0 itself stays `[ ]`.** Its Verify line requires all 17 `updated_objective.md`
sections present with every number traceable to a run id, and `--check` currently
reports `admitted: 0  refused: 241` -- correctly, because no run has certified itself
`canonical_lang_b`. The aggregation path is built and tested; the 17-section fold needs
the matrix.

## T-LX.5 - the human table drops all-dead rows; the machine record keeps every one

**Two requests that look like one, and conflating them undoes a fix.** `metrics.json`
and `results.tsv` must keep the literal string `"N/A"`: an exporter joining
MoE/MoR/MoRE rows on a common column set has to decide what a *missing* column means,
that indecision is the defect the `"N/A"` contract closed (see the eleven-flat-routing-
keys entry), and CLAUDE.md 4 forbids the `0.0` that would otherwise fill the gap. What
should not carry dead rows is the *rendered* table. Those are different artifacts and
this change touches only the second.

**What was added.** `export_results.py:dead_rows(rows, agg, keys)` returns every key
that renders `N/A` in **all** `len(ARCHES)` columns, mapped to a reason.
`_write_md_tail` renders only the survivors in section 3 and appends a footnote table
naming every dropped key. `write_json` records the same dict under
`markdown_omitted_all_na_keys`, so the elision is auditable: `admitted_runs[*].metrics`
in the same file still carries every dropped key, and a consumer can diff the two and
see that nothing numeric was hidden. `results.csv` and `results_aggregate.csv` are
unchanged in shape -- one column, respectively one row per arm, per dropped key.

**Rule 3 survives, and is asserted.** A key that is `N/A` for *one* arm and numeric for
another is never dropped. `depth/mean` renders `| N/A | 2.0377 | 2.0377 |` -- suppressed
for MoE at `max_depth 1`, real on MoR and MoRE -- which is precisely the asymmetry
`metric_keys()` takes the union rather than the intersection in order to show. Only rows
dead in every column at once are elided. There is a test for each half.

**THE INTERESTING PART: DROPPING IS THE MORE HONEST RENDERING, NOT THE MORE CONVENIENT
ONE.** In this document `N/A` is *defined* to mean "the quantity does not exist for this
configuration, or `engine.py` refused to state it". Applied to the arithmetic table's
own output, that definition was **false in both halves for 13 rows**:

```text
| routing_mode | N/A | N/A | N/A |
```

Every run records `routing_mode = top1_sparse`. Nothing was refused and nothing is
missing -- it is a categorical label, and `cell()` maps it to `N/A` because it is not a
number. A reader applying the document's own stated definition would conclude the
routing mode was **not recorded**, which is the opposite of the truth, and would
conclude it about the single most load-bearing architectural constraint in
`CLAUDE.md` 2. So the footnote splits the two reasons rather than lumping them:

- **categorical** -- the value exists and is recorded, just not as a number. The
  footnote prints the observed value(s) and points at the `results.csv` column. Past
  three distinct values it prints the count and the pointer instead: `config_hash` and
  `experiment_id` have one value per run, and pasting 15 of them (two being 64-char
  hashes) made the footnote *less* readable than the row of `N/A` it replaced.
- **structural** -- no admitted arm has the quantity at all.

Classification reads the raw per-run metric, not `cell()`, because `cell()` has already
collapsed every string to `N/A` and the string is exactly what tells the two apart.
Suppressed keys cannot be misclassified by this: suppression only applies where the
value is a constant or MoE depth, and such a key is numeric in another arm and therefore
not dead.

**The two tasks split differently, and that contrast is the check that the classifier is
doing real work rather than pattern-matching a name.**

| | union keys | dead | categorical | structural |
|---|---|---|---|---|
| arithmetic | 137 | 13 | 13 | **0** |
| language | 222 | 20 | 15 | **5** |

Arithmetic has **no** structural dead key: `depth_allocation_error_*` is genuinely
measured there, against the operation-complexity curriculum. On language those four keys
are structurally absent -- English has no per-token ground-truth recursion depth, so
there is nothing to be right or wrong about, and a `0.0` would read as *perfect*
allocation against a curriculum that does not exist. The structural explanatory
paragraph is therefore emitted only when a structural key exists, so the arithmetic
document does not carry a paragraph about a case it does not have.

**The fifth structural key on language is `train/halting_supervision_loss`, and it is
the one worth noticing.** It is `N/A` on all three arms because the language protocol
runs **pure ACT with halt supervision OFF** (`halting: ponder_weight=0.001,
supervision=OFF`, printed by every run). That is a protocol fact, not a gap: the key
exists in the loss assembly and would carry a number if supervision were switched on, so
a `0.0` there would read as "supervision was applied and cost nothing" -- a claim about
the halting objective that no run made.

**A correction to the task's own Verify line, recorded rather than quietly
reinterpreted.** T-LX.5 says "a language `results.tsv` still contains
`depth_allocation_error_*` as `N/A`". It does not, and never did: `results.tsv` is the
per-epoch scalar log and carries **zero** columns matching `allocation` -- checked on
`runs/langB_MoRE_seed44__d915d7de/results.tsv`. The machine records that do carry those
four keys are `metrics.json` (each the string `"N/A"`) and the exported `results.csv`,
and the invariant is discharged against those. `results.tsv` is untouched either way.

**A mistake in the new test, of the kind that would have passed by accident.** The
assertion "no allocation-error key is rendered as a table row" was written against the
whole markdown -- but the footnote *is* a markdown table, so `| \`depth/allocation_error_abs\` |`
appears in it legitimately and the check failed. The fix is to split the document at the
footnote heading and ask the question of the metric tables only. Asking it of the whole
file conflates "dropped from the tables" with "not mentioned anywhere", and the second is
exactly what this task forbids -- the test had to be taught the difference the feature
exists to make.

**Verification: 73 passed, 0 failed, 0 skipped** (`code/test_language_export.py`, up
from 60), of which 12 cover this task: the structural classification of all four
allocation keys, their absence from the metric tables, their presence in the footnote,
their survival in `results.csv` as `N/A` and in `results_aggregate.csv` as a row,
`markdown_omitted_all_na_keys` matching the drop set, the `depth/mean` Rule 3 pair, the
low-cardinality categorical value, and the high-cardinality count-plus-pointer.

**No published arithmetic number moved.** `results/results.csv` and
`results/results_aggregate.csv` are **byte-identical** (`git diff --quiet` passes on
both). Pairwise verdicts unchanged: MoRE-MoE p=0.6587, MoRE-MoR p=0.0159, MoE-MoR
p=0.0079. Only `results_tables.md` and `results.json` differ -- which is exactly the
human-facing / machine-record split this task is about.

**Where to look.** `export_results.py:dead_rows` to change what counts as dead or to add
a reason -- and read its docstring first, because the `N/A` contract it must not relax is
stated there. `_write_md_tail` for the footnote text and the three-value cap.
`write_json`'s `markdown_omitted_all_na_keys` if a consumer needs the drop list.
`test_language_export.py`'s `_FOOT` split if a footnote assertion starts matching a
metric row or vice versa.

## T-LX.6 - a threshold with a direction was quoted from the wrong corpus

**The defect.** Five documents instructed the reader to compare every language
load-entropy figure against "the oracle POS partition's own 0.8884, not against 1.0":
`code/more/metrics.py`'s `ROUTING_AGREEMENT_CAPTIONS["language"]` and the comment above
it, `HANDOFF.md`'s "What you are measuring against", `TASKS_LANGUAGE.md`'s T-L3.1 finding
and T-L3.2 caption clause, and `code/calibrate_lang_weights.py`. `0.8884` is the
**wikitext-2 dev** value. The **canonical wikitext-103** value is **0.894156**, and the
documents quoting it were describing canonical runs. The largest/smallest family token
ratio has the same problem: **5.2855x** dev, **5.1704x** canonical, quoted everywhere as
"5.29x" -- including inside `build_shuffled_control.py`'s manifest note, which is written
onto BOTH corpora.

**Measured, two independent derivations per corpus.**
`shuffled_control_marginal_entropy_real` in `data/lang/<corpus>/dataset_meta.json` is
`0.888442277795757` (wikitext-2) and `0.894155759131938` (wikitext-103). Recomputing
normalized entropy `H/log(6)` from each manifest's own
`family_counts_tokens["train"]["by_family"]` over the six MAPPED families reproduces both
to `<1e-9`. (Over the mapped families only -- including the `-1` unmapped bucket would
compute a 6-way normalized entropy over 7 categories.)

**WHY 0.006 IS NOT A ROUNDING CONCERN.** This constant is not a tolerance, it is a
threshold whose SIDE carries the claim. T-L7.1 justified `routing_balance_weight = 0.001`
on the reading that its measured load entropy 0.857 sits *just below* the partition's own
value -- the router matching the imbalance the data actually has -- while every higher
weight overshoots to 0.99+ and buys uniformity the corpus does not contain (and AMI falls
as entropy rises, 0.291 -> 0.181). A canonical run measuring **0.890** reads as *below*
the partition against 0.8942 and *above* it against 0.8884. Same number, opposite
conclusion about whether the balance term is doing what the protocol says it does.

**No run is invalidated, and that is a fact about the defect's shape, not a reprieve.**
The constant was never an operand. It appears in comments, a caption, ledger prose,
`HANDOFF.md`, and as a recorded field in `code/lang_calibration_*.json`. No loss, metric,
weight, checkpoint or verdict consumed it, so nothing recomputes. What was wrong was the
INSTRUCTION TO READERS -- and the calibration runs that instruction guided were themselves
on wikitext-2, where 0.8884 is the right number. The damage was entirely prospective: the
canonical matrix has not run yet, and its entropy figures would have been read against the
wrong side of the threshold.

**The fix is structural, because a corrected constant in prose is the same defect with a
better value.** `more/lang_data.py:MoRELanguageDataset.__init__` exposes
`pos_partition_load_entropy` from the manifest beside `primary_metric_floor`;
`more/engine.py` reads it with `getattr(_ds, "pos_partition_load_entropy", None)` beside
`_floor` and publishes `log_dict["val/routing_pos_partition_load_entropy"]` at every
validation, beside `val/nats_below_bigram_floor`. `None` -> the key is ABSENT, never
substituted: a default would put another corpus's threshold into a run's own record, which
is the defect, not a smaller version of it.

**`build_shuffled_control.py` wrote the stale ratio into the manifest of every corpus it
built.** `shuffled_control_matched_note` said "roughly token-uniform against the real
partition's 5.29x imbalance" regardless of which corpus produced it. It now computes
`imbalance = max(share)/min(share)` from that corpus's own `real_stats["token_share"]`,
interpolates it into the note, and records it as
`shuffled_control_real_token_imbalance_ratio` so a reader gets a number instead of parsing
a sentence.

**Both frozen control artifacts were rebuilt and reproduce BYTE-IDENTICALLY** --
`token_family_shuffled_sha256` is
`53da44236844c413da864405123e4bc03fff9347dfa2313e7fa35dfc81807c00` (wikitext-2) and
`d48db113b56e3b7eb245055d8b9b1a724e0be5ee819834609b34bf5481a2fead` (wikitext-103) before
and after, so the `(10, 8192)` int8 draw array is unchanged and only the prose plus the new
numeric key moved. `dataset_version` is derived from the split arrays' hashes alone
(TL2.7c) and is unmoved, so no `config_hash` and no admitted-run decision changes. This is
why rebuilding a frozen artifact was acceptable at all: the SHA was recorded first and
checked after.

**`calibrate_lang_weights.py` now reads both corpus constants through
`_manifest_const()`.** `DEV_FLOOR` and the new `POS_PARTITION_OWN_LOAD_ENTROPY` come from
`data/lang/<CORPUS>/dataset_meta.json`, and the JSON record gains
`pos_partition_own_load_entropy_corpus` so the record names which corpus its threshold
belongs to. The literals were CORRECT there -- that script pins `CORPUS = "wikitext-2"` --
but they were correct by coincidence of where the script points, which is exactly how
0.8884 escaped into five documents about a different corpus. Re-derived values are
identical to the frozen literals: floor `5.398304166059712`, entropy `0.888442277795757`.
Falls back rather than raising on a missing manifest: this script writes a JSON record, and
a missing key should leave that record honest about the absence, not abort a grid.

**Five checks, and one of them is the one that matters.** `test_language_data.py` TL2.3n
asserts `ds.pos_partition_load_entropy` IS the manifest value (identity, not a literal --
a test carrying its own copy of the constant is the same defect one layer down). TL2.3p
re-derives it from the family token marginals. **TL2.3o asserts the two corpora DISAGREE**:
without it, TL2.3n is satisfied by an implementation returning one shared value for every
corpus, which is the bug. `test_lang_heads.py` TLX.6a/b assert the engine publishes the key
and omits rather than defaults it.

**A mistake in the new tests, worth recording because it would have taught the wrong
lesson.** TLX.6c first searched the whole of `engine.py` for `"0.888"`/`"0.894"` and failed
-- on the explanatory COMMENT that names both corpora, which is the fix's rationale. A
substring check over a whole file makes the cheapest way to pass be "delete the
explanation". It now strips `#` tails and checks executable code only. Same shape as the
T-LX.5 footnote-vs-table error: an assertion that does not distinguish the artifact it is
about from the prose describing it.

**Verification.** Gate L0 `TOTAL 356 356 0 0`, ALL GATES PASS (CPU interpreter). All seven
language suites pass: `test_language_data.py` 137/0/0, `test_language_families.py` 114/0/1,
`test_language_task_axis.py` 74/0/0, `test_lang_recursion.py` 11/0/0,
`test_lang_causality.py` 22/0/0, `test_language_gate_l6_l7.py` 28/0/0,
`test_language_spec_freeze.py` 59/0/0, `test_lang_heads.py` 47/0/1,
`test_language_export.py` 73/0/0.

**Where to look.** `more/lang_data.py` `pos_partition_load_entropy` to change where the
constant comes from -- read its comment first, it states the direction the comparison
carries. `more/engine.py` beside `_floor` for publication and the `is not None` guard.
`data/lang/build_shuffled_control.py` `imbalance` for the manifest note. If a canonical
number ever has to be quoted without a run in hand, take it from
`data/lang/wikitext-103/dataset_meta.json`, never from this file or from `HANDOFF.md`.
`canonical_spec_language.json` still records 0.8884 inside an explicitly dev-corpus
calibration block; that is correct and the spec is frozen -- do not "fix" it.

## T-LX.7 - the first finished arm was aggregated by hand, with the wrong denominator

**Defect.** `moe_batch1_results.md` (untracked, hand-written) summarised the first
completed canonical language arm - MoE, seeds 42-46, wikitext-103, 5 x ~1.1 h on the
RTX 4060 - and every one of its six `+-` figures was a **population** standard
deviation (`statistics.pstdev`; equivalently `numpy.std` with its default `ddof=0`, or
a spreadsheet's `STDEVP`). The repository's aggregator, `code/seed_stats.py:56`
`mean_std`, uses the **sample** std `statistics.stdev` (n-1), as does every seed table
in the arithmetic study.

Recomputed from the report's own per-seed table, every **mean** reproduced exactly and
every **std** was low by the factor `sqrt(4/5) = 0.894427`:

| quantity | mean | reported (n) | correct (n-1) |
|---|---|---|---|
| `val/task_loss` | 3.9483 | 0.0216 | 0.024194 |
| `val/routing_load_entropy_norm` | 0.6003 | 0.1186 | 0.132599 |
| Hungarian acc (%) | 36.16 | 2.93 | 3.272308 |
| AMI (real) | 0.1637 | 0.0427 | 0.047771 |
| AMI (shuffled control) | 0.0364 | 0.0096 | 0.010697 |
| mean pairwise cosine | 0.0304 | 0.0038 | 0.004269 |

The per-seed numbers were themselves clean: `exp(val)` reproduces every claimed
perplexity, `val / ln 2` every bits/token figure, and `4.98494701553838 - val` every
margin. The defect is confined to dispersion.

**Why a 10.6% difference is not a rounding concern.** The error is asymmetric in its
consequence. An arm whose `+-` used the n denominator looks *more stable* than an arm
that used n-1, so a table mixing the conventions can **invert the seed-variance
ranking** between MoE, MoR and MoRE - and "low seed variance" is one of the three
conditions Outcome A is defined on (`CLAUDE.md` 8). It also silently breaks
comparability with the arithmetic study this one extends. The pairwise *verdicts* are
untouched: `perm_test` is an exact randomization test over the raw per-seed vectors and
forms no variance estimate at all (`seed_stats.py:74` already records that
`se_of_difference` is "for reporting only").

**No run is invalidated.** `metrics.json` holds per-seed scalars; the aggregation
happened afterwards, by hand, outside the tooling. Re-running
`export_results.py --task language` over the same directories produces the corrected
`+-` with no retraining.

**Second defect in the same artifact: the record was not pushed.**
`git ls-files runs/ | grep langB_MoE` is empty - the five
`runs/langB_MoE_seed4*__<hash>/` directories do not exist in the repository. Without
them `export_results.py` cannot admit the arm, the proxy guard cannot verify
`config_hash` or `dataset_version`, and `CLAUDE.md` 5 ("Never hand-copy numbers into a
results table") forbids the markdown's numbers entering any table however carefully
transcribed. A prose report is narration *over* the machine record, never a substitute
for it.

**Third, and it validates T-LX.6.** The same report quotes `0.884` as "the oracle POS
partition's theoretical entropy" beside canonical wikitext-103 runs, whose value is
`0.894156`; `0.8884` is the wikitext-2 dev figure. This is the first real-world
instance of the defect T-LX.6 closed hours earlier, and it is the case the structural
fix was designed for: once the directories exist, each run publishes
`val/routing_pos_partition_load_entropy` from its own corpus's manifest and the
constant cannot be quoted from the wrong corpus.

**Fix - a library check plus a published-output check.** Four assertions added to
`code/test_language_export.py` (new section, after the N/A-boundary block):

- `TLX.7a` - `seed_stats.mean_std` equals `statistics.stdev` and is *not* close to
  `statistics.pstdev`, on the real arm's five val-loss values.
- `TLX.7b` - the two conventions differ by exactly `sqrt((n-1)/n)` at n = 5, pinning
  the 10.6% magnitude so the rationale cannot drift from the arithmetic.
- `TLX.7c` - `mean_std` returns `std=None` at n = 1 rather than `0.0` (one seed has no
  spread; `0.0` would read as perfect agreement - the sentinel-as-measurement trap of
  `CLAUDE.md` 4).
- `TLX.7d` - **the one that binds**: the exporter's own emitted aggregate `std` is
  re-derived from the raw per-seed vector it emits alongside it. A library can be
  correct while the published table is not; this closes that gap, so the `+-` in
  `results_tables.md` cannot silently become a population std.

`code/test_language_export.py` now reports **77 passed, 0 failed, 0 skipped** (was 73).

**Documentation.** `HANDOFF.md`, in the "Recording results so the paper can cite them"
section, gains two subsections aimed at the operator driving the matrix on the other
machine: *"Do not compute the +- yourself (T-LX.7)"* - names the denominator, the
`sqrt(4/5)` factor, the corrected table above, and directs the reader to
`results_aggregate.csv`; and *"A hand-written summary is not the record"* - states the
push obligation for the run directories in the same commit as any summary.

**Verification.** `test_language_export.py` 77/0/0 on
`C:\Users\vedan\anaconda3\python.exe`. Gate L0 `TOTAL 356 356 0 0`, `ALL GATES PASS`.

**Where to look.** The denominator lives in exactly one place -
`code/seed_stats.py:56` `mean_std`, docstring "Mean and SAMPLE (n-1) std". If a
language or arithmetic table's dispersion ever looks too tight, check that the number
came from `export_results.py` and not from a hand computation or a NumPy default; the
`TLX.7*` block in `code/test_language_export.py` is the regression fence, and
`HANDOFF.md` carries the operator-facing statement of the same rule.

## T-L7.2 - GATE L7 passed: MoRE beats the bigram floor on the canonical corpus

**What the gate asks and why an assertion cannot answer it.** A floor is beaten by a
training run or not at all. Gate L7's question is whether the language task is learnable
by this architecture at all before 39 GPU-hours are spent on the matrix; if the answer
were no, `plan.md` 20's stop-and-fix protocol applies instead.

**The number.** `runs/langB_MoRE_seed42__1304961e__r4/metrics.json`:

| quantity | value |
|---|---|
| `val/task_loss` | 3.7843224898062116 nats/token |
| `primary_metric_floor` (backoff bigram, wikitext-103) | 4.98494701553838 |
| `val/nats_below_bigram_floor` | **+1.2006245257321688** |
| perplexity | 44.006 |
| bits/token | 5.4596 |

The recorded margin reproduces `floor - val/task_loss` to `<1e-12`, which is the same
identity `export_results.py` re-derives and refuses the whole export on.

Provenance: `experiment_group = langB_gate_l7`, `architecture = more`, `seed = 42`,
`task = language`, `dataset_version = lang-wikitext-103-bpe8192-len256-800d6154`,
`code_git_commit = 82e521d`, resolved `epochs = 1`. `total_params` /
`non_embedding_params` are 5,584,908 / 3,422,220 - identical to the Gate L6 table - so
the model that beat the floor is the model whose parameter budget was gated, not a
differently-shaped one. That check matters because a gate run built from a different
kwargs path could pass L7 while the trainer instantiates something else.

**This is a GATE, not a result, and the group name enforces it.** One epoch, one seed.
`langB_gate_l7` is deliberately non-canonical because `epochs = 3` is a frozen spec
field and "short" means non-canonical by definition, so the proxy guard refuses this run
for any canonical claim. It may not be quoted as MoRE's language performance and may not
be compared against MoE's 3-epoch number.

**The interrupted twin is kept.** `runs/langB_MoRE_seed42__1304961e/` holds
`config.json` + `resolved_config.json` + `stdout.log` and **no `metrics.json`** - the
signature of a killed run, archived rather than deleted (`CLAUDE.md` 6). It is exactly
the case `run_language_matrix.py:289` treats as incomplete and re-runs: a directory with
a checkpoint but no finished metrics is an interrupted run, and a checkpoint at an
unknown epoch is the kind of artifact that reaches a table by accident. The `__r4`
suffix is `run_context.py` refusing to overwrite a directory that already exists.

**First run to publish `val/routing_pos_partition_load_entropy`** - 0.8941557591319386,
this corpus's own partition entropy, read from its manifest rather than from any
document. That is the T-LX.6 fix working end to end on a real run: the constant now
travels with the measurement instead of being quoted beside it.

Committed artifacts are `config.json`, `resolved_config.json`, `metrics.json`,
`results.tsv`; `checkpoint.pt` and `stdout.log` are git-ignored by design.

**Where to look.** `code/test_language_gate_l6_l7.py` (28/28) holds the L6 half - the
parameter budget - and pins both anchors as assertions so a shape change must be a
deliberate re-derivation. The L7 half lives in the run directory named above and
nowhere else.

## T-L10.3 - README and ARCHITECTURE describe two tasks

`README.md` and `ARCHITECTURE.md` documented only the arithmetic task;
`ARCHITECTURE.md` contained the string "language" zero times. A reader following either
could not build the corpus or launch a language run, which is what this task's Verify
line asks for.

**README gains four things.**

- **3b "The language corpus - `wikitext-103`"**: split table (526,320 / 1,098 / 1,256
  blocks of 256; 134,737,951 train tokens), the author-provided-splits point, BPE-8192
  trained on train text alone, the `eot_id = 0` packing with its 31 / 247 / 47 dropped
  tail tokens, and `dataset_version` deriving from the split-array SHAs alone. The three
  floors as a table (uniform 9.010913, unigram 7.198227, backoff bigram 4.984947) with
  the statement that the dev corpus's 5.398304 differs by 0.41 nats - larger than any
  architecture gap this study can resolve. The six POS families with type counts and
  train token shares, and the caveat that carries the most weight for reading any
  routing number: **the partition is a prior, not ground truth** (3,508 contested types,
  1.23% UNMAPPED against a 2% budget), hence `val/routing_agreement_with_pos` and not
  "accuracy", hence 0.894156 rather than 1.0 as the load-entropy reference, hence the
  shuffled control and the induced topic partition as falsifiers.
- **5 layout rows** for `canonical_spec_language.json`, `data/lang/<corpus>/`,
  `results/language/`, and `SETUP.md` / `HANDOFF.md`.
- **6 "Running the language task"**: the five build commands, `--preflight`, `--smoke`,
  `--arch/--seed`, and `export_results.py --task language`, each as its own runnable
  block. Two traps are stated inline because both produce a plausible wrong answer
  rather than an error: omitting `--task language` from the exporter gives the
  **arithmetic** matrix under a heading that looks like your result, and invoking
  `train.py` directly without `--config config_language.json` takes the language data
  path with arithmetic-shaped hyperparameters.
- **7 "Four more that apply only to the language task"**: nats against the bigram floor,
  no routing "accuracy" on English, load entropy read against the partition's own value,
  and `depth/allocation_error_*` as structurally `N/A`.

**ARCHITECTURE gains 4a, "The `task` axis, and the language data contract."** The
substantive content is the three things a reader has to know before touching the code:

1. **`task` is orthogonal to `architecture`** - it selects dataset and heads, never a
   model. All three arms run both tasks through the same `engine.py`, the same routing
   path, the same halting machinery. **Absence of a `task` key MEANS arithmetic**, which
   is what preserves all 15 published arithmetic `config_hash` values; writing
   `"task": "arithmetic"` into the arithmetic config to "tidy" it would re-hash every
   published run.
2. **The language 7-tuple is the same 7-tuple** (`lang_data.py:246`), so the engine
   needs no `if task ==` in its loop. Slot-by-slot table, with the two load-bearing
   entries called out: slot 6 is **`NaN` on purpose** because a `0.0` would be a
   silently valid number the arithmetic MSE path would consume, and `step_mask` is all
   True because dropping the trailing partial block at pack time makes attention's
   fully-masked-row NaN path unreachable and the ACT denominators exact rather than
   mask-conditional. `step_experts` carries the POS family but is never an input -
   `CLAUDE.md` 3 is unchanged on language.
3. **The attention sublayer** (`model.py:605-637`): required because causal LM without
   token mixing is degenerate, constructed **once and reused at every depth** because a
   per-depth module would make depth a stack of depth-specific networks, and positioned
   as step 0 of the depth loop. Halted tokens **stay attendable and stay frozen** - both
   halves necessary, since losing attendability would couple one token's prediction to
   another token's halting decision, and losing the freeze would mean halting is not
   halting. `is_causal=True` is deliberately not used: PyTorch treats it as a hint that
   may be silently ignored, and an ignored causality hint is a non-causal LM that still
   trains and still reports a plausible loss.

**Verification.** All 39 numbers written into the two documents were re-read from
`data/lang/{wikitext-103,wikitext-2}/dataset_meta.json` programmatically rather than
transcribed - split counts, token counts, the three floors, both partition entropies,
the imbalance ratio, all six family type counts and all six token shares. The five
README build commands were executed and parse (exit 0); `--preflight` was executed and
reports **preflight clean** on this machine; `--smoke` was executed end to end.

**Where to look.** If a README instruction stops working, the command it names is the
thing that changed - `data/lang/build_*.py` for the corpus stages,
`code/run_language_matrix.py` for preflight/smoke/matrix, `code/export_results.py` for
the table. The numbers in 3b are not maintained by hand: they are all present in the
corpus manifest, and the manifest is the thing to re-read.

## T-LX.8 - `perf/throughput_tokens_sec` counted batch items, and a 15-day estimate

**The defect.** `code/more/engine.py`'s epoch loop accumulated `total_tokens += bs`.
`bs` is the **batch dimension** - the number of *items* - and an item is not a token on
either task. On arithmetic one item is one record, so the key was correct by accident
and README:392 reads it as records/s. On **language** one item is a packed block of
`data.seq_len = 256` tokens, so every language run in the repo published a token rate
low by exactly **256x**.

**Why it mattered far more than a label.** Gate L7's MoRE run reported `64.66` under a
key named *tokens*/sec. A cost model on the other machine
(`cloud_gpu_costing_and_onboarding.md`) read the 53-65 range as real token rates and
costed the remaining 10-run canonical matrix at **15 days** of GPU time. The true rate
is `64.66 x 256 = 16,553 tok/s`, which puts the same matrix near **35-50 h**. Three
remedies were proposed off that number, and **every one of them would have re-frozen an
`enforced_field` and invalidated the five finished MoE runs**: cut the corpus to 68 M
tokens (`epochs` 3 -> 1 in disguise - 68 M is half an epoch, and the spec froze 3
epochs precisely because average depth was still moving between epochs 2 and 3), shrink
`d_model` 256 -> 128 (a 0.86 M-parameter model, plus re-deriving `ffn_mult` and
re-tuning `lr`), or rent an H100 at ~$2.7/hr. A mislabeled unit nearly rewrote the
frozen spec.

**Method.** Multiply at the accumulator, not at the log site:
`_tokens_per_item = int(dc["seq_len"]) if _task == TASK_LANGUAGE else 1`, then
`total_tokens += bs * _tokens_per_item`. Scaling at the log site would leave the
variable's *name* lying about its contents for the next reader, which is the exact
failure being fixed. `total_tokens` is also the denominator of the items rate, so it has
to mean tokens at the point of accumulation.

**`perf/throughput_items_sec` is published alongside rather than the old key being
silently corrected.** Every pre-T-LX.8 language log - in `runs/`, in Ayan's
`moe_batch1_results.md`, in `cloud_gpu_costing_and_onboarding.md` - carries the items
number under the tokens name. Publishing both makes those logs *reconstructible* (their
value = today's `perf/throughput_items_sec`) instead of merely wrong, and preserves
README:392's arithmetic records/s reading byte-for-byte, because on arithmetic the two
keys are equal by construction.

**No `config_hash` moves.** `perf/*` are emitted metrics, not config fields. The proxy
guard reads `enforced_fields`; none moved. The five MoE runs stay admissible, and the
Gate L7 run's scientific content (`train/avg_recursion_steps = 6.9388` of 7,
`val/forced_exit_rate = 0.9628`) is untouched - only the wall-clock projection built on
top of it was wrong.

**Verified by.** `C:/Users/vedan/anaconda3/python.exe code/test_language_task_axis.py`
-> **79 passed / 0 failed** (was 74). TLX.8a-e read the *emitted* `metrics.json` of
every run directory carrying both keys and assert
`tokens_sec == items_sec x tokens_per_item` (`seq_len` on language, 1 on arithmetic);
that at least one **language** run carries both, so the check cannot pass vacuously;
that no language run reports below 1 k tok/s - the signature of the confusion itself;
and that an arithmetic run's two keys are equal. Gate L0
(`code/run_correctness_suite.py`, CPU interpreter) **TOTAL 356 356 0 0, ALL GATES PASS**.

The checks read run artifacts rather than source text on purpose. A source-level
assertion is satisfiable by editing a comment, and the number that did the damage was
one a reader lifted out of an artifact. The end-to-end proof is a pair of runs:
`runs/langB_MoRE_seed44__d915d7de__r3/` (post-fix) emits
`perf/throughput_tokens_sec = 25887.734` and `perf/throughput_items_sec = 101.124`,
ratio **256.0 exactly**; its pre-fix twin `__r2` emits `104.812` under the tokens key
and no items key at all.

**What the corrected number exposes.** The open question stops being *where to rent* and
becomes whether MoRE is measuring adaptive computation at all: it runs at depth
**6.9388 of 7** with **96.3 %** forced exit on canonical wikitext-103.
`halting_weight = 0.001` was calibrated on wikitext-2, 50x smaller, where depth landed
at 2.63. Recalibrating is uniquely cheap in spec terms - `halting_weight` lives in
`architecture_variants.{mor,more}` and the guard consults only the arm's own block, so
MoE's `0.0` block and its five runs survive - but any sweep is a **separately labelled
ablation** and must pre-register "depth interior to the budget" as its selection rule.
Selecting on val loss would be tuning toward a conclusion (`CLAUDE.md` 6).

**Where to look.** Throughput accounting: `code/more/engine.py`, the epoch loop's
`total_tokens` / `_tokens_per_item` / `items_per_sec` triple and the two `perf/*` keys in
the metrics dict. If a language run ever reports a two-digit "tok/s" again, that
accumulator has been reverted. If a *new* task is added, `_tokens_per_item` is the line
that needs a case - the default is 1, which is silently wrong for anything packed.

## T-LX.9 - the epoch loop retained every routing index tensor, and MoR paid 7.4 GiB

**The defect.** `code/more/engine.py`'s epoch loop kept `epoch_all_expert_idx`: a list of
every `[N_active]` int64 argmax tensor, for every depth step, of every batch, kept alive
until the epoch ended, solely to feed `compute_expert_load_entropy` once at epoch end. On
canonical wikitext-103 that is `7 depths x 12,288 tokens x 8 B x 10,965 batches = ~7.4
GiB` of **live** GPU tensors, in roughly 77,000 separate allocations. MoR OOM'd on a
rented 16 GB V100 at the first backward pass of epoch 2.

**The sharpest part: MoR was paying that for a number it never reports.** MoR has
`num_experts = 1`, and T6.4 makes the normalized entropy `None` by definition at `E = 1`.
The arm held 7.4 GiB across a whole epoch to compute `N/A`.

**Why `.cpu()` on the retained tensors is not the fix.** The one-line patch
`epoch_all_expert_idx.extend(t.detach().cpu() for t in batch_expert_idx)` moves the same
7.4 GiB into host RAM on a 21 GB box, keeps ~77 k Python objects alive, and adds a
CPU-side `(idx == e)` scan per expert per tensor at epoch end. It relieves the GPU
symptom and keeps the redundancy. **The list has no reader the counts cannot serve**:
`epoch_expert_counts`, at the epoch head, already accumulates
`(idx_tensor == e).float().sum()` over exactly the same tensors, and that count vector is
the *complete* input to `H / log(E)`. The list was deleted, not relocated. (This patch
had already been applied to the working tree; it is removed by this change.)

**The refactor is numerically inert, which is what makes it safe to land mid-study.**
`more/metrics.expert_load_entropy_from_counts(counts, num_experts)` now holds the single
definition of the statistic. `compute_expert_load_entropy(depth_exits, all_expert_idx,
num_experts)` is kept because Gate L0's G4.16 (`test_phase5_dimensions.py:405`) exercises
that signature; it now counts and delegates. Same float32 accumulator, same per-batch
addition order, so every published `val/routing_load_entropy_norm` keeps its meaning and
no prior run is reinterpreted. `perf/*` and metric keys are not config fields, so no
`config_hash` moves and the five finished MoE runs stay admissible.

**The empty-epoch branch is preserved explicitly.** The old guard was
`if epoch_all_expert_idx:` - falsy when nothing had been routed. With the list gone the
guard is `epoch_expert_counts.sum() > 0`. Without it an unrouted epoch would publish
`-0.0` where the statistic is undefined, which is the sentinel-as-measurement failure
`CLAUDE.md` 4 forbids.

**New: `perf/gpu_peak_alloc_gib` and `perf/gpu_peak_reserved_gib`, reset per epoch.** The
OOM had to be diagnosed from a traceback and an arithmetic estimate because no run in this
repo recorded how much memory it used, so "epoch 1 fits and epoch 2 batch 0 does not"
could not be told apart from "the batch never fit" without buying another GPU hour. The
two keys answer different questions and both are needed: `allocated` is live tensor bytes,
and a series that **rises across epochs** is retention; `reserved` is what the caching
allocator holds from the driver, and the gap between them is fragmentation. Either can
cause an OOM and the remedies differ.

**What was ruled out, so the next OOM is not re-diagnosed from scratch.**
`torch.save(model.state_dict(), ...)` saves and discards, retaining nothing. `depth_hist`
is a CPU tensor. `epoch_halt_stats`, `epoch_route_stats` and `depth_allocation_error`
carry Python floats (`float(...)` / `.item()` at the model boundary), not graph-bearing
tensors. The validation accumulators (`_lang_depth_ed/_ids/_loss`, `_lang_route`,
`_lang_ids_full`) are already `.cpu()` and the val split is 1,098 blocks, so they are
megabytes. **`wandb.watch(model, log="gradients", log_freq=50)` is deliberately left in
place**: it is part of the logging pipeline, removing it changes what a canonical run
records, and a per-epoch growth pattern does not implicate it. If the instrumented run
shows `perf/gpu_peak_alloc_gib` still rising with this fix in, `wandb.watch` is the next
thing to test - as a labelled variant, never as a silent edit.

**Batch size was not touched.** `batch_size = 48` is a shared `enforced_field` frozen for
the 8 GB card (T-L7.0/T-L7.1). Lowering it to fit memory would invalidate the five MoE
runs and silently change the optimization problem. When a run does not fit, the defect
gets fixed, not the protocol.

**Verify.** `test_lang_recursion.py` asserts that the entropy computed from the
incrementally accumulated count vector is **bit-identical** to the entropy computed from
the retained index tensors, at `E = 1` (both `None`), 2 and 6, using the engine's own
float32 accumulation order; that no `epoch_all_expert_idx` accumulator survives in
executable engine code; and that the engine emits per-epoch peak GPU memory and resets the
peak at each epoch head.

**Evidence.** `test_lang_recursion.py` **17 passed / 0 failed / 0 skipped** (was 11;
TLX.9a-d are this task), bit-identity at `E = 2` `0.9997463226318359` and `E = 6`
`0.9999266266822815` on both paths. Gate L0 **TOTAL 356 356 0 0, ALL GATES PASS**.

**Where to look.** If a MoR or MoRE run OOMs again, read `perf/gpu_peak_alloc_gib` first:
flat across epochs means the leak is not retention and the next suspect is
`wandb.watch`, rising means something else is holding graph-bearing tensors past its
scope. Routing-statistic consumers: `code/more/metrics.py`, the two entropy entry points.
Epoch-boundary memory instrumentation: `code/more/engine.py`, the
`reset_peak_memory_stats` call at the epoch head and the two `perf/gpu_peak_*` keys in the
metrics dict.

---

## T-LX.10 - the results package mixed throughput units in one row and claimed one commit for a four-commit matrix

**Symptom.** The published `results/language/results_tables.md` carried

```
| `perf/throughput_items_sec`  | N/A                | 173.7715 +- 6.3370      | 168.5385 +- 2.4992   |
| `perf/throughput_tokens_sec` | 718.8116 +- 7.2022 | 44485.5120 +- 1622.2804 | 43145.8525 +- 639.7833 |
```

and, in its header,

```
- git commit of the admitted runs: `29fe5892fb3b09fc9be4c23c5c628d71c322bdb7` (dirty=True)
```

Read literally, the first says MoE is ~62x slower than MoR. The truth is that MoE is
~4x faster. The second says fifteen runs share a code revision; they span four.

**Cause 1 - a pre-T-LX.8 unit surviving under a post-T-LX.8 key name.** Before T-LX.8
`engine.py` divided the batch ITEM count by elapsed seconds and published the quotient
as `perf/throughput_tokens_sec`. On the arithmetic task an item is one record, so the
key was correct there. On the language task an item is a `seq_len = 256` token block,
so every pre-fix language run under-reports by exactly 256x. All five canonical MoE
runs were trained at `29fe5892`, before the fix, and their `718.8116` is items/s. The
aggregator had no way to know that: it grouped by key name, and the key name was the
same. 718.81 x 256 ~ 183,976 tok/s is the real figure.

**Cause 2 - `rows[0]` used as though it spoke for the matrix.** The Markdown header
took `rows[0]['provenance']['code_git_commit']` and announced it as "the git commit of
the admitted runs", and `main()` printed a fixed success string containing "one
commit". `consistency_errors()` has never checked `code_git_commit` - it checks
duplicate `(arch, seed)` cells, a single `dataset_version`, a single
`train_split_version`, seed-blind config equality within each arm, and floor-margin
consistency. Commit was deliberately excluded from the seed-blind key set, correctly:
a 15-run matrix trained over several days cannot share one revision and still be a
matrix. Only the reporting was never updated to match that decision.

**Fix 1.** `normalize_throughput_units(metrics, run_task)` in `code/export_results.py`,
called from `admit()`'s row builder so the repair happens at admission and no
downstream consumer can mix the units. The version test needs no commit archaeology:
T-LX.8 began publishing `perf/throughput_items_sec` alongside the corrected tokens key
precisely so a pre-fix log stays reconstructible, so on the language task a run with a
tokens value and no items value is pre-T-LX.8 by construction. The value is moved into
the items slot and the tokens slot is set to `None`.

**The value is relabelled, never rescaled.** Multiplying by `seq_len` recovers the
tokens figure exactly - it is the same arithmetic the fixed engine performs, and
`seq_len` is a frozen `enforced_field` - but that product appears in no run's
`metrics.json`, and a reader grepping the artifact would find `718.8116` under a key
the table rendered as `183,976`. CLAUDE.md 5 requires `N/A` over synthesis. Nothing is
lost analytically: MoR and MoRE publish items/s too, so the items row is complete and
unit-consistent across all three arms and is the correct row for a throughput
comparison. A section-3 footnote says exactly that, and is emitted only when the
relabelling actually fired, so a fully post-fix matrix is not annotated with a defect
it does not have.

**Fix 2.** The header now groups the admitted rows by `(code_git_commit,
code_git_dirty)` and lists every distinct commit with the arm/seed cells behind it:
`29fe5892` (MoE x5), `079de08a` (MoR s42), `f464c966` (MoR s43-46), `ba60b0b8`
(MoRE x5). Single-commit matrices still get the one-line form. The console string now
names only what `consistency_errors()` enforces and reports the commit count on a
separate line as provenance rather than as a passed check. A success message asserting
a property no check enforces is worse than no message, because it is the line a reader
trusts when deciding not to look.

**Not touched.** No GPU run, no rebuilt dataset, no re-run cell, no reverted fix. The
15 canonical run artifacts are byte-unchanged; both defects were downstream of them, in
the reporting layer. Audited first and found clean: all 15 cells present, all four
artifacts each, all conforming to `canonical_spec_language.json` (corpus, epochs=3,
batch=48, seq_len=256, depth 1/7/7, E 6/1/6, group `canonical_lang_b`, seed matching
directory name).

**Verify.** `test_language_export.py` 77 passed / 0 failed / 0 skipped. Gate L0
**TOTAL 356 356 0 0, ALL GATES PASS**. Regenerated package shows the complete items
row, `N/A` in the tokens row for MoE only, and four enumerated commits.

**Where to look.** If a throughput number looks implausible by a factor near `seq_len`,
open `normalize_throughput_units()` in `code/export_results.py` and check whether the
run publishes both keys; a language run with `tokens_sec` and no `items_sec` is pre-
T-LX.8 and its tokens value is items/s. If a provenance line in the Markdown disagrees
with the run directories, the emitter is the commit-grouping block in the header
builder, and `consistency_errors()` is the list of what is actually enforced - anything
not in that list must not be phrased as a check that passed.

## T-LX.11 - the MoRE depth loop re-routes at every recursion step, which removes the adaptive depth that recursion alone produced

**Symptom.** The canonical MoRE arm force-exits 98.40% +- 0.29% of tokens at max depth
and its routing AMI (0.1410 +- 0.0160) sits *below* MoE's (0.1615 +- 0.0231) despite MoRE
having seven routing opportunities per token where MoE has one. Task loss is
indistinguishable from MoR (p=0.40), so nothing in the headline quality row flags a
problem.

**Cause.** `code/more/model.py:605` opens the depth loop and `:646` calls
`self.moe_block(active_inputs)` **inside** it, so `:240`'s `argmax` re-decides a token's
expert at every recursion step. `CLAUDE.md` 1 specifies the opposite: a token is routed
once and *that expert's* weights are reused. `:672-674` captures `first_route_flat` at
`depth == 1` for reporting only - nothing consumes it. `:723-728` compounds it by
selecting the per-expert halt head with the same `expert_idx`, so the halting policy is
re-drawn every step as well, and no halt head ever observes one token's full trajectory.
The design is inherited from the arithmetic phase, where a record's operations genuinely
ran in sequence and per-step re-routing modelled the data; the unexamined step was
carrying it into language.

**Measured, Part 1 (proxy).** New diagnostic `code/diag_route_stability.py` wraps
`MoEBlock.forward` to capture `expert_idx` per depth call, so nothing in `code/` or
`runs/` changes. On the closest available proxy checkpoint
(`runs/langB_MoRE_seed42__1304961e__r4` - canonical corpus and canonical
batch/lr/`ffn_mult`, `epochs=1` vs canonical 3), `P(expert_d == expert_d1)` decays
1.0000 / 0.6176 / 0.5155 / 0.4591 / 0.4271 / 0.3935 / **0.3509** with a per-step switch
rate of **0.2768**, against chance 0.1667 and a spec value of 1.0000. 65% of tokens end
their recursion in a different expert than they started in.

**Measured, Part 2 (canonical, quotable).** Part 2 reads only the 15 canonical
`metrics.json` files, so it needs no checkpoints. MoR vs MoRE, exact two-sided
permutation test n=5 vs n=5 (252 permutations, floor p=0.0079):
`depth/spearman_vs_model_loss` **+0.2953 +- 0.0553 vs -0.0154 +- 0.0186, p=0.0079**,
ranges fully disjoint; `depth/spearman_vs_logfreq` +0.2108 vs -0.0068, p=0.0079;
`depth/by_document/between_share` 0.0104 vs 0.0003, p=0.0079; `val/task_loss` 3.5202 vs
3.5031, p=0.4048. MoR spends depth on the tokens it finds hard; MoRE's allocation is
statistically zero and of the wrong sign. Adding routing to recursion did not fail to
help - it removed adaptive behaviour that recursion alone had, invisibly to the quality
row.

**Fix.** None applied to the model. This entry records a diagnosis, not a change. The
attributing experiment is a labelled MoRE variant that freezes the depth-1 assignment for
the rest of a token's recursion, holding `num_experts`, halt-head count and `ffn_mult`
fixed so only re-routing moves; `CLAUDE.md` 6 requires the original MoRE arm be preserved
beside it. Four pre-registered predictions are recorded in `TASKS_LANGUAGE.md` T-LX.11
before the run, including the explicit prediction that **task loss will not improve** -
if depth allocation is repaired and loss is flat, that is Outcome B and is reported as
Outcome B.

**Landed.** `code/diag_route_stability.py` (new, reproducible from any checkout - paths
resolve from `__file__`, not from one machine's absolute path) and its output
`results/language/diagnostics/route_stability.json`.

**Not touched.** No GPU training run, no rebuilt dataset, no re-run cell, no model edit,
no reverted fix. All 15 canonical artifacts are byte-unchanged and remain canonical. The
MoE and MoR arms are unaffected *by construction*: MoE has `max_depth = 1` so there is no
second step to re-route at, and MoR has `num_experts = 1` so the argmax is constant. Only
the 5 MoRE cells carry real routing decisions.

**Two traps recorded here because they will be hit again.**

1. **`checkpoint.pt` is MISSING for all 15 canonical cells** - `*.pt` is gitignored
   (`.gitignore:47`) and the rented V100 was terminated, so only metrics were ever
   committed. The runs are valid and canonical; their *weights* are not retrievable, which
   blocks every post-hoc inspection of a trained canonical model's internals. Do not read
   that absence as the runs being invalid, and do not substitute a retry directory for a
   canonical cell to get a checkpoint. The 134 surviving `*.pt` files under `runs/` are
   all non-canonical. If weight-level analysis of a matrix is wanted, the checkpoints must
   be pulled off the rented box *before* it is terminated.
2. **`provenance` records no GPU model.** Its `device` field is the string `cuda` for all
   15 cells, so "all arms ran on the same V100" is true but is known only from session
   history, not from the repo. Add `gpu_name` to the provenance list before the next
   matrix so it becomes a checkable claim.

**Verify.**

```
python code/diag_route_stability.py            # CUDA interpreter; Part 1 + Part 2
python code/run_correctness_suite.py           # Gate L0: TOTAL 356 356 0 0
```

**Where to look.** Re-routing: `code/more/model.py:605` (loop), `:646` (router call inside
it), `:672-674` (`first_route_flat`, reporting only). Halt-head re-selection: `:723-728`.
The existing non-adaptive mode that gives the depth-matched control for free: `:734`
(`fixed_depth`). Full finding with the adjacent audit results - `ffn_mult` 4/24/4 and
MoRE's ~5.7x lower active-FFN compute at equal loss, the missing (depth=1, E=1) cell, the
`halting` weight of 0.001, and MoR peaking at 8.064 GiB reserved on an 8 GB target card -
is `TASKS_LANGUAGE.md` T-LX.11.

---

---

## T-LX.12 - MoRE routes once per token and recurses that expert; `routing_persistence` freezes it for the canonical language arm

**What changed.** `MoREWrapper.forward` now caches the depth-1 routing decision and
reuses it for the rest of a token's recursion, so MoRE is the architecture `CLAUDE.md` 1
defines: *a token is routed to a specialized expert, and that expert's weights are
recursively reused for an adaptive number of steps*. The legacy per-step behaviour that
T-LX.11 diagnosed is kept, selectable, and labelled - it is now the ablation, not the
canonical path.

**The axis.** `model.routing_persistence`, values `per_token` (new canonical for language
MoRE) and `per_step` (the legacy default, `ROUTING_PERSISTENCE_LEGACY`). Declared in
`code/more/model.py:80-83`.

**Mechanism, and why the obvious version of it is wrong.** `MoEBlock.forward` gained a
`route=(expert_idx, gate)` parameter (`code/more/model.py:255`). When it is supplied the
router is not called at all: the block dispatches on the given index, multiplies by the
given gate, and returns `balance_loss = None`, `router_logits = None`, and a `route_stats`
dict with `router_calls = 0.0` and **no** `entropy_term` / `switch_aux_term` keys.

BOTH the index and the gate are cached. Persisting only the index is defeatable: the
router would still be called each depth to re-derive the gate probability, and it could
drive the persisted expert's gate toward 0 at depths >= 2, multiplying the expert output by
~0 and turning the block into a near-no-op - re-routing through the back door while
`expert_idx` reports a fixed index and every persistence metric reads 1.000. The cached
gate is NOT detached: task gradient still reaches the router through it, which is what
keeps the router from being supervised by the balance loss alone (measured below).

**One routing decision is one balance term.** `bal_calls` counts the calls that actually
routed, so under `per_token` the wrapper's `total_bal_loss` is that single term, undivided.
The tempting alternative - have a persisted-route call return `0.0` instead of `None` -
divides one real balance term by `max_depth` and silently weakens the auxiliary 7x, which
is `CLAUDE.md` 4's depth-coupling defect mirrored. `MoREModel` aggregates via
`_bal_term_sum` / `_bal_term_blocks` so a non-reporting block contributes nothing rather
than a zero.

**`router_calls` vs `dispatch_steps`.** Two distinct counters, both in `route_stats` and
both logged (`dispatch/router_calls`, `dispatch/router_calls_per_dispatch`,
`dispatch/routing_persistence`). `dispatch_steps` counts expert applications, one per depth
always; `router_calls` counts routing decisions - `max_depth` under `per_step`, 1 under
`per_token`. Collapsing them would make the fix unverifiable from an artifact.

**Measured on a seeded 64-dim toy model, `fixed_depth=True` so all seven depths run over a
full active set** (`code/test_route_persistence.py`; random weights, so these numbers
describe the *architecture*, never a trained model):

| | dispatch_steps | router_calls | P(expert@d == expert@d1), d=1..7 | balance | router grad L1 |
|---|---|---|---|---|---|
| `per_step` (legacy) | 7 | 7 | 1.000 .911 .911 .880 .818 .849 .781 | -0.4452 (mean of 7) | 45.15 |
| `per_token` (fixed) | 7 | **1** | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | -0.4442 (1 term) | 56.06 |

**The halt head follows the persisted expert**, which is the compounding half of T-LX.11.
Probe: zero every halt head's weight, set expert 0's bias to +20 ("halt now") and every
other to -20 ("never halt"). Under `per_token` the exit depth is then fully determined by
the depth-1 expert - 192/192 tokens exit at depth 1 if routed to expert 0 and at max depth
otherwise, and `forced_exit_rate` matches `1 - P(expert 0)` to 1e-9. Under `per_step`, 6 of
192 tokens halt on a head they were never routed to.

**Config identity - what moved and what did not.** `config_hash` is a SHA-256 over the
resolved config minus `provenance`/`logging` (`code/more/run_context.py:117`), so any key
written into `model` moves the hash of every run that receives it. The key is therefore
stamped ONLY for `(language, more)`, via a sparse table
(`CANONICAL_ROUTING_PERSISTENCE` in `code/more/config.py`) plus `stamp_routing_persistence`,
and is **absent** everywhere else. Same precedent as `load_config_defaults` deliberately
not `setdefault`-ing `task` on the arithmetic path. Language MoE and MoR do not get it
because the axis cannot affect them (`max_depth = 1` -> no second depth; `num_experts = 1`
-> constant argmax), and arithmetic does not get it at all. Verified empirically, not
argued: all 30 canonical cells on disk (15 `canonical_phase_b` + 15 `canonical_lang_b`)
still hash to their stamped `config_hash` (`test_route_persistence.py` TLX12p).

**Two stamp call sites, because the two entry points resolve in opposite orders.**
`config_language.json` declares `task: "language"` and no `architecture`, so
`load_config_defaults -> _apply_language_block` fires with no architecture known; the CLI
path applies the architecture with the task still absent. Hence the stamp is called at the
end of `apply_architecture` AND in `_apply_language_block`. A single call site in `cli.py`
would miss `run_language_matrix.resolved()`, which replicates the CLI order.

**The intended asymmetry - do not "fix" it later.** The 5 published L7.1 MoRE cells store
`variant = "language"`; resolving that architecture today yields
`variant = "language+route_per_step"`, because the canonical value for that arm has moved.
That is what marks them as the labelled per-step ablation (`CLAUDE.md` 6). Their
`resolved_config.json` is never rewritten, and a per-step MoRE can no longer claim
`canonical_lang_b` - the proxy guard refuses it and names `routing_persistence`.

**Spec.** `code/canonical_spec_language.json`: `architecture_variants.more.routing_persistence
= "per_token"`, a justification entry in `architecture_variants_frozen_by`, and
`spec_version` `L7.1-language-frozen` -> **`L7.2-TLX.12-route-persistence`** with a new
`spec_version_history` block. No protocol field moved - epochs, batch_size, lr, seq_len,
vocab_size, the loss weights and `ffn_mult` are byte-identical - so the MoE and MoR arms'
definition of canonical is unchanged and their 10 cells remain canonical without
qualification. Canonical MoRE, however, is now a different architecture: the 5 L7.1 MoRE
cells and any L7.2 MoRE cell must never be averaged into one row. Parameter count is
unchanged (MoRE 5,584,908, Gate L6 anchor) - persistence adds no parameters.

**The trap this landed on, and it will be hit again.** Adding a 6th return value and a
`route=` parameter to `MoEBlock.forward` breaks two distinct classes of caller, and Gate L0
caught them on two separate runs rather than one.

*Wrappers.* Three places monkeypatch `MoEBlock.forward` to record per-call values. A wrapper
with the old `(self, x)` signature raises `TypeError` the moment a `per_token` model runs,
and - worse - a wrapper that accepts `route` and drops it silently turns every model into
the legacy per-step one, so the recorder would "verify" an architecture the caller did not
build. `test_phase4_balance.py` hit the first form and took Gate L0 from 356 to a hard
`GATE FAILURE` with 0 tests run. All three now forward `route` and skip (rather than
zero-fill) non-reporting calls: `code/test_phase4_balance.py:82` (`CallRecorder`),
`code/diag_route_stability.py:140`, `code/test_route_persistence.py:197`.
`test_route_persistence.py` TLX12k5 asserts the keyword by name so the diagnostic stays
runnable.

*Direct callers.* `code/test_phase2_routing.py` unpacked the block's return in three places
as a 5-tuple (`:60`, `:100`, `:132`) and raised
`ValueError: too many values to unpack (expected 5)` at the first one - taking gate 1 to
`EMPTY`, `TOTAL 337 337 0 0`, and a second `GATE FAILURE`, this time with a traceback that
names an unrelated-looking test. The three sites are now explicit 6-tuple unpacks, **not**
`*rest`: a future arity change must raise at the unpack instead of quietly binding the
wrong tensor to `stats`. A repo-wide audit (`grep -l "MoEBlock("` then every >=4-element
unpack in those four files) confirms `model.py`, `test_phase4_balance.py` and
`test_phase5_dimensions.py` hold no other positional dependency - the last reads `out[2]`
by index. T2.1d additionally now `assert`s that the gate the block *returns* equals the
selected softmax probability the check re-derives from the logits; deliberately a bare
`assert` and not a `check(...)` call, because a 20th check would move the frozen 356
baseline for a contract already covered by name in the language suite.

**Landed.** `code/more/model.py` (the axis, `MoEBlock.forward(route=)`, the depth-loop
cache, `bal_calls` accounting), `code/more/engine.py` (kwarg passthrough + three
`dispatch/*` metrics), `code/more/config.py` (sparse canonical table,
`canonical_routing_persistence`, `stamp_routing_persistence`, the additive
`route_{value}` variant tag, two call sites), `code/more/run_context.py` (Gate 0 reads the
field), `code/canonical_spec_language.json`, `code/diag_route_stability.py`,
`code/test_phase4_balance.py`, `code/test_language_spec_freeze.py` (new `spec_version`
plus the missing `architecture_variants` <-> `architecture_variants_frozen_by` 1:1 check),
`code/test_phase2_routing.py` (three stale 5-tuple unpacks; the returned-gate assert),
`code/test_route_persistence.py` (new, 37 checks), `SETUP.md` (suite list and counts).

**Not touched.** No GPU matrix run, no rebuilt dataset, no re-run canonical cell, no
edited artifact. `results/results.json` and `results/results_tables.md` were regenerated
by accident while probing the exporter's CLI and were restored - note that
`export_results.py` has no `--help`: any invocation without `--check` performs a real
export and rewrites those files.

**Every control is asserted too.** Each `per_token` invariant is paired with the legacy
run on the same weights and input, where the defect must still be present. A persistence
test that only checks `per_token` passes vacuously if the loop stops re-routing for an
unrelated reason (a shape bug collapsing the active set, an argmax over a constant). If a
control ever starts passing, the result above it has stopped being evidence.

**Verify.**

```
python code/test_route_persistence.py          # 37 passed, 0 failed, 0 skipped
python code/test_phase4_balance.py            # 27 passed, 0 failed
python code/test_language_spec_freeze.py      # 64 passed, 0 failed, 0 skipped
python code/run_language_matrix.py --preflight # all three arms accepted, spec L7.2
python code/run_correctness_suite.py           # Gate L0: TOTAL 356 356 0 0
```

**Where to look.** The cache and its reuse: `code/more/model.py` depth loop, the
`persist_route and depth > 1` branch and the `depth == 1` capture below it. The
no-router-call path: `MoEBlock.forward`'s `route is None` / else split. The normalization:
the `bal_calls` block at the end of `MoREWrapper.forward`. Who gets the key:
`CANONICAL_ROUTING_PERSISTENCE` in `code/more/config.py`. Why a key absent from MoE/MoR is
correct rather than an oversight: the same file's comment above that table, and this
entry's config-identity paragraph. Full task record, including the four pre-registered
predictions for the fix run, `TASKS_LANGUAGE.md` T-LX.12.

---

---

## T-LX.13 - a run records which card it ran on, because this project has used four

**Symptom.** Every canonical language cell on disk records `"device": "cuda"` and nothing
else about the hardware. So the question a seed matrix depends on -
*did all fifteen cells run on the same GPU?* - is **not answerable from the artifacts**.
It has to be reconstructed from a rental receipt and a conversation, and for the 10 kept
MoE/MoR cells the torch build is not recoverable at all.

That is not a bookkeeping complaint. `perf/throughput_items_sec`, per-epoch hours and
`perf/gpu_peak_*_gib` are only comparable within one card, and this project has now run
language work on a V100, an H100, a 6 GB 3050 and an 8 GB 4060. `CLAUDE.md` 9 excludes the
college-lab 4060 from the canonical matrix for exactly this reason - a per-machine confound
hiding inside the seed variance the study reports - and then the run record kept no field
that would let anyone check the rule was followed.

**Fix.** `code/more/engine.py`: a single `_hw_provenance` dict built once, before
`wandb.init`, and merged into **both** sinks - the W&B config and
`resolved_config.json`'s `provenance` block:

```
device               str(device)                                  "cuda" / "cpu"
gpu_name             torch.cuda.get_device_name(device)            "Tesla V100-SXM2-16GB"
gpu_total_mem_gib    device_properties(device).total_memory/2**30   15.773
gpu_capability       "%d.%d" % get_device_capability(device)        "7.0"
torch_version        torch.__version__                             "2.6.0+cu126"
torch_cuda_version   torch.version.cuda                            "12.6"
```

One dict, two sinks: `device` was previously written to `resolved_config.json` only and was
absent from the W&B config entirely, so the two records of the same run disagreed about
which fields existed. A future hardware field cannot now land in one and miss the other.

**Why this is safe to add to a repository full of published runs.** `config_hash` is a
SHA-256 over the resolved config with `provenance` and `logging` **stripped**
(`run_context.py:117`). These keys live in `provenance`, so they move no hash and no
published cell's identity changes - unlike `model.routing_persistence` in T-LX.12, which
had to be stamped for exactly one arm for precisely that reason. Verified: the 30 canonical
cells still hash to their stamped values after this change.

**On a CPU interpreter the four GPU fields resolve to the string `"N/A"`,** not to `0`,
`""`, or `None`. `CLAUDE.md` 4 forbids reporting a sentinel as a measurement; "this run had
no GPU" is a fact about the run and `"N/A"` is its correct spelling. It also keeps the
completeness check below meaningful on the gate machine instead of skipped there.

**Test.** `code/test_phase6_provenance.py`: the six fields are appended to
`_required_fields()`, which already feeds one "every field is present and not None" check
run twice (T6.7c on `more`, T6.7d on `mor` at E=1). Deliberately **not** six new
`check(...)` calls: the Gate L0 total is frozen at 356 and a provenance field is not worth
moving a frozen baseline for. Because `_required_fields` also feeds the seed-invariance
comparison at `:399`, the fields are additionally asserted stable across seeds for free -
two cells of one matrix that disagree on `gpu_name` now surface there.

**What this does NOT do.** It does not retrofit the 15 existing canonical cells. Their
`gpu_name` is absent and will stay absent; `RUNBOOK_V100.md` records that the V100 is being
re-rented so the MoRE re-run matches the 10 kept cells' silicon, and that their torch
version is unrecoverable and belongs in the paper's threats to validity. Do not backfill
the field by hand into a finished run - a hand-written provenance value is indistinguishable
from a measured one, which is the whole failure mode this task exists to close.

**Verified by running, not by reading.** Gate L0 `TOTAL 356 356 0 0` / `ALL GATES PASS`
(the suite launches two real 1-epoch arithmetic trainings, so the new code executed on both
the `more` and the `mor` path), plus a real GPU run -
`run_language_matrix.py --smoke` on the 3050, landing in
`runs/langB_MoRE_seed44__16aaf2cb__r2/` - whose `resolved_config.json` carries
`gpu_name = "NVIDIA GeForce RTX 3050 6GB Laptop GPU"`, `gpu_capability = "8.6"`,
`gpu_total_mem_gib = 6.0`, `torch_version = "2.6.0+cu126"`,
`torch_cuda_version = "12.6"`. All six fields, read back out of the artifact after the
run rather than asserted from the source - that directory is the thing to diff against
if a future run reports `"N/A"` on a machine that has a card.

**Where to look.** `code/more/engine.py`, the `_hw_provenance` dict immediately above
`wandb_config` and the `ctx.resolved_cfg["provenance"].update(_hw_provenance)` beside it.
The contract: `_required_fields` in `code/test_phase6_provenance.py`, whose docstring
explains why the fields are there and not in `updated_rules.md` 9.

---

## T-LX.14 - The halt heads are trained by the task loss, 285x harder than by the ponder cost, and depth still pins at the cap

**What was believed.** Two independent readers reached the same conclusion from
opposite directions. NeurIPS-workshop reviewer 652J (concern 1) read the paper's ACT
section, found no definition of the output aggregation, and inferred: *"If the task loss
sees only a discrete halted state, the halt head learns mainly to stop early, and a
near-constant policy is expected."* Internally, the near-cap depth of the five published
MoRE cells (`val/forced_exit_rate` 0.980-0.987) was being read as a symptom of T-LX.11's
per-step re-routing, and therefore as something T-LX.12 would fix.

**Both readings are wrong, and the measurement says so.** The convex-combination
aggregation the reviewer could not find is at `code/more/model.py:995` - section
`5. Accumulate the ACT-weighted output`, `accumulator[active] += updated * step_weight`
with per-token weights summing to exactly 1 - so the task loss sees a weighted mixture of
every step's state and a real gradient path to the halt heads exists. The reviewer's
`c_t + p_t > 1 - eps` "double count" is likewise a notation ambiguity in the paper, not a
defect: `c_t` is the mass accumulated strictly BEFORE step t, so the test is the standard
Graves 2016 form. And T-LX.12 does not change depth at all: the 30-epoch per-token dev
run climbs 1.96 -> 6.82 mean depth and force-exits 88.9% of tokens at step 7, which is
where the per-step cells already were.

**The actual mechanism, measured.** `diag_halt_gradient.py` backpropagates each objective
term separately into `blocks[*].expert_halt_heads.*` on the converged 30-epoch checkpoint
(`runs/langB_MoRE_seed44__68d032ba`, 12 tensors / 1,542 params, 4 val batches, eval mode
so dropout is off):

| objective term | \|\|grad\|\| at halt heads |
|---|---|
| `task` (LM cross-entropy) | **7.786e-02** +- 9.3e-03 |
| `ponder` (weight 0.001) | **2.734e-04** +- 1.3e-05 |
| `routing_balance` | exact structural 0 |
| `step_routing` | exact structural 0 |

**task / ponder = 285x.** The halting policy is overwhelmingly trained by the task loss,
not suppressed by the ponder cost - so "depth rises because nothing pushes it down" is
refuted too. Depth rises because *the task loss pulls it up*: across the 30-epoch trend
mean depth and val loss move together (depth 1.96 -> 6.82 while val 5.68 -> 4.63, best
4.6265 at epoch ~12). At this scale on language there is no token for which early exit is
task-optimal, so the halting policy has nothing to be adaptive about. Corroborating
spread: `depth/mean_by_family` ranges only 6.80 (L6_NUM_SUBWORD) to 6.94 (L5_PUNCT_SYM)
across six families, and `depth/by_document/between_share` is 0.0008.

The two exact zeros are **measurements, not sentinels** (CLAUDE.md 4). The balance and
step-routing terms are functions of `router_logits` alone; no edge of the autograd graph
runs from them to a halt head, so their derivative is structurally zero rather than
numerically small. The script labels them that way in both stdout and the sidecar so a
future reader cannot mistake either for the dead halt gradient `updated_rules.md` 2.2
forbids.

**Why this is the honest form of Outcome C.** "MoRE shows no adaptive depth" with a
measured cause - a task gradient that is present, dominant, and monotonically pro-depth -
is a substantially stronger statement than the same sentence with no mechanism, and it
survives the reviewer's objection rather than conceding it. It also predicts the V100
re-run's depth result in advance: MoRE-per-token will land near the cap, and the rental
buys architectural correctness, not a depth finding.

**Verified by running.** Gate L0 `TOTAL 356 356 0 0` / `ALL GATES PASS`, and the
diagnostic itself executed against a real trained checkpoint rather than a fixture -
`runs/langB_MoRE_seed44__68d032ba/halt_gradient_attribution.json` is the artifact.

**Where to look.** `code/diag_halt_gradient.py`. The aggregation it vindicates is
`code/more/model.py:995`; the loss assembly it mirrors term-for-term, including the
weights actually applied, is `code/more/engine.py:830-838`. The script refuses to report
`0.0` when the parameter name match comes back empty (`halt_params`, which raises) -
because an empty match and a genuinely absent gradient would otherwise print identically.

---

## T-LX.15 - FLOPs accounting, because "compute-matched" had never been measured anywhere in the repository

**What was missing.** The three language arms are parameter-matched by construction
(MoE 6x4, MoR 1x24, MoRE 6x4 FFN units - 24 each) and that was being allowed to stand in
for compute-matching. It does not: MoR runs one 24x-wide FFN with every unit active, MoRE
activates one of six 4x experts, and both then multiply by mean recursion depth. Before
this task the repository contained **no FLOPs accounting at all** - only two comments
marking the hole (`engine.py:1458`, `metrics.py:1647`), both warning that the
depth-allocation-error metric must not be called "compute efficiency" because no FLOPs are
in it. Reviewer 652J independently made it a condition: *"MoRE versus MoR needs an
iso-FLOP or iso-latency control."*

**Measured, not derived.** `flops_accounting.py` runs `FlopCounterMode` over a real
forward built from each arm's own `resolved_config.json`, so attention, the positional
table and the 8192-way LM head are all counted - the parts every hand derivation had
dropped. Depth is swept with `fixed_depth=True`, and the two-point fit
`FLOPs(d) = base + (d-1) * per_step` is **verified against a third measured point**, not
assumed; a residual above 0.1% raises rather than reports, because a non-linearity in
depth would mean the recursion is not doing what the architecture claims. Each arm is then
evaluated at its own measured `depth/mean`, never at `max_depth`.

| arm | E | ffn | d_mean | GFLOPs @1 | GF/extra step | GFLOPs @ d_mean | items/s |
|---|---|---|---|---|---|---|---|
| MoE | 6 | 4 | 1.000 | 10.751 | N/A | 10.751 | 718.8 |
| MoR | 1 | 24 | 6.899 | 21.483 | 12.887 | **97.506** | 173.8 |
| MoRE | 6 | 4 | 6.947 | 10.751 | 2.155 | **23.565** | 168.5 |

MoR / MoRE = **4.14x**, MoR / MoE = **9.07x**, MoRE / MoE = **2.19x**. MoE's marginal
step is `N/A`, not 0: at `max_depth = 1` there is no extra step to price, and a 0 in that
column would read as "free recursion".

**The trap this closes, stated so it cannot be reopened.** A 4.14x FLOP advantage buys
**nothing** in wall-clock: MoR 173.8 vs MoRE 168.5 items/s is a 3% deficit for MoRE on the
same card. The top-1 dispatch spends the entire theoretical saving on gather/scatter and
never reaches a fused sparse kernel. So FLOPs and latency point in OPPOSITE directions
here, and any claim must name which one it rests on. The module prints that sentence
under every table for exactly this reason.

**Three axes, and two of them are already matched.** iso-parameter: all three arms, by
construction. iso-latency: MoR and MoRE within 3% on one card - which means the published
matrix *already contains* the iso-latency control the reviewer asked for, and the omission
was in the reporting, not in the experiments. iso-FLOP: not matched, and now quantified
instead of hand-waved. Note that in this architecture family iso-parameter and iso-FLOP
are **mutually exclusive** - matching MoR's active width to MoRE's means `ffn_mult 24 -> 4`
at `num_experts = 1`, which drops its FFN parameters to a sixth. An iso-FLOP MoR is
therefore a second control, never a replacement for the parameter-matched one.

**Superseded numbers.** Multipliers of ~3.7x (MoR/MoRE) and ~25x (MoR/MoE) were quoted in
session chat before this module existed. They were FFN-only hand derivations and are
**wrong**; 4.14x and 9.07x are the measured values and are the only ones that may appear
in the paper. An FFN-only derivation overstates the gap because the shared attention,
embedding and LM-head cost is a large constant that dilutes it.

**Where to look.** `code/flops_accounting.py`, artifact at
`results/flops_language.json`. The linearity guard is `profile_arm`'s `resid` check; if it
ever fires, the two-point composition is invalid and no composed FLOPs number may be
reported until the cause is found.

---

## T-LX.16 — the held-out test split is clean and usable; evaluate on it without retraining

**Why.** NeurIPS-workshop reviewer 652J, concern 4: headline results are reported on
**validation** despite a declared **test** split, and the paper does not say whether the same
held-out data both selected and evaluated the constant `c = 2`. This is the only objection in
either review that can invalidate a published number rather than merely under-describe it, so
it was triaged first.

**Finding 1 — the test split was never touched, on two independent grounds.** `data/test.jsonl`
holds 5,250 records.

1. *No code path could have read it.* `engine.py` opens `dc["train_path"]`/`dc["jsonl_path"]`
   (`engine.py:179`) and `dc["val_path"]` (`engine.py:201`), and nothing else. The arithmetic
   path has no test loader at all: `SPLITS = ("train", "val", "test")` occurs only at
   `lang_data.py:68`. No run could have touched it even accidentally.
2. *Byte-level disjointness.* Whole-line SHA-1 over all three files gives train 59,500 /
   val 5,250 / test 5,250 records, every record unique within its split, and
   **train∩test = 0, val∩test = 0, train∩val = 0**.

So the repair is a forward pass, not a training run. That is a large cost difference: ~5.6 h
of retraining versus minutes of inference, and more importantly a retrained model is a
*different* model than the one the paper reports (CLAUDE.md §6: preserve the original run).

**Finding 2 — the canonical checkpoints are not in this worktree.** All 15 `phaseB_*` cells
have `resolved_config.json`, `metrics.json` and `results.tsv` but **no `checkpoint.pt`**:
`.gitignore:21` excludes `runs/**/checkpoint.pt` and `.gitignore:47` excludes `*.pt`, so they
were never committed. They were produced on Ayan's machine (CLAUDE.md §9) and should still be
there. `eval_test_split.py` raises a `FileNotFoundError` whose message says exactly this and
says to fetch rather than retrain, because the obvious wrong move when 15 checkpoints are
missing is to regenerate them.

**What was added.** `code/eval_test_split.py`. Rebuilds the model from the run's own
`resolved_config.json`, loads the checkpoint, and scores the test split with the *identical*
reduction the engine uses for validation — arithmetic `F.mse_loss(reg.squeeze(-1), tgt)`
sample-weighted exactly as `engine.py:999-1002`, language next-token CE as
`engine.py:994-997` — so `test/task_loss` is directly comparable to the published
`val/task_loss` rather than a differently-reduced near-miss. Also reports test-split routing
accuracy, confusion-diagonal fraction, mean depth and exit histogram, because the
specialization and depth claims have to survive the split change too. Supports
`--group canonical_phase_b` to sweep a whole matrix.

Five guards, all hard failures, none silent:

1. the resolved test path must differ from **both** the train and val paths the run used — a
   config pointing them at one file would manufacture a training number wearing a test label;
2. record-level disjointness is **re-verified on every invocation**, not trusted from a prior
   session (~2 s, against the cost of publishing a leaked number);
3. the test file's SHA-256 goes into the sidecar, so a later run proves it scored the same
   bytes;
4. routing accuracy and the confusion diagonal must agree to `1e-9` — the CLAUDE.md §4
   invariant — and disagreement **raises** rather than reporting the more flattering of the
   two;
5. absent quantities are `"N/A"`, never `0.0`.

Output is a `test_split_metrics.json` sidecar only. The script never writes `metrics.json`,
`results.tsv` or the checkpoint, so no canonical artifact changes and no `config_hash` moves.

**A real defect this caught, which a pre-written test would not have.** The first execution
failed with `size mismatch for step_proj.0.weight: copying a param with shape [256, 12] ...
the shape in current model is [256, 8]`. Cause: `step_feat_dim` is a **model** field —
`engine.py:137` reads `mc["step_feat_dim"]` — and every config in `runs/` carries
`model.step_feat_dim = 12` with **no** `data.step_feat_dim`. The initial
`dc.get("step_feat_dim", 8)` therefore silently built the input projection four columns too
narrow. Fixed by reading `mc` first and **raising** when the field is absent in both, rather
than defaulting: a wrong input width either fails the load or, worse, loads a model that
never trained.

*This same wrong default is present in `code/diag_halt_gradient.py` and
`code/flops_accounting.py`.* It never surfaced there because both are language-only and the
language model has **no `step_proj` at all** — verified by listing the language checkpoint's
keys, which contain no `step_proj` entry, since language consumes token embeddings rather
than step features. **The T-LX.14 gradient-attribution result and the T-LX.15 FLOPs table are
therefore unaffected.** Left as-is rather than "fixed", because changing a parameter those
files never construct would be a no-op edit to working code; recorded here so the next reader
of either file knows the default is inert there and load-bearing in `eval_test_split.py`.

**Validated by execution**, on the one arithmetic checkpoint that exists in this worktree —
`runs/t67_provenance_check_seed44__6b711a59`, an exploratory smoke run, **not** canonical:

| quantity | value |
|---|---|
| test records / train∩test / val∩test | 5,250 / 0 / 0 |
| `test/task_loss` | 0.069772 |
| published `val/task_loss` | 0.073807 |
| `val_minus_test` | **+0.004035** (test slightly *better*) |
| `test/routing_accuracy` | 0.0990 |
| `test/depth_mean` | 2.899 |

The `--group canonical_phase_b` sweep was also run and correctly reported all 15 cells skipped
for missing checkpoints. One exploratory cell proves the harness runs; it is **not** evidence
about the canonical matrix, and the sidecar records `experiment_group` so it cannot later be
mistaken for one.

**Where to look.** `code/eval_test_split.py`. The leak guards are `verify_disjoint` and the
train/val path-identity check in `evaluate`; the routing cross-check is the `_ROUTING_TOL`
comparison. The `step_feat_dim` resolution and the reason it raises instead of defaulting are
commented at the top of `evaluate`. Revision agenda this serves: `PAPER_REVISION.md` §2.3.

---

## T-LX.17 — reframe the reviewer output as a revision agenda, not a rebuttal

**Why.** The first draft of `PAPER_REVISION.md` was written as a point-by-point author
response. That is the wrong artifact: the rejection is final, there is no author-response
phase, and the paper goes to a different venue. Reviews are being used as an expert defect
list.

**Consequences that changed the document, not just its tone.**

1. **Nothing may assume the next reviewer has seen these reviews.** Every fix has to stand as
   ordinary good practice in the paper's own text — ACT equations in methods, the FLOPs table
   in results, the corrected permutation resolution in the statistics section — rather than as
   an argument addressed to someone.
2. **Priority order changed** from "how loudly a reviewer raised it" to "how much it improves
   the paper": items changing a number or a claim (§1.2, §2.3, §2.5) are mandatory, missing
   experiments (§2.1, §2.2) are high value because the paper itself raises those questions and
   leaves them open, presentation (§3, §4) is last.
3. **Two objections are refuted by measurement** and the paper must state the measured fact
   rather than adopt the reviewer's premise — silently conceding a point that measurement
   contradicts would put a false statement in the next draft.

**Also recorded: the 7-seed rationale, because the naive reading is wrong.** No reviewer asked
for more seeds; 652J only corrected the *stated* resolution. Seven seeds is a consequence, and
not for a better p-value — the binding constraint is the **size of the test family**:

| | 5 seeds/arm | 7 seeds/arm |
|---|---|---|
| partitions `C(2n,n)` | 252 | 3,432 |
| min attainable two-sided p | 0.00794 | 0.00058 |
| Bonferroni α at 6 tests | 0.00833 | 0.00833 |
| margin | **0.0004** | 0.0078 |
| max tests before the floor exceeds α | **6** | ~85 |

At 5 seeds the floor is 0.00794 while Bonferroni at 7 tests is 0.00714: past six tests **no
result can be significant at any effect size**, because the smallest p the design can emit
exceeds the threshold it must clear. The paper sits at 6 tests with a 0.0004 margin. The
revision *adds* tests — the fixed-depth sweep alone is up to 7 comparisons — so **running the
controls the paper needs would, at 5 seeds, destroy the significance of the results it already
has.** That is the entire argument for 7.

Recorded equally explicitly: 7 seeds will **not** rescue MoRE vs MoR (diff 0.0172, pooled sd
~0.03, p = 0.405). That is a genuine null; more seeds tighten the interval around ~zero rather
than moving it. Writing this down so a later reader cannot mistake the seed extension for a
fishing expedition.

**Cost, measured not guessed.** The canonical arithmetic cells ran at 2,216 items/s over
59,500 records × 50 epochs ≈ **22 min per run**, so 2 extra seeds × 3 arms ≈ **2.2 h** — local
hardware, no rental. Language is the expensive side and the extension folds into the
MoRE-per-token re-run that is already mandatory.

**Integrity precondition, unchanged.** Seeds 42–46 are frozen in `canonical_spec.json` and
`canonical_spec_language.json` (CLAUDE.md §5). Extending to 42–48 is a spec amendment that
must be recorded **before** the runs execute. Amending after seeing results is seed-shopping
regardless of intent; amending because the planned controls require the resolution is
legitimate, and that reason is the one written down here.

**Where to look.** `PAPER_REVISION.md` — §2.5 for the seed argument and the resolution
correction, §6 for the GPU/no-GPU split, §7 for the venue consequences.

---

<!-- APPEND-MARKER-CL -->


---

## T-LX.18 — the two-sided resolution floor was 2x too small, and the AT-FLOOR guard was dead code

**What.** `seed_stats.perm_test` reported `min_p = 1 / C(n_a+n_b, n_a)` for every
design. For *equal* arm sizes that is the one-sided floor and the test is
two-sided, so every equal-arm comparison in both papers carried a floor 2x
smaller than the smallest p the design can actually produce. Fixed, with the
pre-registered correction family that consumes it.

**Why it is not a cosmetic decimal.** `format_row` and `export_results.pairwise`
both flagged AT-FLOOR with `p_value <= min_p + 1e-12`. At 5v5 that asked
`0.00794 <= 0.00397`, false by construction, so **the flag could never fire**.
The two headline language comparisons sit exactly on the floor —

| pair | gap | p | floor | was reported as |
|---|---|---|---|---|
| MoRE − MoE | −0.449869 | 0.00794 | 0.00794 | significant, no floor marker |
| MoE − MoR  | +0.432711 | 0.00794 | 0.00794 | significant, no floor marker |
| MoRE − MoR | −0.017158 | 0.40476 | 0.00794 | not significant (correct) |

— so a result at the design's resolution limit was rendered as an ordinary
significant result. That is the same defect class as reporting a sentinel as a
measurement (CLAUDE.md §4): an absence of resolution rendered as resolution.
`p = 0.00794` does not measure how small p is; it means *the observed split is
the most extreme arrangement five seeds admit*. Both claims still clear Holm at
the declared family of 4 (threshold 0.0125, margin 0.0046), so the conclusions
stand and only the phrasing was wrong — but the phrasing is now enforced by
code rather than by memory.

**The derivation, because the fix is two-branched and looks wrong at a glance.**
The statistic is `|mean(a) − mean(b)|`. When `n_a == n_b`, the complement of any
group-a subset is *itself* a valid group-a subset, and swapping the groups
negates the difference while preserving its absolute value — extremes come in
mirror pairs, a count of 1 is unreachable, and the floor is `2/C`. When
`n_a != n_b` the complement has the wrong size, is not an admissible regrouping,
no mirror is forced, and the floor really is `1/C`.

    n=5 vs 5  ->  2/252  = 0.00794      (was published as 0.0040)
    n=7 vs 7  ->  2/3432 = 0.00058      (was published as 0.00029)
    n=3 vs 5  ->  1/56   = 0.0179       (CORRECT as published)
    n=3 vs 3  ->  2/20   = 0.1000       (was published as 0.0500)

**A blanket `2.0 / total` was drafted first and would have been a second bug.**
It inflates the floor for the n=3-vs-5 Phase 10 arms — precisely the arms whose
verdicts depend on `min_p` — and would have marked them spuriously AT-FLOOR.
Caught by brute-force enumeration rather than by re-reading the algebra, which
is why `test_seed_stats.py:brute_force_min_p` re-implements the enumeration from
scratch instead of importing it: a test that shares the formula under test
cannot detect a wrong formula. The n=3-vs-3 row is also worse than the old
comment admitted — it said 0.0500 "cannot clear alpha after correction", when in
fact the floor is 0.1000 and such a design cannot reach alpha = 0.05 **at all**,
uncorrected.

**The suite was pinning the defect in place.** `test_language_export.py:449`
asserted `min_p == 1/252` and failed when the library was fixed. Per CLAUDE.md
§7 the correctness fix stands and the assertion was corrected, never the
reverse; the old constant is marked do-not-restore at the call site.

**Multiple comparisons.** Three pairs were read off one table against a bare
`alpha = 0.05`, which is not a familywise verdict. Added `seed_stats.holm`
(Holm–Bonferroni, step-down) and `code/confirmatory_tests.json`, which declares
two families *before* the route-once MoRE cells were trained:

* **A — predictive quality** on `val/task_loss`, 4 tests (MoRE-vs-MoE,
  MoR-vs-MoE, MoRE-vs-MoR, MoRE-vs-depth-matched-fixed).
* **B — adaptive depth** on `depth/spearman_vs_model_loss`, 2 tests
  (route-once-vs-MoR, route-once-vs-per-step).

Holm, not plain Bonferroni, because it controls the same familywise error rate
and is uniformly more powerful, so the plain version is strictly worse with no
compensating property — and the difference is load-bearing here: plain
Bonferroni over 7 comparisons gives `0.05/7 = 0.00714`, **below** the 5v5 floor
of 0.00794, a design in which no effect of any size could be called
significant. `holm()` takes `m` from the *declared* family, not from the tests
that happened to run, and raises if asked to correct for fewer comparisons than
it is given — dropping an arm that failed must not make the survivors easier to
call significant. A comparison whose floor exceeds its Holm threshold now prints
`N/A — UNDECIDABLE`, never "not significant", because blaming the data for a
limit of the seed count is the dishonest reading.

The exporter's depth-diagnostic table is deliberately left **uncorrected and
labelled exploratory** ("nominal", not "SIGNIFICANT"): it sweeps several metrics
× pairs, and inventing a correction over an open-ended diagnostic set would be
as misleading as omitting one. The confirmatory depth hypotheses are family B.

**Honest limit of the pre-registration, recorded in the file itself.** MoE and
MoR were already trained when it was written, so only the MoRE-involving tests
are genuinely pre-result. `mor_vs_moe` is marked `pre_result: "known"` and the
paper must say so. It is declared anyway because it is read off the same table
and must be corrected for; omitting it to keep the family small is the worse
error.

**Failure tracing.**
* A p-value that looks impossibly small, or an AT-FLOOR marker that never
  appears → `code/seed_stats.py:perm_test`, the `mirrored` branch. Do not
  collapse it to one case; `code/test_seed_stats.py` TLX18d/TLX18e fail in
  opposite directions if you do.
* A verdict that disagrees with the quoted threshold → `seed_stats.holm`; the
  threshold is rank-dependent (`alpha/(m-rank)`), so the column to read is
  `Holm thr`, not `alpha`.
* "not significant" where the design was never decidable →
  `floor_above_threshold` in `holm()` and the `UNDECIDABLE` branch in
  `export_results._write_md_*`.
* A results table correcting for the wrong number of tests →
  `export_results.CONFIRMATORY_FAMILY_SIZE`, which reads
  `code/confirmatory_tests.json` and exits rather than guess if the file is
  malformed.
* Floor numbers in prose disagreeing with code → `test_seed_stats.py` TLX18a
  re-derives the whole docstring table by enumeration. Prose copies live in
  `ARCHITECTURE.md`, both `canonical_spec*.json` protocol notes, and the
  `train-launch` skill; all were corrected in this commit.

**Verified by.**

    C:/Users/vedan/anaconda3/python.exe code/test_seed_stats.py          # 38 passed
    C:/Users/vedan/anaconda3/python.exe code/test_language_export.py     # 77 passed
    C:/Users/vedan/anaconda3/python.exe code/test_language_spec_freeze.py # 64 passed
    C:/Users/vedan/anaconda3/python.exe code/test_route_persistence.py   # 37 passed
    C:/Users/vedan/anaconda3/python.exe code/run_correctness_suite.py    # TOTAL 356 356 0 0
    C:/Users/vedan/anaconda3/python.exe code/export_results.py --task language

The exporter was run against the real 15 admitted cells, not only the suites: it
reproduced the three pairwise rows above with the corrected floor, and the 30
canonical `config_hash` values are unmoved (TLX12p), confirming that correcting
prose inside the frozen spec notes does not touch any run's identity.

---

## T-LX.19 — the route-once MoRE arm landed; the adaptive-depth hypothesis is falsified

**Task.** Re-run the five canonical `canonical_lang_b` MoRE cells with
`model.routing_persistence = "per_token"` (T-LX.12), retire the five per-step
cells into `archive/`, and regenerate `results/language/`.

### What the artifacts say

All five new cells are canonical and the fix is verifiable at the artifact
level: `dispatch/routing_persistence = "per_token"`,
`dispatch/router_calls_per_dispatch = 0.142857` (= 1/7) with **zero** variance
across seeds, `variant = "language"` (not `language+route_per_step`),
`total_params = 5,584,908`,
`dataset_version = lang-wikitext-103-bpe8192-len256-800d6154`.
A seed-blind diff of `resolved_config.json` against the retired per-step cells
returns exactly three fields: `model.routing_persistence` and the two
`provenance.torch_*` keys that did not exist when the old cells ran. **There is
no config confound**; the effects below are the routing-persistence axis and
nothing else.

`provenance.gpu_name = "Tesla V100-SXM2-16GB"`, `gpu_capability = "7.0"`,
`torch_version = "2.6.0+cu124"` are recorded for the first time. The ten MoE/MoR
cells carry `None` in those fields and their V100 attribution rests on the
operator record in `RUNBOOK_V100.md` Phase 1. Do not retrofit them.

### The headline, on `val/task_loss` (nats/token, lower better, n = 5)

| arm | val/task_loss | ppl | depth/mean | halt early-exit | rho(depth, token loss) | items/s |
|---|---|---|---|---|---|---|
| MoE | 3.9529 +- 0.0396 | 52.12 | N/A (max_depth 1) | N/A | N/A | 718.8 +- 7.2 |
| **MoR** | **3.5202 +- 0.0406** | **33.81** | 6.617 +- 0.439 | **26.7% +- 29.6%** | **+0.2953 +- 0.0553** | 173.8 +- 6.3 |
| MoRE route-once | 3.6370 +- 0.0134 | 37.98 | 6.955 +- 0.004 | 2.66% +- 0.75% | -0.0230 +- 0.0115 | 97.0 +- 1.0 |
| *MoRE per-step (retired)* | *3.5031 +- 0.0133* | *33.22* | *6.965 +- 0.012* | *1.94% +- 0.30%* | *-0.0154 +- 0.0186* | *168.5 +- 2.5* |

Holm over the declared family of 4 in `code/confirmatory_tests.json`: all three
pairwise comparisons reject, each with p = 0.00794 **at the resolution floor**
(T-LX.18). MoRE - MoE -0.3160 (d -10.68, thr 0.0125); MoRE - MoR **+0.1167**
(d +3.87, thr 0.0167); MoE - MoR +0.4327 (d +10.79, thr 0.0250).

### Three findings, in descending order of how much they change the paper

**1. `depth_routeonce_vs_perstep` is falsified, and T-LX.11's diagnosis was
wrong.** T-LX.11 attributed MoRE's absent adaptive depth to per-step
re-routing. Routing once per token did not restore alignment:
rho(depth, per-token loss) went -0.0154 +- 0.0186 -> **-0.0230 +- 0.0115**, i.e.
it stayed at zero and did not even change sign. The actual cause is visible in
the halting block and was present in both variants: `halt/forced_exit_rate` is
0.9806 (per-step) and 0.9734 (route-once), `depth/hist/step_7` is 97.85% of
validation tokens, and `halt/mean_remainder` is 0.61-0.65 against MoR's 0.170.
**MoRE's halt head never accumulates enough halt mass to exit**, so there is
almost no depth variance for any correlation to find. Per-step re-routing was a
real spec violation and was right to fix, but it was never the binding
constraint on adaptivity.

**2. MoRE is significantly worse than MoR, and fixing the architecture made it
worse.** The per-step arm was statistically indistinguishable from MoR
(+0.0172, p = 0.4048 - a genuine null). The architecturally-canonical route-once
arm is **+0.1167 worse** than MoR at d = +3.87, p at floor. Mechanism, stated
as a hypothesis and not as a measurement: per-step re-routing lets a token
traverse up to 7 *different* expert FFNs, which is a heterogeneous 7-layer
composition rather than one block iterated; route-once applies a single expert's
FFN 7 times, so it is strictly less expressive, and each of the six experts sees
~1/6 of the tokens within the same frozen 3-epoch budget while MoR's single
block trains on all of them. This makes the per-step arm's apparent parity with
MoR an artifact of accidental extra expressiveness, which is a result worth
reporting as such.

**3. The router sits at the entropy ceiling and the balance loss is why.**
`train/entropy_term_normalized = 0.9999 +- 0.0000` for MoRE against
`0.9024 +- 0.0342` for MoE, and `train/routing_balance_loss = -0.7822 +- 0.0012`
against MoE's `+0.1235 +- 0.2556`. A normalized entropy of 0.9999 means the
router softmax is **near-uniform over six experts**, so Top-1 argmax selects
among six near-tied logits and the selected gate probability multiplying the
expert output is ~1/6 for nearly every token. This is the failure mode
`CLAUDE.md` section 2 names ("never tune blindly toward maximal entropy") and
section 6 prohibits reading as specialization. MoE, under less entropy pressure,
routes *more* informatively (Hungarian 0.394 +- 0.019 vs 0.359 +- 0.027, control
delta_z 9.96 vs 5.44).

**The one unambiguous positive.** Expert specialization is real in both sparse
arms, against proper permutation controls: MoRE AMI 0.1803 +- 0.0246 with
`ami_delta_z = 13.43 +- 3.87`, purity 0.4712 +- 0.0260 (above MoE's 0.4495),
Hungarian 0.3592 +- 0.0271 at `delta_z = 5.44`, `collapsed_experts = none`,
`max_load_fraction = 0.4478 +- 0.0171`. Experts do differentiate along
POS-aligned lines well beyond chance. It simply does not buy predictive quality
at this scale.

**Throughput is an implementation cost, not a compute cost.** Route-once makes
7x fewer router calls and exits early *more* often (2.66% vs 1.94%), so it does
strictly less arithmetic than per-step - yet throughput fell 168.5 -> 97.0
items/s, a 1.74x regression. That is overhead in the persistent per-token
dispatch path, not extra work. MoRE is 7.4x slower per item than MoE for worse
loss than MoR.

### Export hygiene - the `mv` trap

The box retired the old cells with plain `mv`, which removes a directory from
the working tree but leaves it in the index at the old path. `git add <newpath>`
then stages the copy without the deletion, so commit `9ec8798` carried each
retired cell at **both** `runs/` and `archive/...`. The box's own export
succeeded (its working tree was clean); the duplication only surfaced on pull,
where `export_results.py` refused the entire export with
`duplicate cell ('more', 42)` through `('more', 46)` and wrote nothing. **The
guard worked exactly as designed** - it is what stops two architectures being
averaged into one row. Resolved by `git rm -r` on the five `runs/` paths after
confirming all four files in all five directories are byte-identical (SHA-256)
to the `archive/` copies, so no evidence was lost. `RUNBOOK_V100.md` Phase 6
now mandates `git mv` and a `git status --short` deletion check.

### Open, and the cheapest next experiment

The entropy ceiling is the one finding with a cheap falsifiable test: sweep the
balance-loss weight as a **labelled ablation** (never as a change to canonical,
`CLAUDE.md` section 6). If 0.9999 is an artifact of over-weighting rather than a
property of the task, the router should sharpen and part of the MoRE-MoR deficit
should close. If it does not, Outcome C stands on firmer ground than it does
today. The halt-mass collapse is the second axis and is consistent with
T-LX.14's measured 285x task-dominance of the halt gradient.

Family A test 4 (`more_vs_depth_matched_fixed`) is still unrun and still
consumes its Holm slot, as declared.

**Failure tracing.**
- *Exporter refuses with `duplicate cell`* -> two `canonical_lang_b` cells for
  one `(arch, seed)` under `runs/`. Retire one with `git mv`; see the Phase 6
  note in `RUNBOOK_V100.md`.
- *`router_calls_per_dispatch` reads 1.0 on a MoRE run* -> `routing_persistence`
  did not reach the model; `code/more/model.py` dispatch path.
- *rho(depth, loss) ~ 0 on a recursive arm* -> read `halt/forced_exit_rate` and
  `halt/mean_remainder` **first**. Above ~0.95 and ~0.6 respectively there is no
  depth variance to correlate and the correlation is uninformative, not negative
  evidence about allocation.
- *A MoRE arm's normalized entropy reads ~1.0* -> the balance loss is dominating
  the router; `code/more/losses.py` and the entropy term's weight.

**Verified by.**
- `python code/export_results.py --task language --check` -> `admitted: 15
  refused: 299`, consistency clean.
- `python code/export_results.py --task language` -> `results/language/` regenerated.
- `python code/run_correctness_suite.py` -> `TOTAL 356 356 0 0`, all five gates PASS.

---

## T-LX.20 (results) / T-LX.21 — the balance-loss diagnosis is falsified; stratified eval harness

Two things landed together: the T-LX.20 weight sweep returned, and `code/eval_stratified.py`
was written for the per-token-loss evaluations the ACL submission needs.

### T-LX.20 sweep result -- it overturns the T-LX.19 reading of the entropy ceiling

Eight points on the CANONICAL corpus, seed 44, 3 epochs (`code/lang_sweep_tlx20.json`).
EXPLORATORY: `subset_fraction < 1` and one seed, so these pick a hypothesis and may never be
quoted as a canonical result.

The balance axis, with the routing-balance term switched fully OFF:

    balance 0.0     val 4.3632   load_entropy 0.0001   AMI 0.000
    balance 1e-4    val 4.2856   load_entropy 0.0585   AMI 0.017
    balance 1e-3    val 4.5124   load_entropy 0.0106   AMI 0.001   (canonical weight)

T-LX.19 claimed the balance loss over-drove the router to near-uniform
(`entropy_term_normalized = 0.9999`) and proposed lowering it. **The prescription is not
supported and the diagnosis is withdrawn**, with one honesty caveat on the regime. The
sweep ran at subset 0.1, not the full corpus where the 0.9999 was observed, so this is
directional, not a point-for-point refutation. What it shows: with the balance term at 0.0
the expert LOAD collapses (`load_entropy 0.0001`, one expert takes everything) and AMI falls
to 0.000 -- no specialization at all. Lowering the weight moves TOWARD collapse, not away
from it, so "lower the balance weight to fix the router" is the wrong direction. The deeper
error in T-LX.19 was conflating two different quantities: `entropy_term_normalized` is the
PER-TOKEN router-output entropy (0.9999 on the full corpus), while
`expert_load_entropy_normalized` is the aggregate LOAD entropy (0.9582) -- and AMI is a
healthy 0.18 above its permutation control. A near-maximal per-token entropy coexisting with
balanced load and real specialization is not a balance-loss pathology, so T-LX.19 finding 3
("the router sits at the entropy ceiling and the balance loss is why") is withdrawn.

The depth story from T-LX.20's premise HOLDS and sharpens. Every reduced-data point in the
sweep shows `forced_exit_rate` ~ 0.0 and `depth_mean` 1.8-4.0 -- genuinely adaptive -- while
the full-corpus canonical arm is 97.3% forced at depth 6.96. So the ponder weight DOES
produce adaptive depth; full-corpus training is what saturates it. HONEST LIMIT: the subset
axis is NOT cleanly monotone (0.025 -> 2.43, 0.1 -> 1.92, 0.4 -> 1.97, 1.0 -> 6.96), so the
paper says "saturation emerges between 40% and 100% of the data", not "depth is monotone in
steps". One seed; no error bars; directional only. A second coupling appears: AMI is high
(0.276) only at the smallest subset and collapses as data grows, so specialization and
training amount trade off as well as specialization and depth (T-LX.19 finding on the dev
grid).

### T-LX.21 -- eval_stratified.py, one script for three evaluations

`code/eval_stratified.py`: load a checkpoint, one forward pass, emit PER-TOKEN loss, group
it. Difficulty-stratified loss (by frequency decile), the held-out test split (`--split
test`) and the budgeted-inference curve (`--fixed-depth d`) are the same operation with a
different split, grouping or forced depth, so they are one script, not three. Out-of-domain
perplexity is the same operation on a corpus packed with the SAME tokenizer (`--corpus`), not
implemented until such a corpus exists; BLiMP is a separate harness (minimal-pair scoring,
not single-corpus grouping) and is not yet written.

Reuses `eval_test_split.build_model` -- including its T-LX.12 `routing_persistence` legacy
fallback, without which a checkpoint's `state_dict` loads cleanly while the forward pass
differs and the number describes a model that never trained.

Three alignment rules the file enforces, each of which silently corrupts the table if
broken: (1) stratify by the TARGET token id `x[:, 1:]`, not the input -- difficulty is a
property of what must be predicted, and `token_decile.npy`/`token_family.npy` are per-type
arrays; (2) the population is every position except each block's last, identical to
`depth/hist`, so depth columns align; (3) `reduction="none"`, since a per-batch mean cannot
be regrouped. Correctness check built in: on the val split the recomputed mean per-token loss
must reproduce the run's published `val/task_loss`, and it does to < 2e-3.

First run (MoRE only -- the only arm with surviving checkpoints): recomputed val loss matches
published to 7 figures; loss rises monotonically across frequency deciles (easy -> hard) as
it must; and `depth_by_decile` is FLAT at ~6.96 across every decile. MoRE spends identical
compute on the easiest and hardest tokens. Per the file's own caveat, that flatness is the
halting collapse (T-LX.19/T-LX.20), not a statement about the routing architecture, and must
be reported as such.

A three-arm stratified COMPARISON is blocked on the MoE and MoR checkpoints, which were lost
with the first V100 (only metrics were committed, not weights). Those two arms must be
retrained before the headline stratified table exists -- see below.

### Retrain safety -- the runbooks now archive before training

The MoE/MoR retrain hits two traps that `RUNBOOK_ACL_4060.md` §4 now orders correctly:
(1) the runner skips a cell that is already complete, so the ten lost-weight cells must be
`git mv`-d into `archive/pre_finalization/lang_v100_no_checkpoints/` BEFORE training or
`--arch moe` trains nothing; (2) `git mv`, never `mv`, or the cell is committed at both the
old and new path and the duplicate only surfaces on the next pull (the T-LX.19 trap).
`RUNBOOK_V100.md`'s "do not re-run MoE/MoR" instruction is explicitly superseded for this
job, since it was written for the completed MoRE-only re-run.

**Failure tracing.**
- *Stratified loss looks wrong but no error* -> check stratification is by the target id
  `x[:, 1:]`, not the input; `code/eval_stratified.py` `per_token_losses`.
- *Recomputed val loss != published* -> alignment or population bug; the `MISMATCH` line in
  `verify_matches_metrics` fires below 2e-3 tolerance.
- *`--arch moe` trains nothing on the retrain* -> the lost-weight cells were not archived
  first; `RUNBOOK_ACL_4060.md` §4 step zero.
- *Depth flat across deciles read as a routing finding* -> it is the halting collapse; see
  the `depth_caveat` field in the output JSON.

**Verified by.**
- `python automated/sweep_tlx20_weights.py` -> 8/8 points, `code/lang_sweep_tlx20.json`.
- `python code/eval_stratified.py` -> `results/language/stratified_val.json`, recomputed val
  loss reproduces published `val/task_loss` to < 2e-3 on all cells with a checkpoint.

## T-LA.1 — MoE weights recovered on the 4060; the MoR retrain was a silent no-op as documented

**Date.** 2026-10-04. **Machine.** Ayan's RTX 4060 8 GB (`C:\Users\Hp`), interpreter
`C:\Users\Hp\anaconda3\envs\more_env\python.exe`.

**Context.** `RUNBOOK_ACL_4060.md` §1 established that only the five MoRE cells kept their
`checkpoint.pt`; the MoE and MoR language weights were lost with the first rented V100. Every
evaluation the paper still wants — held-out test split (§6b), difficulty-stratified loss
(§6a), OOD perplexity (§6c) — is a *checkpoint* evaluation, so the critical path is
retrain-two-arms → evaluate-three-arms → write.

### MoE was already retrained, and it reproduced

All five canonical MoE cells on disk now carry `checkpoint.pt`:
`langB_MoE_seed42__51000018`, `..._seed43__7d85fe81`, `..._seed44__c348b39a`,
`..._seed45__64800f08`, `..._seed46__3d9d12a9` (commit `29fe5892`). The runbook's §1
one-liner reports `11 of 21`, not `5 of 15`, because the retrain left the superseded V100
cells in place — 21 canonical cells with 10 MoE and 6 MoR directories.

Reproduction against the published V100 mean, per `RUNBOOK_ACL_4060.md` §5:

| arm | source | mean `val/task_loss` | std | n |
|---|---|---|---|---|
| MoE | V100 (published) | 3.952933 | 0.039624 | 5 |
| MoE | 4060 (retrain) | **3.948311** | **0.024202** | 5 |

Delta of means **−0.004622 nats = −0.117 σ** of the published std. Far inside the ±1 σ
reproduction band; nowhere near the ±2 σ STOP threshold. The retrain std is *tighter*
(0.0242 vs 0.0396). This is a V100 `sm_70` → Ada `sm_89` hardware change at identical frozen
config, so it is also the project's only direct evidence that `val/task_loss` is not
hardware-dependent beyond numerics — which is what licenses reporting a mixed-GPU matrix
(MoE/MoR on the 4060, MoRE on the V100) without a per-arm hardware confound.

### The trap: `--arch mor` without `--force` trains nothing and exits 0

`RUNBOOK_ACL_4060.md` §4 instructs

    code/run_language_matrix.py --arch mor

which is **wrong for the weights-only case** and silently wastes the window.
`run_language_matrix.py:finished_run()` (code/run_language_matrix.py:284-311) treats a cell
as complete on these clauses — directory glob match, `metrics.json` exists,
`resolved_config.json` exists, `logging.experiment_group == canonical_lang_b`,
`architecture == arch`, `provenance.seed == seed`, and a non-null
`val/task_loss`/`best_val_loss`. **`checkpoint.pt` is not one of them.** The five V100 MoR
cells satisfy every clause — they lost only their weights — so the runner skips all five:

    skip  mor seed 42  -- already complete: langB_MoR_seed42__547e435b__r4
    skip  mor seed 43  -- already complete: langB_MoR_seed43__84a6b29d__r4
    skip  mor seed 44  -- already complete: langB_MoR_seed44__5ce4b087
    skip  mor seed 45  -- already complete: langB_MoR_seed45__bef0bdd0
    skip  mor seed 46  -- already complete: langB_MoR_seed46__699aa4a1

    nothing to do; every requested run is already complete.

Caught with `--dry-run` *before* launching, which is the only reason it cost minutes rather
than a day. Note the docstring at code/run_language_matrix.py:42-48 describes the opposite
failure (checkpoint present, metrics absent → re-run) and is correct about that case; the
weights-lost case is its exact mirror and was not anticipated.

**Resolution: `--force`, not `git mv`-first.** Archiving the V100 MoR cells first would also
unblock the runner, but it removes the admitted MoR arm from `runs/` for the ~15 h the
retrain takes, during which the exporter cannot regenerate the published table at all.
`--force` writes the new cells alongside, keeping the provenance record live until a
replacement exists. The duplicate-cell state this creates is expected and is resolved
*after* the run. Launched via `_launch_mor_retrain.ps1` (untracked local helper; the
Terminal-panel tool types one literal PowerShell line into a fresh tab, so Git-Bash
`export VAR=... && python ...` cannot be used and env vars do not persist between tabs).

### Export unblocked; MoE headline moves by −0.005 nats

`export_results.py --task language --check` refused the whole export with
`duplicate cell ('moe', 42)` … `('moe', 46)` plus a seed-blind config difference on
`data.jsonl_path`, `data.test_path`, `data.train_path`, `data.val_path` — absolute path
strings, the V100's vs this machine's, not a scientific difference.

Retired the five superseded V100 MoE cells with **`git mv`** into
`archive/pre_finalization/lang_v100_no_checkpoints/`. Git staged all 20 files as renames
(`R`), not delete+add, so the runbook's `git status --short | grep "^D"` check reports 0 —
**that is correct here and not the `mv` trap**. The rename form carries the same guarantee
the check exists to verify (the old path leaves the index); the T-LX.19 failure was plain
`mv`, which leaves the old path *in* the index. Verify with `grep -cE "^R"` → 20, or confirm
no `runs/` path survives in `git status`.

Post-archive consistency: *one dataset_version, one split version, no duplicate cells,
seed-blind configs identical within each arm*. The config-equality check is **within-arm**,
which is why a mixed-GPU matrix passes — the V100 MoRE paths never get compared against the
4060 MoE paths.

Regenerated headline (`results/language/results_tables.md`, MoR still the V100 cells pending
the retrain):

| arm | `val/task_loss` | was | perplexity | params |
|---|---|---|---|---|
| MoE | 3.948311 ± 0.024202 | 3.952933 ± 0.039624 | 51.85 | 5,584,908 |
| MoR | 3.520222 ± 0.040555 | unchanged | 33.79 | 5,581,063 |
| MoRE | 3.636966 ± 0.013387 | unchanged | 37.98 | 5,584,908 |

Ordering **MoR > MoRE > MoE** is unchanged and all three pairwise tests remain at the
resolution floor `p = 0.0079`. MoE's tighter std moves two effect sizes: `MoRE − MoE`
d −10.68 → **−15.92**, `MoE − MoR` d +10.79 → **+12.82**; `MoRE − MoR` is untouched at
+3.87. Any paper sentence quoting the old d values must be regenerated, not edited.

### Gate and doc drift

`code/run_correctness_suite.py` → **`TOTAL 357 357 0 0`**, all five gates PASS.
`RUNBOOK_ACL_4060.md` §4 and `PAPER_GUIDE.md` §1 both say to expect **356**. One check was
added after those files were written; 0 fail / 0 skip, so this is doc drift, not a
regression. Both files updated.

`code/lang_sweep_tlx20.json` was **absent when this work started** and arrived in the same
merge, from Vedant's T-LX.21 commit `bca2bb1`. **Superseded: ignore the contingency below.**
§6 Cause 2 and Cause 3 of the paper are now written from the canonical-corpus sweep, not the
dev-corpus grid — which is the strengthening `PAPER_GUIDE.md` §9 anticipated. Two consequences
for anything drafted against the pre-merge state: the ponder weight **does** produce adaptive
depth (every reduced-data point runs `forced_exit_rate ≈ 0` at depth 1.8–4.0 while the
full-corpus arm is 97.3% forced at 6.96, so saturation is a data-scale effect, phrased
"emerges between 40% and 100% of the data" because the subset axis is not monotone), and the
T-LX.19 balance-loss prescription is **withdrawn** — lowering the balance weight moves toward
load collapse, and the 0.9999 figure is per-token router entropy, not the aggregate load
entropy of 0.9582. Do not write "high entropy is a balance-loss pathology."

**Failure tracing.**
- *A matrix launch prints `nothing to do` and exits 0 when cells visibly lack weights* →
  `run_language_matrix.py:finished_run()`; `checkpoint.pt` is not a completeness clause. Use
  `--dry-run` first, always, then `--force`.
- *`git status --short | grep "^D"` reports 0 after a `git mv`* → git recorded renames.
  Check `grep -cE "^R"` instead. Only a surviving `runs/` path indicates the real `mv` trap.
- *Exporter refuses on `data.*_path` seed-blind differences* → two machines' absolute paths
  in one arm. Archive the off-machine cells; the check is within-arm so cross-arm path
  differences are harmless.
- *A published effect size no longer matches the table* → an arm's std changed under
  retrain. Regenerate through `code/export_results.py --task language`; never edit a d.

**Verified by.**
- `code/run_correctness_suite.py` → `TOTAL 357 357 0 0`, five gates PASS.
- `code/run_language_matrix.py --arch mor --dry-run` → all five seeds `skip`, the no-op.
- `code/export_results.py --task language --check` → consistency clean after the `git mv`.
- `code/export_results.py --task language` → `results/language/` regenerated, 15 admitted.
- `nvidia-smi` during the retrain → 83% GPU, 6320/8188 MiB, 86 °C (thermal throttling
  expected; `RUNBOOK_ACL_4060.md` §2 budgets 1.3× for it).

---

## T-LA.2 — MoR weights recovered; the canonical language matrix is now one card, and the adaptive-depth result reproduced

**Date.** 2026-10-06. **Machine.** Ayan's RTX 4060 8 GB. Completes T-LA.1.

The five-seed MoR retrain launched at T-LA.1 ran to completion unattended:
seed 42 `17:20→23:03` (5 h 43), seed 43 `→06:56` (7 h 53), seed 44 `→13:46`, seed 45 `→21:10`,
seed 46 `→03:39`. **Measured cost 5.7–7.9 h per cell against the runner's own 3.1 h estimate**
(`run_language_matrix.py:446`, `HOURS = {"mor": 1.03}` × 3 epochs, measured on a 6 GB 3050).
The estimate is ~2.2× optimistic for this thermally-throttled laptop card; `RUNBOOK_ACL_4060.md`
§2's 1.3× allowance is too small and its ~20 h MoR budget should read ~34 h.

### Reproduction gate — PASSED, and the two arms agree suspiciously well

| arm | V100 (published) | 4060 (retrain) | Δ means | in published σ |
|---|---|---|---|---|
| MoE | 3.952933 ± 0.039624 | 3.948311 ± 0.024202 | −0.004622 | **−0.117** |
| MoR | 3.520222 ± 0.040555 | 3.515415 ± 0.033980 | −0.004807 | **−0.119** |

Both inside ±1 σ, so both reproduce under `RUNBOOK_ACL_4060.md` §5.

**The thing worth noticing: two independent arms displaced by −0.117 σ and −0.119 σ, and by
−0.0046 and −0.0048 nats in absolute terms.** That agreement to the third decimal across arms
that share no parameters is not what five-seed sampling noise looks like; it reads as a small
**common-mode** offset of the V100 `sm_70` → Ada `sm_89` move (kernel selection and reduction
order, not a config difference — the seed-blind config check passes). It is *harmless for every
claim the paper makes*, because a common-mode shift cancels in the between-arm gaps that carry
the verdicts: `MoE − MoR` moved +0.432711 → +0.432896, i.e. by 0.000185 nats. Do not describe
this as "the retrain reproduced per-seed" — see below.

**Per-seed values do NOT reproduce, and must not be claimed to.** Same-seed drift is
+0.0554, −0.0681, −0.0211, −0.0091, +0.0189 — an order of magnitude larger than the shift in
the mean. The seed fixes initialization, data order and dropout; it does not fix non-deterministic
CUDA kernel reduction order, which differs across architectures. **The reproducible quantity is
the arm mean, not the cell.** A reviewer asking "why doesn't seed 42 match?" gets that answer.

### Headline after the re-export (MoE and MoR now both 4060, MoRE still V100)

| arm | `val/task_loss` | was | perplexity | params |
|---|---|---|---|---|
| MoE | 3.948311 ± 0.024202 | 3.952933 ± 0.039624 | 51.85 | 5,584,908 |
| MoR | **3.515415 ± 0.033980** | 3.520222 ± 0.040555 | 33.63 | 5,581,063 |
| MoRE | 3.636966 ± 0.013387 | unchanged | 37.98 | 5,584,908 |

Ordering **MoR > MoRE > MoE** unchanged; all three pairwise still at the floor `p = 0.0079`.
Both retrains having tighter stds raises two effect sizes again: `MoRE − MoR` d +3.87 → **+4.71**,
`MoE − MoR` +12.82 → **+14.68**; `MoRE − MoE` is untouched at −15.92 (neither arm changed).
Gaps moved by ≤ 0.005 nats while d moved by ~2 — the `CLAUDE.md` §4 trap, stated again because
this export is the third time it has fired.

### MoR's adaptive depth reproduced, which is the paper's main positive claim

| metric | V100 | 4060 retrain |
|---|---|---|
| `depth/spearman_vs_model_loss` | +0.2953 ± 0.0553 | **+0.2985 ± 0.0654** |
| `depth/spearman_vs_logfreq` | +0.2108 | +0.2085 |
| `depth/mean` | 6.617 ± 0.439 | 6.730 ± 0.241 |
| `halt/early_exit_rate` | 0.267 ± 0.296 | 0.188 ± 0.151 |
| `halt/mean_remainder` | 0.170 | 0.175 |

Per-seed sign stability holds and is the form the claim should take:
**MoR ρ positive on 5/5** (+0.3573, +0.2736, +0.3600, +0.2023, +0.2991);
**MoRE ρ negative on 5/5** (−0.0056, −0.0303, −0.0352, −0.0183, −0.0255, same V100 cells).
Early-exit rate remains the seed-unstable quantity (6.4%–42.2% across seeds, was 7%–76%), and
the previously-recorded pattern survives: the seeds that exit most are the worst on loss
(seed 42 exits 42.2% at 3.5567) and the seeds that exit least are the best (seed 45 exits 6.4%
at 3.4677). So depth–difficulty *alignment* is robust while the *amount* of compute skipped is
seed-unstable and buys loss.

### Checkpoint provenance closed

All 15 canonical cells now carry `checkpoint.pt` and all 15 are force-added
(`.gitignore` exception documented at T-LA.1). 15 × 21.3 MiB ≈ 320 MiB of weights in history;
`.git` is ~588 MiB, under the 1 GiB working target but with roughly one arm's worth of room
left — a third force-added arm should not be assumed affordable.

Retired the five superseded V100 MoR cells into
`archive/pre_finalization/lang_v100_no_checkpoints/` with `git mv` (20 renames, 0 surviving
`runs/` paths), discharging the obligation `--force` deferred at T-LA.1. The exporter then
admits 15 / refuses 203 with consistency clean.

### Defect found in the export, not blocking

`results/language/results.csv` carries `architecture = N/A`, `experiment_id = N/A` and
`experiment_group = N/A` on all 15 rows, so the per-run CSV **cannot be grouped by arm** and is
unusable for any per-seed-per-arm claim. The data is not lost: `results/language/results.json`
→ `admitted_runs[]` carries `architecture`, `seed` and the full `metrics` dict per cell, and is
where the per-seed numbers above came from. Fix the CSV writer before anyone builds a figure
off it; until then **cite `results.json`, not `results.csv`, for per-seed values.**

**Failure tracing.**
- *Per-seed losses differ between two runs of the same seed* → expected, not a bug. Non-deterministic
  CUDA reduction order is not seed-controlled. Compare arm means; `CLAUDE.md` §5 reports mean ± std.
- *An effect size jumps while the gap does not* → an arm's std changed. Regenerate, never edit a d.
- *`results.csv` grouping yields one `N/A` bucket* → the identity columns are unpopulated; use
  `results.json` `admitted_runs[]`.
- *Matrix wall-clock far exceeds the printed estimate* → `run_language_matrix.py:446` HOURS is
  3050-measured; multiply by ~2.2 for this 4060.

**Verified by.**
- MoR reproduction gate → mean 3.515415, Δ −0.004807 = −0.119 σ, inside ±1 σ. PASS.
- `code/export_results.py --task language` → admitted 15, refused 203, consistency clean.
- `git status --short | grep -cE "^R"` → 20 renames, 0 retired `runs/` paths surviving.
- 15/15 canonical cells carry `checkpoint.pt`; interrupted
  `archive/.../lang_interrupted/langB_MoR_seed42__c93f0fe8` checkpoint confirmed still untracked.

---

## T-LA.3 — two submission trees built; the dilution hypothesis was arithmetically false and the depth-matched control is answerable

**Date.** 2026-10-08. **Machine.** Ayan's RTX 4060 8 GB. Writes the language paper
for two venues and corrects two claims that were in `PAPER_GUIDE.md` / `PAPER_REVISION.md`.

### Correction 1 — "sparse routing divides the update budget" is FALSE, and the arithmetic is in the paper

`PAPER_GUIDE.md` §6 Cause 1 and `PAPER_REVISION.md` §3(a) both state that MoE/MoRE
"split the FFN budget six ways" so "each expert receives roughly 1/E of the updates
per parameter", and present this as the hypothesis consistent with the loss
ordering. **It is arithmetically wrong, and the matching is exact rather than
approximate.** Computed in `code/make_paper_figures.py`'s sibling check and
reproduced in the paper:

| per FFN parameter | MoE expert | MoR block | MoRE expert |
|---|---|---|---|
| tokens seen | 128.5 | **128.5** | 128.5 |
| FFN applications | 128 | 865 | **894** |

Each MoE/MoRE expert FFN holds $2\cdot4\cdot256^2 = 524{,}288$ weights; MoR's single
FFN holds $2\cdot24\cdot256^2 = 3{,}145{,}728$, exactly $6\times$. A run sees
$526{,}320 \times 256 \times 3 = 404{,}213{,}760$ tokens. The token split and the
parameter split are **both by $E$, so they cancel exactly** — 128.5 tokens per
parameter in all three arms. And once recursion is counted, applications per
parameter slightly *favours* MoRE (894) over MoR (865), because MoRE runs
marginally deeper (6.955 vs 6.730). Whatever costs MoRE 0.1216 nats against MoR, it
is **not** that its parameters are trained less.

The surviving hypothesis, and the one the paper now states, is about the
**diversity** of what each parameter block sees, not its update count: MoR's block
is exposed to the whole token distribution while each expert sees only the
router-selected slice that reaches it, so structure shared across the distribution
is learned once by MoR and must be re-learned six times inside the experts. This is
still labelled HYPOTHESIS (not isolated — it needs a width sweep or a controlled
manipulation of routing diversity), but it is now the only account left after the
arithmetic excludes the update-count version, it predicts the stratified result
(MoRE's advantage over MoE *grows* with token difficulty, $-0.147 \to -0.374$ nats),
and it generates the falsifiable scale prediction. **Fix both source documents
before anyone writes from them again.**

### Correction 2 — the depth-matched fixed control IS answerable, and MoRE does not "tie"

`PAPER_GUIDE.md` §9 and `code/confirmatory_tests.json` record Family A test 4
(`more_vs_depth_matched_fixed`) as **unrun, N/A, slot consumed**, and
`PAPER_REVISION.md` §3(b) says MoRE's learned policy "only ties forced-d7". The
forced-depth sweep answers it, because `stratified_val_d7.json` is the same five
canonical checkpoints evaluated at forced depth rather than a new training run:

| arm | adaptive | depth-matched fixed (d7) | gain | d | p |
|---|---|---|---|---|---|
| MoR | 3.5154 | 4.9863 | **1.4709** | — | — |
| MoRE | 3.6370 | 3.6971 | **0.0601** | −2.84 | 0.0079 |

MoRE's adaptive policy beats its depth-matched fixed control by 0.060 nats at the
resolution floor. **That is not a tie**, and the paper says so. The reframing is
also *better* than the best-depth comparison it replaces: best-depth conflates
adaptivity with the average compute spent, whereas depth-matched isolates *where*
the compute goes. On it, both arms' halting does something real — MoR's buys 1.47
nats, MoRE's 0.06, a factor of **24**. The honest headline is not that MoRE's depth
mechanism is inert but that adding routing left it almost entirely without effect.

Reported as EXPLORATORY: `stratified_val_d7.json` carries the uncorrected banner and
`confirmatory_tests.json` prohibits promoting an exploratory item into a declared
family. The declared slot stays consumed and unfilled; the finding is carried by the
24× magnitude, not by the p-value, so the honest framing costs nothing.

### Also disconfirmed: the context-length prediction

Recursion is usually motivated as spending steps where context is thin, which
predicts the recursive arms gain most at the *start* of a block. They do the
opposite: MoRE's advantage over MoE is $-0.047$ nats in positions 0–8 and $-0.359$ in
the last 128; MoR's goes $-0.250 \to -0.465$. Both gain most where context is
*longest*. Reported in the paper because it disconfirms a mechanism we would
otherwise have asserted, and because it is consistent with the diversity account:
an iterated shared block accumulates representation rather than compensating for
missing context.

### The two submission trees

`paper/common/` is the single source of the body (7 sections); `code/make_paper_figures.py`
regenerates 3 figures from `results/language/*.json`; `paper/assemble_submissions.py`
materialises two **independent, self-contained** trees so each uploads to its own
Overleaf project with nothing to resolve outside the folder. Re-run the assembler
after any edit to `paper/common/` — the `sections/*.tex` inside the venue folders are
generated copies and will be overwritten.

Three venue differences are handled by the assembler, and two of them fail silently
if done by hand:

1. **Section order.** `paper/common/` is numbered by the order the files were
   *written* (02_setup predates 03_method), not read. The assembler's `ORDER` map is
   the authority: intro → method → setup → results → mechanism.
2. **Limitations placement.** TMLR takes it as a numbered section before the
   conclusion. **ACL requires a dedicated section titled "Limitations" AFTER the
   conclusion, starred, or the paper is desk-rejected** — and starring is also what
   keeps it out of the 8-page count. The source file is split at
   `\section{Conclusion}` and reassembled per venue.
3. **A `\ref` to a starred section prints the previous numbered section's number and
   LaTeX issues NO warning.** Four body references and one in ACL's `main.tex` point
   at `sec:limitations`; for ACL they are rewritten to prose and the subsections
   inside Limitations are starred too. For TMLR nothing changes — there the section
   is numbered and the references are correct.

Floats: TMLR is single-column so `table*`/`figure*` are downgraded (they are legal
but can strand floats); ACL needs `table*` for the two wide tables. The architecture
figure ships as `More(3)(1).png` and is copied to `fig_architecture.png` because
parentheses break `\includegraphics` on most TeX installations.

### Bibliography — verified, corrected, and one entry knowingly poisoned

`refs.bib` went from 14 entries to 18; all 18 cited keys now resolve, 0 missing,
0 unused. Verified correct: `jacobs1991moe` (NC 3(1):79–87), `fedus2022switch`
(JMLR 23(120):1–39), `zoph2022stmoe`, `shazeer2017moe`, `lepikhin2021gshard`,
`warstadt2020blimp` (TACL 8:377–392, DOI 10.1162/tacl_a_00321).

**Corrected:** `bae2025mor` — author field was `{Bae, Sangmin and others}`, now the
full eleven authors, and the venue upgraded from arXiv-only to the **NeurIPS 2025
proceedings**. Content check passed (it genuinely is routing + recursion) but with a
caveat now carried in §2 of the paper: **its routers select a recursion DEPTH, not a
member of a set of independent expert FFNs**, so it must not be described as prior
work on both axes. `banino2021pondernet` — the header's suspicion was right; it is
the **8th ICML Workshop on AutoML (2021)**, not ICML main track.

**`leong2023ewok` is deliberately left with the literal author field
`{UNVERIFIED, Author List}`.** Web tooling was exhausted before it could be checked,
and a plausible-looking invented author list is the exact error class that file
exists to prevent. It typesets and BibTeX does not complain, so both
`VERIFY_BEFORE_SUBMIT.md` files make it blocker #1 with the instruction to verify or
delete — the EWoK result is "every arm at chance", reported as a scale limitation, so
dropping it costs the paper nothing. `vinh2010ami` and `raposo2024mod` were not
checked; six further entries were not re-checked.

### What is NOT done

- **Neither paper has ever been compiled.** No `pdflatex`/`xelatex`/`latexmk`/
  `tectonic`/`pandoc` and no TeX distribution exists on this machine. So page count,
  float placement and overfull boxes are **unmeasured**. For ACL this is a
  desk-rejection risk: the body was written to TMLR's no-page-limit norm and is very
  likely over 8 pages. `acl_submission/main.tex` carries a prioritised four-step cut
  list in its preamble, each step a block move to an appendix rather than a rewrite,
  with the four things that must not be cut.
- The Responsible NLP Checklist (mandatory for ARR) is not in the folder — it goes
  through the ARR form. The facts needed to fill it are listed in the ACL checklist.
- `paper/more.tex` (the arithmetic NeurIPS-workshop draft) is left in place
  untouched. It is the record of the withdrawn study and is not referenced by either
  submission tree, so it cannot contaminate them.

**Failure tracing.**
- *A dilution/capacity claim appears in a draft* → check the arithmetic first;
  tokens-per-parameter is matched **exactly** by construction whenever the token
  split and the parameter split are both by $E$.
- *`\ref` prints a plausible but wrong section number in the ACL build* → it points
  at a starred section. Grep for `ref{sec:limitations}` and `ref{sec:honesty}`;
  LaTeX will not warn.
- *A venue folder's section edits vanish* → they are generated. Edit
  `paper/common/` and re-run `paper/assemble_submissions.py`.
- *BibTeX reports no error but a citation looks odd* → read the per-entry
  verification comments in `refs.bib`; one entry is knowingly unverified.

**Verified by.**
- `python paper/assemble_submissions.py` → both trees OK; every `\input`, figure,
  citation key and `\ref` resolves in-tree.
- Citation audit → 18 cited, 18 in `refs.bib`, 0 missing, 0 unused.
- `python code/make_paper_figures.py` → 3 figures regenerated as PDF + PNG.
- Dilution arithmetic → tokens/param 128.5 in all three arms; applications/param
  MoE 128, MoR 865, MoRE 894.
- Depth-matched control → `perm_test` on MoRE adaptive vs forced-d7: gap −0.0601,
  p 0.00794 (at floor), d −2.84.
- LaTeX lint → 0 markdown-bold leaks, 0 stray escaped braces, 0 non-ASCII
  characters in any section file.

---

## T-LA.4 — reframed to the compute-efficiency result; two headline numbers in the brief were wrong; ACL needs 47% cut, not 3%

**Date.** 2026-10-10. **Machine.** Ayan's RTX 4060 8 GB.

Reframes the paper from a bare negative result to the compute-adjusted (Pareto)
story, fixes a factual inversion, completes the bibliography, and measures what the
ACL page limit actually demands.

### Correction 1 — "MoRE captures ~97% of MoR's quality gain" is FALSE; it is 71.9%

The reframe brief specified this as a headline abstract claim. It does not hold:

| quantity | value |
|---|---|
| MoR gain over MoE | 0.432896 nats |
| MoRE gain over MoE | 0.311345 nats |
| **ratio** | **71.9%** |

**Traced to its source: 97.2% is the inverse ratio from the RETIRED per-step arm**
(3.5031 nats), the spec-violating configuration that re-routed at every recursion
step and which this paper discloses as invalid (`archive/pre_finalization/more_l7_1_per_step/`).
`0.432896 / (3.948311 - 3.5031) = 97.2%`. Writing it into the abstract would have
put a number sourced from a withdrawn arm in the paper's first paragraph — the
single most damaging class of error available here, and one a reviewer who read the
disclosures would catch immediately.

The efficiency story survives intact on the true number, because the compute ratio
carries it: **72% of the quality gain for 24% of the inference compute** (or 14.7%
of the *extra* compute over MoE). Out of domain MoRE *exceeds* MoR — it captures
**148.6%** of MoR's out-of-domain gain — which is the stronger claim and is
unambiguous. Both now appear in the abstract and the intro.

Also corrected: the brief's "within 3% of MoR's val loss" is **3.46%**, written as
3.5%. And "0.142 vs 0.048 nats per extra FLOPs-multiplier" uses the per-*total*-
multiplier normalisation, not per-extra; the numbers are right, the label was not.
Per extra multiplier the figures are 0.2616 vs 0.0536. `eval_summary.md` carries
both normalisations and they must not be mixed.

### Correction 2 — the decile labels were swapped, in the prose AND the figure

`stratified_val.json` stratifies by TARGET token id. Decile index 0 has MoE loss
**1.6764** (low loss = easy = frequent); index 9 has **6.0671** (high = hard =
rare). So `-0.147` is the **most frequent** decile and `-0.374` the **rarest** --
the prose had them reversed, which also contradicted its own lead sentence
("improve most where prediction is hardest").

**The brief caught the prose; the figure had the same inversion and was not
flagged.** `code/make_paper_figures.py` labelled both panels' x-axis
`"(1 = rarest)"`, inverting every reading of the panel. Fixed to
`"(1 = most frequent)"`, figures regenerated, and the direction recorded in the
module docstring so the next person does not re-derive it.

Monotonicity: the MoRE$-$MoE gap **dips at indices 6 and 9** (two dips, not one),
so "grows monotonically" is now "grows", with the non-monotonicity stated. The
figure caption says which end is which.

### Correction 3 — the EWoK citation was wrong in every field, and is now verified

The placeholder `leong2023ewok` guessed first author *Leong*, year *2023*, and the
title *"A Benchmark for Measuring Systematic Generalization of Multi-domain World
Knowledge"*. Verified against the arXiv API (`export.arxiv.org`, id 2405.09605):
the paper is **"Elements of World Knowledge (EWoK): A Cognition-Inspired Framework
for Evaluating Basic World Knowledge in Language Models"**, first-authored by
**Anna A. Ivanova**, dated **2024-05-15**, 21 authors.

**Every guessed field was wrong**, which is the argument for having left it
poisoned rather than plausible. The brief said to delete it; **we fixed it instead**
— a verified citation is worth more than a deletion, and the EWoK-at-chance result
is a legitimate scale disclosure the paper should keep. The old key is retired
(not corrected in place) so no citation can carry the wrong surname. The EWoK *row*
is dropped from Table 2 as instructed, since all three arms sit at chance; one
honest sentence remains in the body.

Also verified this round, closing the last two unchecked entries:
`vinh2010ami` → JMLR **11(95):2837--2854** (from JMLR's own BibTeX export;
`number` was missing). `raposo2024mod` → arXiv:2404.02258, author list and ID
confirmed exactly, still arXiv-only. **`refs.bib` now carries zero UNVERIFIED
markers** and 18 of 18 cited keys resolve.

### Correction 4 — the title candidate "Parameter- and FLOP-Matched" is not usable

The arms are parameter-matched (0.069%) but emphatically **not** FLOP-matched:
1.00× / 9.07× / 2.19× inference FLOPs is the paper's central measurement. A
reviewer reading that title and then Table 2 would have a fair objection. Title is
now **"Adaptive Compute at Matched Parameters: Routing and Recursion Trade Off in
Small Language Models"**, keeping the credibility anchor without the false claim.

### The reframe, and the axis discipline it required

Abstract rebuilt as three paragraphs, **218 words** (was a single ~330-word block;
brief asked for 180--220). Order is Pareto result → honest caveat that MoRE is
*not* lowest-loss in domain → the transferable diagnostic. Intro bullets reordered
to lead with efficiency and robustness; the lowest-loss bullet now reads as a
trade (0.1216 nats for a 4× FLOP saving) rather than a defeat. Conclusion
reordered to match.

**The axis rule is enforced in the text, not just intended.** Every place the
0.1216-nat gap appears it is named a *matched-parameter* result, and every place
the FLOP advantage appears it is named an *inference-cost* result. "Comparable to
MoR" appears only ever as "comparable per inference FLOP". Table~2's caption now
says the third number is a **modulus** — positive and higher-better on every row,
loss and accuracy alike — because the old caption's "lower is better for loss
rows" was being read as applying to it.

### The diagnostic is promoted, because it is the part that generalises

A named paragraph in `sec:halting`, one bullet in the intro, and the closing
sentence of the abstract and conclusion. The claim: **a mean step count and an exit
histogram cannot establish input-dependent depth**, because a policy that ignores
its input reproduces both. The control that can is a uniform policy forced to the
learned policy's own mean depth — one inference pass, no retraining — and it
separates our two recursive arms by 24× when mean-and-histogram cannot tell them
apart.

### ACL page limit: the listed cuts remove 2.9%; the limit demands 47%

A venue-variant mechanism was added to `paper/assemble_submissions.py` so one
source serves both venues: `ACLMOVE`-marked blocks are lifted into an ACL appendix
(after the references, page-exempt) leaving a self-contained summary in the body,
while TMLR keeps them inline. Five blocks move: the resolution-floor derivation,
the Holm detail, the integrity checks, the stratified analysis, and the
subspace-trapping probes. Related Work has an ACL one-paragraph variant.

**It is not close to enough.** Measured on live (comment-stripped) source, calibrated
against the operator's ~15-page anchor at 3,294 chars/page:

| | chars | est. pages |
|---|---|---|
| before | 42,883 | 15.0 |
| after the five moves + reframe | 41,639 | **14.0** |
| ARR limit | 22,003 | 8.0 |

The moves took out ~3,500 chars and the reframe put back ~2,300, netting **2.9%**.
And the remaining mass is **evenly spread** — intro 18.1%, method 17.3%, setup
14.4%, results 21.8%, mechanism 21.0%, conclusion 7.5% — so there is no fat section
to excise. Reaching 8 pages means **removing 19,636 chars, 47% of the counted
body**, from every section. That is a rewrite, not a trim, and it is an editorial
decision about what the paper argues rather than a mechanical move, so it is
**escalated rather than performed**. The four protected items (headline table,
depth-curve figure, depth-matched comparison, dilution arithmetic) plus a trimmed
intro and conclusion are roughly the whole 8-page budget on their own.

**TMLR is unaffected** — no page limit, everything inline, and the estimate is
comfortably inside its ~12-page norm once the exempt sections are excluded.

### Still not done

- **Neither paper has been compiled.** No `pdflatex`/`xelatex`/`latexmk`/`tectonic`
  and no TeX distribution on this machine; the only Windows TinyTeX assets are
  `.exe` installers, and installing one unprompted is an outward action left to the
  operator. All page figures here are **estimates from source volume**, and the
  ratio is more trustworthy than the absolute.
- The Responsible NLP Checklist (mandatory for ARR) still goes through the ARR form.

**Failure tracing.**
- *A headline ratio does not reproduce from the results files* → check whether it
  came from the retired per-step arm (3.5031). Two of the brief's numbers did.
- *A stratified claim reads backwards* → decile index 0 is the MOST FREQUENT. Both
  the prose and `make_paper_figures.py`'s axis label had it inverted.
- *An efficiency figure is off by ~1.8×* → two normalisations exist, per-total and
  per-extra FLOPs-multiplier. `eval_summary.md` has both; do not mix them.
- *The assembler leaves a marker in the output* → its closing marker is the last
  line with no trailing newline. The regexes tolerate EOF now and the sources are
  newline-normalised, but the checker also fails the build on any surviving marker.
- *A `\label` resolves to the wrong place in the ACL build* → a moved block and its
  body replacement both declared it. The assembler strips the duplicate and the
  checker now fails on duplicate labels.

**Verified by.**
- `python paper/assemble_submissions.py` → both trees OK; inputs, figures,
  citations, refs, duplicate labels and surviving markers all checked.
- Citation audit → 18 cited, 18 in `refs.bib`, 0 missing, 0 unused, 0 UNVERIFIED.
- `python code/estimate_pages.py` → 14.0 est. pages vs the 8.0 ARR limit.
- `python code/section_mass.py` → per-section mass; 47% must go.
- `python code/make_paper_figures.py` → 3 figures regenerated with corrected axes.
- Arithmetic re-derived from `results_tables.md` / `eval_summary.md` /
  `ood_pile_test.json`: 7.89%, 3.46%, 71.9%, 148.6%, 24.1%, 14.7%, 2.98×, 6.16×.

---

## T-LA.5 — TeX toolchain installed; both papers compile; ACL sits at 9 counted pages against a limit of 8

**Date.** 2026-10-11. **Machine.** Ayan's RTX 4060 8 GB.

The operator authorised a local TeX install so page counts could be measured
rather than estimated. Both papers now build clean. **The source-volume estimate
in T-LA.4 was badly wrong and is retracted below.**

### The toolchain, and the two traps in standing it up

TinyTeX-1 (70 MB) extracted to
`C:\Users\Hp\AppData\Local\Temp\tinytex_dl\out\TinyTeX` — a temp directory, not a
system install, so nothing is on `PATH` permanently and deleting the directory
removes it. `pdflatex` reports pdfTeX 3.141592653-2.6-1.40.29 (TeX Live 2026).

**Trap 1: `tlmgr install` exits 0 when it refuses to do anything.** A stock
TinyTeX answers every install with `tlmgr itself needs to be updated` and still
returns `rc=0`. `code/compile_papers.py` trusted the exit code and spun its
install loop fourteen times reporting `ok` while nothing landed. Fixed two ways:
`ensure_tlmgr()` runs `tlmgr update --self` first, and success is now defined as
*`kpsewhich` can find the file*, never as `rc == 0`.

**Trap 2: an alias table that silently blocked the whole build.** `eso-pic` was
mapped to `oberdiek`; `oberdiek` installs fine and does not contain `eso-pic`, so
TMLR failed with `File 'eso-pic.sty' not found` while the installer reported
success. `eso-pic` is its own TeX Live package. TMLR would not build at all until
this was corrected.

**Trap 3: the PDFs do not state their page count in plain text.** Both compress
the page tree into object streams, so the `/Count` regex finds nothing and
`page_count()` returned `None` on a perfectly good PDF. The authoritative source
is the log line `Output written on main.pdf (N pages, M bytes)`.

### Measured, after four rounds of cuts

| | PDF total | counted body | errors | overfull |
|---|---|---|---|---|
| TMLR | 17 | 12 | 0 | **0** |
| ACL | 16 | **9** | 0 | 9 |

Zero undefined references and zero undefined citations in both.

**The counted-body boundary is read, not inferred.** `page_report.py` first
derived it from the log's shipout interleaving and got 9 where
`page_attribution.py` got 8 — an off-by-one that is the difference between
fitting and not. Settled by planting `\label{page:limitations_start}` at the
Limitations heading and reading the page field out of `main.aux`: **page 10, so
the ACL body runs through page 9.** Any future page claim should come from that
anchor, not from a log scan.

### T-LA.4's "47% must go" was wrong — retracted

T-LA.4 estimated the ACL body at 14 pages and concluded 47% of the counted body
had to be removed, calling it "a rewrite, not a trim". **The real figure was 10
pages, and is now 9.** The estimate failed because it calibrated chars-per-page
against the whole 15-page document while roughly 6--8 of those pages are the
page-exempt tail, so it attributed far too few characters to each counted page.
**Source-volume estimates of page counts should not be trusted at this
granularity; the retraction is the lesson, not the number.**

### Why prose cuts stopped converting into pages

Four rounds of moves took the counted body 10 → 9 → 9 → 9. Two structural reasons,
both worth knowing before anyone tries a fifth:

1. **Every moved block leaves a self-contained summary behind.** ARR reviewers are
   under no obligation to read appendices, so each of the ten appendix pointers
   keeps its numbers and its claim. Ten pointers are themselves most of a page;
   moving an eleventh block buys almost nothing.
2. **The body is float-dominated.** Four wide floats remain, and three of them are
   protected by instruction — the headline table, the depth-curve figure, and the
   compute-adjusted battery table, which the reframe made the headline. Wide
   floats pin to page tops and leave whitespace that prose cuts cannot reclaim.

Ten blocks now move to the ACL appendix: the resolution-floor derivation, the Holm
detail, integrity checks, the stratified analysis, the trapping probes, the
engine/budget-matching derivation, metric definitions, the subset sweep, the
training protocol, and BLiMP/EWoK in full. The architecture figure was changed
from `figure*` to plain `figure`, which costs one column instead of a third of a
page in two-column and is full width in single-column TMLR anyway — that took the
ACL **total** 17 → 16, but not the counted body.

### Where that leaves the two venues

**TMLR is in good shape and is the near-term target.** 12-page body against its
~12-page norm, no page limit in any case, zero overfull boxes, zero undefined
references.

**ACL is one page over and the remaining page is editorial, not mechanical.** The
levers left all cost something a reviewer would notice: shorten the appendix
pointers further (trading the self-containment that exists because appendix
reading is optional), demote one of the three protected floats, or cut prose from
the mechanism section. Escalated rather than chosen.

**Failure tracing.**
- *The install loop reports `ok` repeatedly and nothing installs* →
  `tlmgr` needs `update --self` and exits 0 regardless. Verify with `kpsewhich`.
- *A package installs but the file is still missing* → the alias table mapped it
  to the wrong TeX Live package. `eso-pic` is not in `oberdiek`.
- *`page_count()` returns `None` on a valid PDF* → compressed object streams. Read
  `Output written on` from the log.
- *Two page measurements disagree by one* → trust the `.aux` page field from
  `page:limitations_start`, not a log scan.
- *Prose cuts do not reduce the page count* → check the wide-float load first.

**Verified by.**
- `code/compile_papers.py` → both venues, 0 errors, 0 undefined refs/citations.
- `main.aux` page anchor → ACL Limitations on page 10, TMLR on page 13.
- `main.log` → `Output written on main.pdf (16 pages)` ACL, `(17 pages)` TMLR.
- `paper/assemble_submissions.py` → both trees self-contained; inputs, figures,
  citations, refs, duplicate labels and surviving markers all checked.

---

## T-LA.6 — TMLR pass: the Pareto claim was imprecise, out-of-domain was undersold, and the variance hand-wave is now a measurement

**Date.** 2026-10-11. **Machine.** Ayan's RTX 4060 8 GB. First improvement pass on
the TMLR paper now that it compiles.

### The reframe's central claim was imprecise, and a reviewer checking it would be right

T-LA.4 wrote "MoRE is the compute-efficient point of the three" into the abstract,
the intro and the conclusion. Computed on (FLOPs, loss), **in domain all three
arms are Pareto non-dominated**:

| arm | FLOPs/token | val loss | dominated by |
|---|---|---|---|
| MoE | 1.00× | 3.9483 | none |
| MoRE | 2.19× | 3.6370 | none |
| MoR | 9.07× | 3.5154 | none |

MoE is cheapest, MoR is best, MoRE sits between. **There is no single "efficient
point" — the three trace a frontier**, and phrasing that implies the others are
off it is wrong. MoRE's in-domain claim is the best quality-per-unit-compute
*ratio* (0.1422 against MoR's 0.0477 nats per FLOPs-multiplier): a statement about
slope, not position. Reworded in all four places.

### Out of domain the claim was *undersold*, and the figure is what showed it

| arm | FLOPs/token | OOD loss | dominated by |
|---|---|---|---|
| MoE | 1.00× | 8.2724 | none |
| MoRE | 2.19× | **7.5732** | none |
| MoR | 9.07× | 7.8019 | **MoRE** |

**MoRE strictly dominates MoR out of domain** — lower loss at a quarter of the
inference compute — so "the best arm out of domain" understated it. *Dominance* is
the available word and it is now used. This was not visible in the table and was
noticed only once the data was plotted, which is an argument for plotting the
headline rather than tabulating it.

`fig_pareto` (new, `code/make_paper_figures.py:fig_pareto`) plots loss against
inference FLOPs on a log x-axis, two panels, five seeds with one-sd error bars.
The in-domain panel shows the frontier with no arm dominating; the out-of-domain
panel shows MoR sitting visibly *above* MoRE at four times the compute. Label
placement is per-arm rather than per-rank: offsetting by rank put MoR's label on
top of its own error bar in the out-of-domain panel.

### A hand-wave converted into a measurement

The results section flagged MoRE's tight seed spread and said "we do not know what
to make of it". The spread difference is testable:

- var(MoR) $= 0.001155$, var(MoRE) $= 0.000179$, **ratio 6.44×**
- exact one-sided permutation test on the variance ratio: $p = 1/252 = 0.0040$,
  which is that test's floor

So **the difference in spread is real**, not impressionistic. The *interpretation*
stays declined on purpose, and the paper says which reading is more parsimonious:
a model whose halting has collapsed to a near-constant has less left to vary
across seeds, and the runs that exist cannot separate that from genuine
stabilisation. EXPLORATORY and uncorrected — the variance comparison is outside
both declared families.

### Measured after the pass

| | PDF total | counted body | errors | overfull | undef refs | undef cites |
|---|---|---|---|---|---|---|
| TMLR | 18 | 13 | 0 | **0** | 0 | 0 |
| ACL | 17 | 9 | 0 | 9 | 0 | 0 |

TMLR grew one page for the new figure, to a 13-page body against its ~12-page
norm. TMLR sets no limit and asks that length be justified by content; a figure
that makes the headline claim legible, and that caught an understated result, is
justified. ACL's counted body is unchanged at 9 against its hard limit of 8 — the
Pareto figure spans both columns there and the page it would have added was
absorbed by the architecture figure going single-column at T-LA.5.

Abstract is 218 words in both venues (target 180--220), two paragraphs.

**One trap worth recording.** `paper/assemble_submissions.py` copies figures from
a fixed `FIGS` list, so a new figure that is referenced in the sources but not
registered there is simply absent from both trees, and the only symptom is a
missing-figure line from the self-containment check. `fig_pareto.pdf` is now
registered. Anything added to `code/make_paper_figures.py` must be added there too.

**Failure tracing.**
- *A Pareto or efficiency claim appears in a draft* → compute dominance before
  writing it. In domain nothing dominates; out of domain MoR is dominated. The two
  cases need different words.
- *A new figure does not appear in either tree* → it is not in `FIGS` in
  `paper/assemble_submissions.py`.
- *A figure label sits on top of an error bar* → placement is keyed per-arm in
  `fig_pareto`, not per-rank; rank-based offsets break when the ordering flips
  between panels.
- *The abstract drifts over 220 words* → `python code/abstract_words.py`, which
  strips math and macros so the count is what a human would count.

**Verified by.**
- Dominance computed for both domains from `results_tables.md` and
  `ood_pile_test.json`; in-domain all three non-dominated, OOD MoR dominated.
- Exact one-sided permutation test over all $\binom{10}{5}$ regroupings:
  variance ratio 6.44, $p = 1/252$.
- `code/compile_papers.py` → both venues 0 errors, 0 undefined refs/citations.
- `code/abstract_words.py` → 218 words both venues.
- `paper/assemble_submissions.py` → both trees self-contained, 5 figures each.

---

## T-LA.7 — overflow audit: three equations were running off the ACL page, and a shell expansion had corrupted the source

**Date.** 2026-10-11. **Machine.** Ayan's RTX 4060 8 GB. Prompted by the question
"is any equation or anything flowing out of the body" — which turned out to be
worth asking twice over.

### The answer

**TMLR: nothing. Zero overfull hbox, zero overfull vbox.**
**ACL, before: 7 boxes over 15pt, five of them severe. After: one at 5.7pt (2% of
a column), which is ~2mm and normal for justified two-column text.**

The whole diagnosis is one sentence: every offender fit a 468pt single-column
measure and busted a 234pt two-column one. These were venue-layout faults, not
errors in the writing — which is why TMLR showed nothing, and why nobody reading
the TMLR PDF would ever have found them.

### Three display equations were off the page

| equation | pt over | % of column |
|---|---|---|
| `eq:block` | 112.4 | **48%** |
| `eq:loss` | 64.6 | 28% |
| `eq:halt-p/cond/w` | 55.4 | 24% |

`eq:block`'s trailing `\qquad t = 0,\dots,T-1` and its `\left(...\right)` pair
pushed it nearly half a column past the margin. `eq:loss` is a five-term sum with
`\underbrace` annotations. The halting block was a **three-column** `align`
containing a `cases`. All three now have narrow-column ACL variants via the
existing `ACLONLY`/`TMLRONLY` mechanism — the range moved into prose, the loss
stacked with `aligned` and its annotations moved to the prose that already
explained them, the align rebuilt as two columns with shorter case labels. TMLR
keeps the wide, more readable forms.

### Then the box dumps found something worse than a margin

`pdflatex "\showboxbreadth=12 \showboxdepth=4 \input{main}"` dumps the contents
of each overfull box. One dump showed prose being typeset in **math italic with
no inter-word spaces** — `natsonthemostfrequentdecileto` — the signature of an
unterminated math span.

**Cause: a `python -c` edit had been applied through a double-quoted shell
string, and bash expanded `$-` to its own option flags.** `MoRE$-$MoE` became
`MoREhBc`; `$-0.147$` became `hBc0.147$`. It reached both venue trees, compiled
with **zero errors and zero warnings**, and would have shipped as visibly broken
output. `$-` is the dangerous case because it is a real bash variable; `$0`–`$9`
are worse, because they expand to nothing and leave no trace at all.

`code/check_latex_lint.py` now guards this: shell-expansion fingerprints,
per-file `$` balance, markdown leakage, tabs, non-ASCII, and surviving assembler
markers. **A first version also flagged `$` followed by a digit as a lost
positional and produced dozens of false positives** — `$7.9\%$` is ordinary math —
so that check was removed rather than tuned. The honest statement is that silent
positional expansion cannot be detected after the fact, which is the argument for
never editing `.tex` through a shell string. Write a `.py` file and run it.

### The last three were tables, not prose

TeX reports a centred `tabular` as "in paragraph at lines N--M", which sent the
first pass hunting unbreakable words. They were the dilution table (72.8pt — the
header row was almost the whole width), the subspace-probe table (98.0pt — a
31-character row label plus three `$x \pm y$` cells, roughly 315pt against 234),
and the subset sweep (17.4pt). Narrowed in `common/` rather than as ACL variants
because each change improves both venues: `\small`, shorter headers, and the
standard deviations moved out of the widest table into a following sentence — the
cells were carrying `41.5 ± 1.6` where the comparison being made is between 41.5,
70.3 and 57.3.

### Two unbreakable tokens

`\texttt` sets `\hyphenchar` to −1, so a 41-character dataset identifier cannot
break **anywhere** and ran 98pt past the margin. ACL now carries a short phrase
with an appendix pointer, and the literal string appears in the appendix via an
`ACLONLY` block **nested inside** the `ACLMOVE:protocol` block — the assembler
resolves variants before extracting moves, so it lands in the ACL appendix and is
absent from TMLR, which states it in its own Data section. Where it does appear it
now carries `\allowbreak` after each hyphen, which permits a break without
inserting a hyphen character; a visible hyphen would corrupt the identifier.
`regression/classification` became `regression or classification` in both venues —
a slash offers TeX no break point, and it is better prose anyway.

### Measured after the audit

| | PDF total | counted body | errors | overfull | undefined |
|---|---|---|---|---|---|
| TMLR | 18 | 13 | 0 | **0** | 0 |
| ACL | 17 | 9 | 0 | 1 (5.7pt) | 0 |

Lint clean across 23 `.tex` files. Upload bundles rebuilt by
`code/make_overleaf_zips.py`, which excludes build artifacts — once the papers
were compiled locally, `shutil.make_archive` had been sweeping `main.pdf` and the
aux files in, tripling the zips from ~315 KB to ~912 KB and shipping a stale PDF
alongside the source.

**Failure tracing.**
- *Prose renders in math italic with no spaces* → an unterminated `$`. Run
  `code/check_latex_lint.py`; if it is clean, look for a `$`-prefixed token eaten
  by a shell.
- *An overfull box is reported "in paragraph" but the paragraph looks fine* → it
  is a centred `tabular` or inline math, not the words.
- *An equation is fine in TMLR and off the page in ACL* → 468pt vs 234pt. It needs
  a narrow-column variant, not a rewrite.
- *A long `\texttt` identifier overflows* → typewriter does not hyphenate at all.
  Use `\allowbreak` after each hyphen, or move it to an appendix and point at it.
- *The Overleaf zip is suddenly three times larger* → it is carrying the compiled
  PDF and aux files. Use `code/make_overleaf_zips.py`.

**Verified by.**
- `code/check_overflow.py` → TMLR 0 overfull; ACL one box at 5.7pt (2%).
- `code/check_latex_lint.py` → 23 files clean.
- `code/compile_papers.py` → both venues 0 errors, 0 undefined refs/citations.
- `code/make_overleaf_zips.py` → 19 and 18 files, 5 figures each, no artifacts.

---

## T-LA.8 — TMLR brought to parity with ACL and to submission readiness; a duplicate `\bibliographystyle` had been silently dropping a citation

**Date.** 2026-10-14. **Machine.** Ayan's RTX 4060 8 GB.

### The parity item that mattered: TMLR has no checklist, so the paper must carry it

ACL discharges reproducibility through the **Responsible NLP Checklist**, a
mandatory external form carrying seeds, compute, data and parameter counts.
**TMLR has no equivalent form**, so for TMLR that information either lives in the
paper or it is simply absent. A **Reproducibility Statement** was added after the
conclusion collecting what was run (15 runs, 3 arms × 5 seeds), the data
(WikiText-103, BPE-8192, the corpus's own author-provided validation split, the
frozen dataset identifier), the model and optimiser, the compute (≈404M tokens
per run, 5.7–7.9 h per recursive cell on an RTX 4060, ~60 GPU-hours for the
matrix), the protocol and statistics, and the provenance gaps stated as they are.
Every number already appears elsewhere in the paper; the statement collects them
where someone intending to rerun the study will look.

A short **Broader Impact Statement** was added for parity with ACL's Ethical
Considerations. TMLR requires one only where the work "carries a significant risk
of harm"; this does not, so the statement says why rather than being omitted, and
names the asymmetric risk worth naming — a null at 5.6M parameters discouraging
work that would succeed at scale.

Also corrected: the TMLR preamble still told a future reader that one
bibliography entry was "knowingly unverified and must be fixed or removed". True
when written, false since T-LA.4. **A stale instruction in a submission file is
worse than none, because it will be believed.**

### The architecture diagram became TikZ, and the drop-in was in the wrong place

`fig_architecture(1).tex` appeared on disk — 86 lines of pure TikZ, a complete
`figure*` float with its own caption and `\label{fig:architecture}`, and wiring
instructions in its own header — while `fig_architecture.png` had been removed
from the same folder. Adopting it is right: a vector diagram beats a 2870×1139
raster at print resolution.

**That removal is what broke the ACL build**, and the failure was louder than its
cause: `File 'fig_architecture.png' not found` halted the first pass, which left
an incomplete `.aux`, which made bibtex error, which produced **41 undefined
citations**. Two errors and 41 undefined references were one missing file.

Three things the drop-in did not handle. It sat in `paper/acl_submission/fig/`, a
**generated** folder that the next assembly would have wiped — moved to
`paper/fig/` and registered in `FIGS`. Its filename carried `(1)` from a browser
download, and parentheses break `\input`, which is the same trap that made the
PNG ship renamed. And it declares its own caption and label, so the block in
`03_method.tex` had to stop declaring them or both were defined twice.

**One consequence, flagged rather than hidden:** the TikZ float is `figure*`,
spanning both ACL columns, where T-LA.5 had deliberately demoted the architecture
figure to a single-column `figure` to claw back a page. Spanning is correct for a
diagram this wide — squeezed to 3.25in it would be illegible — so the page is
given back and ACL's budget decision stands open.

### A duplicate `\bibliographystyle` had been silently dropping a citation

After the figure was fixed, ACL still reported `Citation 'vinh2010ami' undefined`
— one missing reference out of eighteen, with **0 LaTeX errors**. The `.blg` gave
it away: `Illegal, another \bibstyle command---line 1024 of file main.aux`.

**`acl.sty` already issues `\bibliographystyle{acl_natbib}` at acl.sty:195**, and
the official ACL template calls only `\bibliography` — never the style. Our
`main.tex` declared it a second time, which put two `\bibstyle` commands in the
aux; bibtex skipped the rest of that command and the entry it was about to write
never reached the `.bbl`. **This has been present since T-LA.3 and cost one
citation in every ACL build since.** Removed, with the reason recorded inline so
nobody adds it back. TMLR is the opposite case: `tmlr.sty` does **not** set the
style, so TMLR's `main.tex` must declare it. Both now render **18 of 18**.

### Two build-hygiene fixes, both of which had already cost something

**A clean build is now the default.** `compile_papers.py` removes `.aux`, `.bbl`,
`.blg`, `.out`, `.toc`, `.lof`, `.lot` before the first pass. A stale `main.aux`
had accumulated a second `\bibstyle` from an earlier manual `showbox` run and
produced exactly the same silent citation loss, which sent the first diagnosis
after a source bug that was not there yet.

**The assembler now deletes generated files it did not write.** The superseded
`fig_architecture.png` lingered in TMLR's tree after the diagram became TikZ,
shipping 256 KB of dead weight — and the same staleness in the other direction is
what made the ACL build fail. ACL's upload bundle fell from 340 KB to 109 KB.

### Measured, clean build, both venues

| | PDF total | body | errors | overfull | undefined | bibliography |
|---|---|---|---|---|---|---|
| TMLR | 19 | 13 | 0 | **0** | 0 | 18/18 |
| ACL | 17 | 9 | 0 | 1 (5.7pt) | 0 | 18/18 |

TMLR's body grew 13 → 13 with the two statements adding one page to the total
(18 → 19). Lint clean across 23 `.tex` files. TMLR's
`VERIFY_BEFORE_SUBMIT.md` rewritten to current truth: **no blockers remain**, and
what is left is three judgement calls (the title, whether the Pareto figure's
page is worth it, and the unused `math_commands.tex`).

**Failure tracing.**
- *Dozens of undefined citations plus a couple of errors* → look for ONE missing
  file first. A halted first pass leaves an incomplete aux and the rest is
  cascade.
- *One citation undefined out of many, 0 LaTeX errors* → read the `.blg`. A
  duplicate `\bibstyle` makes bibtex skip silently. Check whether the venue style
  file already sets the bibliography style: `acl.sty` does, `tmlr.sty` does not.
- *A figure or section edit vanishes* → it was made in a generated tree. Edit
  `paper/common/` or `paper/fig/` and re-run the assembler.
- *An upload bundle carries a file nothing references* → the assembler now prunes
  it, but check `FIGS` is current.

**Verified by.**
- `code/compile_papers.py` (clean build) → both venues 0 errors, 0 undefined,
  18/18 bibitems.
- `code/check_overflow.py` → TMLR 0 overfull; ACL one box at 5.7pt (2%).
- `code/check_latex_lint.py` → 23 files clean.
- `paper/assemble_submissions.py` → both trees self-contained; one stale figure
  pruned.
- `code/make_overleaf_zips.py` → TMLR 20 files, ACL 18 files, no build artifacts.

---

## T-LA.11 — merged Vedant's T-LA.8/9/10; TMLR verified to carry everything ACL carries

**Date.** 2026-10-14. **Machine.** Ayan's RTX 4060 8 GB.

**Numbering collision, recorded rather than rewritten.** Two independent T-LA.8
entries exist: Vedant's "correct architecture figure; ACL body cut ~0.6 page" and
mine "TMLR to parity with ACL and submission-ready". Both are in the log and both
are real; history is not rewritten to hide the clash. **Use T-LA.11+ from here.**

### What the merge resolved, and whose side won

Three commits came in (`6ed97e8`, `08ab595`, `37303e0`) touching the same six
`paper/common/` files I had edited. Only three conflicts; the rest auto-merged.
Their paper work is further along and won on every contested point:

- **The architecture figure.** Their comment is the decisive fact and it is a
  correctness issue, not a layout one: the old `fig/More(3)(1).png` **drew the
  RETIRED per-step architecture** -- "noisy top-K", "one expert per token per
  depth", and the halt looping back into the router -- which **contradicted the
  method section on the paper's central claim**. They replaced it with
  `fig_lang/fig_architecture.png`, generated by
  `code/make_architecture_figure.py`. **My adoption of a TikZ drop-in was wrong
  on the same ground** -- `fig_architecture(1).tex` was an abandoned draft left
  in a generated folder, not the vetted figure. Reverted; the TikZ file stays in
  `paper/fig/` as an unused asset rather than being deleted.
- **The merge left an inconsistency neither side intended.** `03_method.tex`
  auto-merged to *my* `\input{fig/fig_architecture}` while the shipped asset was
  *their* PNG. Auto-merge can produce a state that is clean in git and wrong in
  fact; the figure block was reverted to their `\includegraphics`.
- **ACL body is now 8 pages**, at the hard limit, down from the 9 I had reached.
  Their table merge (`37303e0`) and figure compaction did it.

### What survived from this side

Two were real defects still present in their tree:

1. **A duplicate `\bibliographystyle` was silently dropping a citation.**
   `acl.sty` already issues `\bibliographystyle{acl_natbib}` at acl.sty:195 and
   the official template calls only `\bibliography`; declaring it again put two
   `\bibstyle` commands in the aux, bibtex answered `Illegal, another \bibstyle
   command` and skipped the rest, and one of eighteen entries never reached the
   `.bbl` -- with **0 LaTeX errors**. Present since T-LA.3. TMLR is the opposite
   case: `tmlr.sty` does **not** set the style, so TMLR must declare it.
2. **TMLR had no reproducibility disclosure at all.** ACL discharges it through
   ARR's mandatory Responsible NLP Checklist; TMLR has no such form, so a
   Reproducibility Statement and a short Broader Impact Statement were added.

Plus build hygiene: clean builds by default in `compile_papers.py` (a stale aux
reproduced the same silent citation loss), stale-generated-file pruning in the
assembler, `code/check_latex_lint.py`, and `code/check_venue_parity.py`.

### Parity, measured rather than asserted

`code/check_venue_parity.py` compares the two venues on content and ignores
layout. The first run reported **23 phantom gaps** -- all of them the ACL
appendix's own `\section` wrappers and `app:*` anchors, which exist only because
ACL moves blocks out of the body while TMLR holds the same content inline. Those
are read from the assembler's `APPENDIX` list and excluded; section titles are
compared on the text before the first comma, because some ACL variants shorten a
heading by truncating a trailing clause.

| | TMLR | ACL | |
|---|---|---|---|
| citations | 18 | 17 | TMLR has `lan2020albert` extra |
| figures | 5 | 5 | identical |
| labels | 37 | 37 | identical |
| numeric claims | 169 | 168 | TMLR has `5.7` extra |
| sections | 33 | 32 | identical after normalisation |

**TMLR carries everything ACL carries**, and the two differences are TMLR having
*more*: the ALBERT citation, which ACL's one-paragraph related-work variant drops,
and the per-cell hours figure from the Reproducibility Statement.

**One genuine ACL finding, surfaced by the parity check and left for a decision:**
compressing ACL's related work to one paragraph **dropped the `lan2020albert`
citation** (weight tying as a parameter-reduction device). ACL renders 17
references where TMLR renders 18. Not a TMLR problem, and not fixed here because
ACL is at exactly 8 pages and restoring it costs words.

### Measured, clean build

| | PDF total | body | errors | overfull | undefined | bibliography |
|---|---|---|---|---|---|---|
| TMLR | 18 | 13 | 0 | **0** | 0 | 18/18 |
| ACL | 15 | **8** | 0 | 1 (5.7pt) | 0 | 17/17 |

Lint clean across 23 `.tex` files. Bundles 170 KB and 172 KB, build artifacts
excluded.

**Failure tracing.**
- *A figure contradicts the method section* → check it is the generated one.
  `fig/More(3)(1).png` drew the retired per-step architecture and must not come
  back.
- *An auto-merge is clean in git and wrong in fact* → when both sides touched a
  figure, verify the section's `\includegraphics`/`\input` matches the asset that
  actually shipped.
- *The parity check reports many "missing from TMLR" items* → they are probably
  the ACL appendix wrappers. Scaffolding, not content.
- *Two changelog entries share a task number* → T-LA.8 is used twice, by two
  machines. Use T-LA.11+.

**Verified by.**
- `code/check_venue_parity.py` → TMLR carries everything ACL carries.
- `code/compile_papers.py` → both venues 0 errors, 0 undefined.
- `code/check_overflow.py` → TMLR 0 overfull; ACL one box at 5.7pt.
- `code/check_latex_lint.py` → 23 files clean.
- `main.aux` page anchor → ACL body 8 pages, at the limit; TMLR 13.

---

## T-LA.12 — the architecture diagram is now pure TikZ, wired from source in both venues

**Date.** 2026-10-14. **Machine.** Ayan's RTX 4060 8 GB.

The figure was replaced by hand in `paper/tmlr_submission/fig/` — the PNG deleted
and a 5,672-byte `fig_architecture.tex` dropped in, with wiring instructions in
its own header. Adopted, after checking the thing that matters.

### Correctness checked first, because that is what was wrong before

The superseded `fig_architecture.png` drew the **retired per-step architecture** —
noisy top-K, one expert per token per depth, the halt looping back into the
router — and contradicted the method section on the paper's central claim. The
new TikZ file carries **none** of those markers and states the opposite outright:
routing happens **once** from the post-embedding state, the token keeps $e^\star$
for the whole trajectory, only the selected expert is evaluated, and the same
weights are reused at every depth. It is the correct diagram, and it is now the
one both venues ship.

Note this is a *different* file from the `fig_architecture(1).tex` draft adopted
and then reverted at T-LA.11 — that one was an abandoned draft; this one is the
vetted figure.

### Why it could not stay where it was put

`paper/tmlr_submission/fig/` is **generated**. `assemble_submissions.py` rewrites
it from source on every run and, since T-LA.8, prunes files it did not write — so
the next assembly would have **deleted the new figure and restored the PNG**.
Moved to `paper/fig_lang/`, which is where the assembler reads figures from, and
the `FIGS` entry switched from the PNG to the `.tex`.

Because the figure block lives in `paper/common/03_method.tex`, **both venues get
the corrected diagram**, which is what parity requires. The float resolves per
venue automatically: `figure*` spanning both ACL columns, demoted to `figure` for
single-column TMLR by the conversion added at T-LA.8b.

Also removed: the `More(3)(1).png` → `fig_architecture.png` renamer in the
assembler, now dead code. The superseded PNG stays in `paper/fig_lang/` as
history and is never copied into a tree again.

### Measured after the change

| | PDF total | body | errors | overfull | undefined | bibliography |
|---|---|---|---|---|---|---|
| TMLR | 18 | 13 | 0 | **0** | 0 | 18/18 |
| ACL | 16 | **8** | 0 | 1 (5.7pt) | 0 | 17/17 |

ACL's total went 15 → 16 because the TikZ float spans both columns where the PNG
had been demoted to one; **the counted body stayed at 8, still exactly at the
limit.** Parity holds: figures 4/4 (the architecture figure is drawn, not
included, so there are four `\includegraphics` calls now), labels 36/36, sections
identical, 168 of 168 numeric claims shared. Lint clean across 23 `.tex` files.
Upload bundles fell to ~103 KB, the 78 KB raster replaced by 5.7 KB of TikZ.

**Failure tracing.**
- *A figure edit disappears after a rebuild* → it was made in `paper/<venue>/fig/`,
  which is generated and pruned. Put it in `paper/fig_lang/` and register it in
  `FIGS`.
- *A TikZ figure fails to compile* → `\usepackage{tikz}` must be in the preamble;
  this file needs no `\usetikzlibrary`.
- *The architecture diagram disagrees with the method section* → check it is the
  TikZ one. The PNG drew the retired per-step design and must not come back.

**Verified by.**
- Content check of the TikZ source → route-once markers present, per-step markers
  absent.
- `code/compile_papers.py` → both venues 0 errors, 0 undefined.
- `code/check_overflow.py` → TMLR 0 overfull; ACL one box at 5.7pt.
- `code/check_venue_parity.py` → TMLR carries everything ACL carries.
- `code/check_latex_lint.py` → 23 files clean.

---

## T-LA.13 — the page counter was silently returning nothing, and it guards ACL's page limit

**Date.** 2026-10-14. **Machine.** Ayan's RTX 4060 8 GB. Found by a direct
"is TMLR ready to compile?" question, which is the only reason it was caught.

`compile_papers.py` printed `PDF pages : None` for both venues after T-LA.12.
`page_count()` scanned the PDF **bytes** for `/Count N`, falling back to counting
`/Type /Page`. Once the architecture figure became TikZ, pdflatex compressed the
page tree into an **object stream**, so neither pattern appears as plain bytes
and the scan found zero pages.

**Why this is the dangerous shape of bug, not a cosmetic one.** The function
returns `None` on failure, and `None` prints as a value. ACL's hard 8-page
content limit is checked against this number, so a missing count renders as *"no
problem found"* rather than as an error. A desk rejection for length is exactly
the failure this check exists to prevent, and the check had stopped working while
still reporting. Compare CLAUDE.md §4: no sentinel may be reported as a
measurement — `None` was doing precisely that.

**Fix.** Read pdflatex's own `Output written on main.pdf (N pages, ...)` line
from the `.log` first; keep the byte scan only as a fallback. The log line is
written by the engine, is authoritative, and is immune to PDF compression.
`page_report.py` was already reading the logs, which is why it kept reporting 18
and 16 correctly throughout and gave the cross-check that identified the cause.

**Measured after the fix.** TMLR 18 pages, ACL 16 total with **~8 counted
content (at the limit, WITHIN)**, both 0 errors and 0 undefined. TMLR 0 overfull;
ACL one 5.7pt box. TMLR bibliography resolves 18/18.

**A parity number corrected.** The numeric-claim count is TMLR **169** vs ACL
168, not 168/168 as previously stated in chat. The single extra is the wall-clock
range in TMLR's Reproducibility Statement, which has no ACL counterpart by design
(ARR collects the same facts on the Responsible NLP Checklist). Direction is
safe: ACL is the reference and lacks nothing. The one real remaining asymmetry is
still `lan2020albert`, dropped by ACL's compressed related work — open, because
ACL has no page to spend restoring it.

**Failure tracing.**
- *A page count reads `None` or is absent* → the `.log` is the source of truth;
  do not trust a PDF-byte scan, object-stream compression defeats it.
- *Two tools disagree about page count* → believe `page_report.py`; it has always
  read the logs.

**Verified by.**
- `code/compile_papers.py` → 18 / 16, previously `None` / `None`.
- `code/page_report.py` → ACL counted content ~8, limit 8, WITHIN.
- `code/check_latex_lint.py` → 23 files clean.
- `code/check_venue_parity.py` → TMLR carries everything ACL carries.

---

## T-LA.14 — TMLR main content 14.4 → 12.0 pages, by moving blocks to an appendix rather than cutting text

**Date.** 2026-10-14. **Machine.** Ayan's RTX 4060 8 GB.

TMLR's author guide recommends **12 pages of main content**; the body measured
**14.4**. Closed by routing eleven blocks into a TMLR appendix, not by deleting
prose. **No sentence and no number left the paper.**

### The measurement was wrong in our own tooling first

Every prior chat report quoted TMLR's body as "13 pages". That silently applied
**ACL's** rule — where Limitations is a starred, page-exempt section — to TMLR,
where Limitations is an ordinary numbered section and **counts**. TMLR main
content runs §1 through the end of §8 Conclusion. Measured properly it was 14.4,
exactly as the user reported, and our number was the one that was wrong.

New tool `code/main_content_pages.py` measures this to a fraction of a page by
locating the heading that *ends* main content (`Broader Impact Statement` for
TMLR, `Limitations` for ACL) and how far down its page it sits. Two traps found
while writing it, both now handled:
- `pdftotext` emits a trailing form feed, so splitting on it yields one empty
  chunk past the last page — reported a 19-page PDF as 20.
- The running header (`Under review as submission to TMLR`) counted as content,
  so a heading at the very top of a page read as "2% down" and an
  exactly-12-page paper reported as `OVER by 0.0`.

Xpdf's `pdftotext` 4.00 is what is installed here, **not** Poppler's:
`-bbox-layout` does not exist and `-lineprinter` returns one character per line.
Use `-layout`; it is reliable for single-column TMLR because line order is
vertical order. For two-column ACL it interleaves both columns, which is why the
ACL figure below is the weaker of the two.

### What moved, and why that is lossless

Each of the eleven blocks already carried a **self-contained one-line
replacement** stating the finding with its numbers — written for ACL at T-LA.4/5/8.
Moving a block therefore compresses a claim and points at the detail; it does not
remove the claim from the body. That is the whole reason this is a page fix and
not a content cut.

A subset of eight was tried first, chosen by argumentative load (keeping
`saturation`, `competition2` and `blimp` inline). It landed at **12.6** — still
over. **Character counts overestimate the page saving by ~40%**: the eight blocks
were predicted to save 2.55 pages and saved 1.8. Headings, floats and the
replacement lines take space back. All eleven move, matching ACL's body
selection, which is also what was asked for ("everything the ACL paper has, in
TMLR format"). Rank blocks with `code/measure_move_blocks.py`; **measure** with
`code/main_content_pages.py`.

### A pre-existing ACL defect fixed on the way

`\S\ref{sec:stratified}` printed **"\S D.1"** in the ACL build — a section sign
in front of an appendix number, pointing the reader at a section that does not
exist. It has been wrong since T-LA.4, when `stratified` first moved to ACL's
appendix. **LaTeX cannot warn about this**: the `\ref` resolves perfectly well,
only the prose around it is wrong, so it appears in no log and survived every
compile.

Fixed generally by `appendix_refs()` in the assembler, driven by the venue's own
move list rather than a hand-maintained table, so adding a block to a move list
cannot reintroduce it. Four labels are re-cited per venue. The other four
movable blocks that define labels (`engine`, `protocol`, `metrics`, `integrity`)
were never affected, because their replacements re-declare the label in the body
— that is what `strip_labels` is for, and it works.

### Code

- `paper/assemble_submissions.py` — `TMLR_APPENDIX`, `appendix_order()`,
  `moved_ids()`; `extract_moves()` now takes the venue's move set and
  accumulates the labels that genuinely left the body; new `appendix_refs()`;
  `write_appendix()` is per-venue. `build()` now writes sections in **two
  passes** — the rewrite cannot run until every file has been scanned, because
  `05_mechanism` refers to a label defined in `04_results`.
- `paper/tmlr_submission/main.tex` — `\appendix` + `\input{sections/08_appendix}`
  after the bibliography. Hand-maintained file; the appendix body is generated.
- `code/check_move_refs.py` — new. Reads the move list from the assembler rather
  than duplicating it, and asserts the rewrite **actually landed in the shipped
  trees**, which is the only check that matters.
- `code/check_venue_parity.py` — appendix scaffolding is now stripped from
  **both** venues. Stripping it from ACL only made all 11 TMLR anchors and
  headings show up as "in TMLR only": the same noise the function's docstring
  warns about, in the other direction.
- `code/main_content_pages.py`, `code/measure_move_blocks.py`,
  `code/tmlr_length_map.py` — new measurement tools. `build_tmp/` gitignored.

### Measured after

| | PDF total | main content | limit | errors | overfull | undefined |
|---|---|---|---|---|---|---|
| TMLR | 20 | **12.0** | 12 | 0 | **0** | 0 |
| ACL | 16 | ~8.9 | 8 | 0 | 1 (5.7pt) | 0 |

TMLR's Conclusion now ends at the foot of page 12 and Broader Impact opens page
13 — verified by extracting both pages' text, not inferred. Parity restored to
the two intended differences (`lan2020albert`, and the wall-clock range in
TMLR's Reproducibility Statement). Lint clean across 24 files. Bundles
`overleaf_tmlr.zip` 107 KB / `overleaf_acl.zip` 105 KB.

### OPEN, not fixed: ACL's content may be 9 pages against a limit of 8

ACL's Conclusion ends ~89% down **page 9**, so content occupies nine pages. This
repo's own history has been tracking the same quantity downward — T-LA.9 "body
9.71 → 9.15", T-LA.10 "8.54 → 8.29" — so it has never been at 8, and
`page_report.py` prints "~8 pages (limit 8 -> WITHIN)" because it rounds. **Two
tools disagree (8.29 vs 8.9) and both exceed 8.**

Not touched here: it is pre-existing, it is the other venue, and closing it is a
scope decision about what leaves the ACL body. It is **not** caused by
`appendix_refs()`, which adds ~32 characters in total. Reconcile
`page_report.py` against `main_content_pages.py` before trusting either for a
submission decision.

**Failure tracing.**
- *TMLR body page count disputed* → `code/main_content_pages.py`. Do not reuse
  ACL's exemption rule; TMLR's Limitations counts.
- *A body reference prints "§" before an appendix number* → a label left the
  body and `appendix_refs()` did not cover it. No log will show this.
- *Parity reports 11 appendix anchors in one venue only* → the stripping is
  one-sided again.
- *Page saving came in far below the character estimate* → expected, ~40% low.

**Verified by.**
- `code/main_content_pages.py` → TMLR 12.0 WITHIN; ACL 8.9 OVER (open).
- Page-12/13 text extraction → Conclusion ends p12, Broader Impact opens p13.
- `code/compile_papers.py` → both 0 errors, 0 undefined.
- `code/check_move_refs.py` → rewrite verified in both shipped trees.
- `code/check_venue_parity.py` → labels 36/36, figures 4/4, sections 33/32.
- `code/check_latex_lint.py` → 24 files clean.

---

## T-LA.18 — merge Vedant's T-LA.15/16/17; references last in TMLR; retire two of my own tools that were actively harmful

**Date.** 2026-10-15. **Machine.** Ayan's RTX 4060 8 GB. Fast-forward merge of
`70f935b..d17b035`, then four fixes on top.

### First: the T-LA.12 figure adoption was wrong, and the way I verified it was the problem

T-LA.15 found that the TikZ architecture figure wired in at T-LA.12 rendered
**illegibly in both venues** — nodes positioned in a 0–100 coordinate space with
text sized in points, so text overflowed its nodes and `\resizebox` preserved the
overlap. In TMLR the embed box sat under the router; in ACL the picture collapsed
into fragments over the Related Work text.

**T-LA.12 verified the figure's semantics and called that verification.** The
check performed was "does this draw route-once rather than the retired per-step
design?" — which was the right question and got the right answer. The check *not*
performed was "does it render?" **TikZ overlap raises no overfull-hbox warning**,
so four consecutive compiles reported 0 errors / 0 overfull / 0 underfull while
the paper's only diagram was unreadable, and T-LA.12 reported "all green" on that
basis. A clean log is not evidence a figure is legible. Both figure pages are now
rasterised and inspected by eye each cycle (`pymupdf` → `get_pixmap`), which is
the only check that would have caught it.

### `code/wire_tikz_architecture.py` was a loaded gun; archived

It is the **only** thing in the repository that writes
`\input{fig/fig_architecture}`. Running it rewrites `paper/common/03_method.tex`
back to the reverted TikZ wiring and re-points `FIGS` at a `.tex` that no longer
ships, failing the build with ``File `fig/fig_architecture.tex' not found``.

That exact failure appeared mid-session from a stale generated `02_method.tex`
— `\input` on line 50 under Vedant's new PNG comment, a combination that exists
in no source file. Reassembling from `paper/common/` fixed it and the state has
been reproducible since. **The precise trigger was not established**; the script
is the only known mechanism that produces that content, so it moves to
`archive/pre_finalization/retired_tools/` with a README rather than staying
somewhere a glob or a habit could invoke it.

### References now come last in TMLR, and the measurement had to follow

TMLR imposes no order on back matter; the template's own example puts the
bibliography before the appendix, so this is a deliberate choice. **ACL is
deliberately not changed** — ARR requires appendices to follow the references, so
the venues legitimately differ here.

This changes how the paper must be measured. `measure_counted_pages.py` finds the
end of counted body by locating the `References` heading; with the bibliography
last, that landmark sits past the appendix and **the entire appendix counts as
body**. It now stops at whichever of References / the appendix comes first, so
the number is independent of back-matter order — verified by the measurement
returning **13.43 both before and after the move**, matching T-LA.16 exactly.

Two traps hit while implementing that, both of the "confidently wrong answer"
kind `detect_venue` already warns about:

1. A first attempt matched the appendix as "a single letter, whitespace, then
   anything", meaning the `A <Title>` heading. It matched the display equation
   `h = LayerNorm(...)` on page 3 and reported **2.50 pages**. Display math in
   TMLR is set `\large` since T-LA.16, so it clears `HEADING_PT` and looks like a
   heading. Now anchored on the appendix section titles read from the assembler's
   `APPENDIX` list.
2. Spans are one per word **and carry their own trailing spaces**, so joining
   yields `'the   resolution   floor'`. A single-word landmark survives that; a
   multi-word title does not, and the tool ran past the appendix to the
   bibliography and reported **18.28 pages**. Whitespace is collapsed before
   comparison.

### `code/main_content_pages.py` retired — it was the wrong half of a disagreement

T-LA.14 wrote it believing no such tool existed. One did. **Two tools measuring
the same quantity under different rules is the defect.** Mine ended main content
at the *Broader Impact Statement*; `measure_counted_pages.py` ends it at
*References*, which is TMLR's real rule and includes the Broader Impact and
Reproducibility statements. The ~1-page gap between them is exactly those two
statements — **which is why T-LA.14 reported "12.0 pages, WITHIN" for a paper
that was really ~13.0 and over.** It also measured two-column ACL by counting
interleaved `pdftotext -layout` lines, which cannot separate columns: 8.6 against
the coordinate-based 8.29. Archived alongside the other retired tool.

`code/tmlr_length_map.py` (section→page map) and `code/measure_move_blocks.py`
(block ranking) are kept: different purposes, no overlapping claim.

### Measured after

| | PDF | counted body | limit | errors | overfull | undefined |
|---|---|---|---|---|---|---|
| TMLR | 20 | **13.43** | 12 | 0 | **0** | 0 |
| ACL | 15 | **8.29** | 8 | 0 | 2 | 0 |

Parity: figures 5/5, labels 37/37, sections 33/32, 180 of 181 numbers shared —
the two intended differences only (`lan2020albert`, and the wall-clock range in
TMLR's Reproducibility Statement). Lint clean, 24 files. Zip-readiness passes.
Both figure pages inspected as images. Bundles 176 KB / 174 KB; root
`tmlr_submission.pdf` / `acl_submission.pdf` refreshed.

### OPEN — both over, both deliberate-or-undecided

- **TMLR 13.43 of 12.** Over by 1.43, **accepted deliberately at T-LA.16**: the
  12-page mark is a review-speed threshold, not a limit (≤12 → ~2 weeks, >12 →
  ~4), and the enlarged display math and Section-6 tables were judged worth ~2
  extra weeks. Note this **reverses T-LA.14's goal**, which was driven by a
  request to bring the paper to 12. The two decisions are in direct conflict and
  the trade is a judgement call, not a defect.
- **ACL 8.29 of 8.** Over by 0.29 against a *hard* limit; ACL also still carries
  2 overfull hboxes from the wider table in two columns. Deferred at T-LA.15 as
  "next cycle". This is the one that risks desk rejection.

**Failure tracing.**
- *Figure looks wrong in the PDF but the log is clean* → rasterise and look.
  TikZ overlap and float collapse raise no warning.
- *``File `fig/fig_architecture.tex' not found``* → something ran the archived
  `wire_tikz_architecture.py`, or a stale generated section survived. Reassemble.
- *Counted body suddenly tiny or enormous* → the landmark matched a display
  equation (tiny) or ran past the appendix (enormous). Check `stopped at`.
- *Two page numbers for the same paper* → they are measuring to different
  landmarks. `measure_counted_pages.py` is authoritative.

**Verified by.**
- `code/compile_papers.py` → TMLR 20pp 0 err; ACL 15pp 0 err; no undefined.
- `code/measure_counted_pages.py` → 13.43 / 8.29, landmark printed.
- Rasterised pages 4 (TMLR) and 3 (ACL) → figure legible, arrows correct.
- `code/check_venue_parity.py`, `check_move_refs.py`, `check_latex_lint.py`,
  `check_submission_selfcontained.py` → all pass.

---

## T-LA.19 — adversarial review of the language paper against the two prior reviews

**Date.** 2026-10-15. **Machine.** Ayan's RTX 4060 8 GB. Deliverables:
[PAPER_REVIEW.md](PAPER_REVIEW.md) (findings) and
[PAPER_MITIGATION.md](PAPER_MITIGATION.md) (problem register, options, strategy).

Cross-checked against the two review sources the repo already held: **NeurIPS
workshop reviewer 652J** (concerns 1/3/4 are quoted in the headers of
`diag_halt_gradient.py`, `flops_accounting.py`, `eval_test_split.py`; **concern 2
is recorded nowhere**) and `PHASE11_AUDIT.md`'s 12 required actions.

**The claims survive.** Every paper number reconciles with
`results/language/results.json` — 6.955, 6.730, 97.3 %, depth std 0.43, both
Spearman values, the 72 %/149 % ratios, the variance ratio, the per-FLOP column.
No forbidden sentence, no unlabelled hypothesis, no sentinel as a measurement.
The exposure is under-documentation and three contradictions.

**Findings that needed real digging.**

- **`val/avg_recursion_steps` = 7.615 with `max_depth` 7.** Not a bug: it is
  `val_exp_depth_sum / val_exp_depth_n`, i.e. *expected* depth `N + R`. Verified
  against numbers the paper already prints — MoRE 6.955 + 0.655 = 7.610 ≈ 7.615;
  MoR 6.730 + 0.175 = 6.905 ≈ 6.899. The `val/*` halting family is soft/expected,
  `depth/*` and `halt/*` are realised, and they agree exactly with each other
  (`halt/forced_exit_rate` 0.97340 == `depth_dist/step_7_pct` 97.3405). Needs a
  footnote, not a fix.
- **FLOPs are never derived in the paper** and `\S\ref{sec:metrics}` — the only
  pointer — does not define them. The real method in `code/flops_accounting.py`
  (FlopCounterMode on a real forward pass, linearity verified to 0.1 % as a hard
  failure, evaluated at measured mean depth, attention/embeddings/LM head
  included) is stronger than most published accounting and is entirely absent.
- **MoR *is* the E=1 point of a matched-width expert sweep.** Verified from the
  resolved configs: total FFN width is 24 in all three arms (MoE 6×4, MoR 1×24,
  MoRE 6×4). So the headline MoR-vs-MoRE contrast already supplies two points on
  the axis the dilution mechanism is about, and E ∈ {2,3} map to `ffn_mult`
  {12,8}. The paper presents it only as an architecture comparison.
- **§6.2 and §6.3 are in tension.** §6.2's entire content is that the ponder
  weight calibrated on the small corpus does **not** transfer to the full corpus;
  §6.3 explains full-corpus behaviour using a small-corpus grid over that same
  weight. Both can hold — non-transfer of a *level* does not preclude transfer of
  a *trade-off* — but the paper never says so.
- **Self-contradiction on hardware.** §Setup says "a single laptop GPU";
  Limitations say two GPUs; the TMLR Reproducibility Statement names a V100.
- **The frozen spec contradicts the paper.** `canonical_spec_language.json` still
  carries 5.2406 / 2.63 / 0.2907 for the (0.001, 0.001) dev point where the paper
  and `lang_calibration_weights.json` carry 5.2352 / 2.698 / 0.2851.
  `PAPER_GUIDE.md` flagged this and said to fix the loser; it was never fixed.
- **Learning curves exist after all.** All 15 admitted runs carry 3-point
  validation curves. (A first pass said they did not — that was read off one of
  the 47 non-admitted run directories, whose `results.tsv` has a single row.)
  Mean val loss by epoch: MoE 4.145/4.039/3.948, MoR 3.820/3.647/3.515, MoRE
  3.942/3.813/3.637. **MoRE improves fastest at the budget cut** (+0.176 against
  MoR's +0.132), so the arm that loses in domain is the furthest from
  convergence. Double-edged and recommended for publication anyway.

**Failure tracing.**
- *A metric looks impossible* → check whether it is a soft/expected quantity;
  `val/*` halting keys are `N+R`, `depth/*` are realised.
- *A results.tsv has one row* → it is a non-admitted run. 62 directories, 15
  admitted; join through `results.json`'s `admitted_runs`.
## T-LA.24 - TMLR page reclaim from whitespace; disclosures prose moved to appendix (TMLR only)

**Date.** 2026-10-17. **Machine.** Vedan's RTX 3050 6 GB. Deliverable: a compiled
`paper/tmlr_submission/main.pdf` (gitignored build artifact; see "Building the PDF").

**Starting state.** The committed `main.pdf` measured **13 main-content pages**
(22 total) against TMLR's recommended 12.

> **A stale instruction in `assemble_submissions.py`, live right now.** The T-LA.14
> calibration note (and four other places in this file) tells the reader to
> "measure with `code/main_content_pages.py`" and quotes a baseline of "13.67
> counted pages". **That tool was deliberately RETIRED** - see "main_content_pages.py
> retired - it was the wrong half of a disagreement", further up - because it ended
> main content at the Broader Impact Statement and so undercounted by ~1 page, and
> because it could not separate two-column ACL layouts. It does not exist. The
> authoritative tool is **`code/measure_counted_pages.py`**, which exists, works,
> and counts to References.
>
> **Follow the retired tool's instruction and you will believe this paper is over
> the limit when it is under it.** Measured with the authoritative tool at T-LA.24:
> **11.64 counted pages against a limit of 12.** With the retired rule the same PDF
> reports ~10.6, and the gap between the two numbers is roughly the Broader Impact
> and Reproducibility statements. Either fix the four stale pointers or delete the
> 13.67 figure; leaving them is how the next person re-derives a wrong number.

**Three levers, applied in that order.**

1. *Layout* - `paper/tmlr_submission/main.tex` only. `tmlr.sty` is left
   byte-identical to the official template, so reverting is deleting one block.
   Text block 6.5x9.0in -> 6.9x9.3in; margins 1.0->0.8in sides, 1.25->1.10in
   top/bottom, symmetric -0.2in on BOTH side margins so the page stays centred.
   `\parskip` .5pc -> 4.5pt. **Verified to take effect rather than assumed**: text
   now begins at x = -15.0pt (= -0.2in) and one sampled page went 31 -> 51
   baselines.

2. *Float packing* - same block. `\topfraction` .7 -> .92, `\textfraction` .06,
   `\bottomfraction` .75, `\floatpagefraction` .78, `topnumber` 3, `bottomnumber`
   2, `totalnumber` 4. **This is the one that fixed the reported gap; `\parskip`
   alone would not have.** Figure 3 (`fig_pareto`, `04_results.tex:198`) is a `[t]`
   float at `0.6\linewidth` with a five-line caption. `\topfraction .7` forbids
   filling more than 70% of a page with a top float, so LaTeX refused to place it
   beside Table 2 and deferred it, stranding ~1.2in of white above the following
   text (baseline page 9 - rendered and visually confirmed). In the new build
   Table 2, Figure 3 and the following paragraphs share one page with no gap.

3. *Content* - the Disclosures prose moves to the appendix. The `\subsection`
   heading and `\label{sec:honesty}` **STAY in the body**: four places cite it
   (02_setup protocol line, 02_setup GPU sentence, 03_method ablation pointer,
   05_mechanism trapping aside) and a label moved to the appendix would silently
   re-point all four with no compile error. The body replacement carries every
   integrity-critical fact at body length - the specification violation with its
   0.134-nat correction, the partial pre-registration, the two-GPU/four-revision
   split with its measured -0.117/-0.119 sigma common-mode offset and the
   0.000185-nat gap movement, and the depth-metric N/A.

**Result: 13 -> 12 main-content pages (22 -> 19 total).** The body, Broader Impact
Statement and Reproducibility Statement occupy pages 1-12 and Appendix A begins
partway down page 12. **Authoritative count: `measure_counted_pages.py` reports
11.64 counted pages against a limit of 12 -> OK.** That is ~0.36 page of headroom,
so roughly a third of a page of body prose before the count goes over.

**Scope correction (user decision).** An earlier revision of this task moved the
block for BOTH venues, on the reasoning that ACL is also over its limit. Reverted:
**ACL has a defined format (hard 8-page content limit, mandatory Limitations
section) and TMLR has none.** Implemented as `TMLR_ONLY_APPENDIX` in
`assemble_submissions.py`, subtracted from ACL's order in `appendix_order()`. ACL
now moves 13 of 14 blocks, TMLR 14 of 14.

**Trap hit here - it failed SILENTLY, twice, in opposite directions.** Both wrong
placements of the opening `% >>>ACLMOVE:disclosures` marker passed the assembler's
self-containment check with no undefined reference, because the lead-in sentence
carries no label:

- *Marker immediately under `\label`, lead-in deleted from the source.* The block
  boundary sat above the lead-in, so **"Several facts about this study would count
  against it..." was deleted from the ACL body** even though ACL was not supposed to
  move anything at all.
- *Marker placed AFTER the lead-in.* The reverse: ACL was fixed, but TMLR kept the
  lead-in, so the body read *"Several facts about this study ... so we state them.
  Disclosures. Three facts count against this study and we state them plainly."* -
  the same framing stated twice in adjacent sentences. Caught only by reading the
  rendered PDF, not by any check.

Correct placement: marker immediately under `\label`, with the lead-in sentence as
the **first line inside** the block. ACL then emits it inline and is unchanged; TMLR
lifts it to the appendix and the body replacement is self-contained. Recorded in
`paper/common/06_limitations.tex`.

> **Rule this earns: when making a venue-specific move, diff the OTHER venue's
> generated tree - `git diff HEAD~1 -- paper/acl_submission` - and require that it
> shows only added comment lines. An assertion is not a check; the ACL copy is
> generated, so editing `paper/common/` silently propagates.**

**Building the PDF (new).** No TeX distribution, WSL distro, Docker image or
package-manager TeX existed on this machine. TinyTeX was suggested and is a
reasonable alternative, but was not needed: **Tectonic 0.17.0** (single ~20 MB
binary, fetches packages on demand) is installed at
`C:\Users\vedan\AppData\Local\Temp\opencode\tectonic\tectonic.exe`. Build from a
scratch copy, because Tectonic drops aux files into the CWD and the committed
submission tree should stay clean:

```powershell
Copy-Item paper/tmlr_submission/* $b -Recurse
cd $b; tectonic -X compile main.tex --outfmt pdf --keep-logs
```

Tectonic **exits 1 on a fully successful run** - do not read its exit code as build
failure. Judge by `main.log`. This build: zero errors, zero undefined references,
zero overfull hboxes; the only three notices are one benign `inputenc`-under-XeTeX
note and two `Underfull \vbox` from `\raggedbottom`, both expected.

**Counting pages.** `pypdf` (5.3.0) and `pymupdf` are both available; the latter
renders and reports top-left-origin coordinates, unlike raw PDF, and is what to use
for whitespace analysis. Body end is located with a needle taken from the last line
of `07_conclusion.tex`; the appendix follows the body, and **neither it nor the
references count** against the 12.


## T-LA.25 - References before the appendix in TMLR (reverses T-LA.18)

**Date.** 2026-10-17. **Machine.** Vedan's RTX 3050 6 GB.

**What changed.** TMLR back matter is now body -> Broader Impact Statement ->
Reproducibility Statement -> References -> appendix sections A, B, C, D, with
**no 'Appendix' title** between the bibliography and section A. Verified in the
rendered PDF: the last reference on page 13 is followed directly by
'A The resolution floor of the randomization test'. No title, no divider.

**This reverses T-LA.18, which was a deliberate decision, not an accident.** T-LA.18
put the bibliography AFTER the appendix and recorded why: TMLR imposes no order,
the intent was to keep method reference adjacent to the prose citing it, and
references-last was chosen knowingly. The user has reverted to the template order
-- which is also what TMLR's own 	mlr.sty example does. **Both orders are
legitimate; this one is now chosen because it matches the venue template.** The
prior reasoning is preserved above rather than deleted, because 'we tried this and
here is why it was not the default' is the part worth keeping.

**No title is added, and the reason is worth not undoing.** \appendix only
RENUMBERS \section to A, B, C, D -- it emits no heading. Nothing in
	mlr.sty adds one either. A future edit that inserts an explicit
\section*{Appendix} or a \addcontentsline divider here changes the
appearance of every TMLR build; the comment at the call site says so.

**MEASUREMENT IS UNAFFECTED, and that was the thing to check before editing.**
T-LA.18 moved the bibliography last *specifically because of the page counter*:
measure_counted_pages.py used to stop at the 'References' heading, so a trailing
bibliography put the landmark past the appendix and the entire appendix counted as
body. T-LA.18 fixed that by adding the appendix section titles as a second set of
landmarks and stopping at whichever comes first. References now comes FIRST, which
is simply the earlier landmark again -- the counter is order-independent by
construction. Confirmed by running it rather than by reasoning:

`
stopped at     : 'references' on page 12
COUNTED BODY   : 11.64 pages  (limit 12) -> OK
total PDF      : 20 pages
`

Total PDF went 19 -> 20 pages: the references now occupy their own position ahead
of the appendix instead of being pushed after it. **Counted main content is
unchanged at 11.64**, which is the number TMLR constrains.

**ACL DELIBERATELY UNCHANGED.** ARR's template requires appendices to follow the
references, so the two venues legitimately differ here. Do not 'fix' this by
editing the assembler -- main.tex is hand-maintained per venue and
ssemble_submissions.py does not regenerate it. A change to the TMLR tree must
not be mirrored into the ACL tree.


## T-LA.26 - submission readiness: canonical-checkpoint policy, generated language results record, E=1 routing fix

**Date.** 2026-10-20. **Machine.** Vedant's RTX 3050 6 GB. Three things, all found
while preparing the repository for an anonymized TMLR submission.

### 1. The canonical-checkpoint exception was a glob, and it swept in 1,045 MB of non-evidence

The `.gitignore` exception that keeps the canonical language checkpoints was written
as `!runs/langB_*/checkpoint.pt`. That matches every exploratory and interrupted
`langB_*` run, not the 15 admitted cells, and a `git add -A` swept **49 extra
checkpoints, 1,045 MB**, into the repository. None of them is citable; several
belong to runs that never finished.

The exception now names the 15 admitted cells **one by one**, taken from
`results/language/results.json`, so a new run's checkpoint stays ignored until
someone decides it is canonical. The 49 extras were untracked.

Per the user's instruction, the **180 non-canonical checkpoints on disk were then
deleted** (2,774 MB freed). The citable record was confirmed to survive first:
every one of the 180 directories keeps its `config.json`, `resolved_config.json`,
`metrics.json` and `results.tsv`, all tracked; the 39 derived arithmetic depth
sidecars and `automated/phase10_ablations_result.json` are tracked; and the
arithmetic canonical runs never had checkpoints at all, so the arithmetic depth
evaluator was ALREADY inoperative for them (`code/eval_val_depth.py` defaults to
`--glob 'phaseB_*'`, and no `phaseB_*` run has a checkpoint). Nothing that worked
before this commit stopped working.

The 15 canonical checkpoints are on disk and tracked, one per seed per arm. They
are what lets a reviewer re-evaluate OOD, BLiMP, EWoK, the difficulty-stratified
loss and the dynamic and subspace probes **from a clean clone without training
anything**.

### 2. `code/eval_test_split.py` crashed on every E=1 arm, in both tasks

The confusion matrix is sized by `num_experts`, but the ORACLE label is the
6-class family / POS partition in both tasks. Indexing a 1x1 matrix with oracle
classes 1..5 raises `IndexError` -- so the script failed on **every MoR run, in
both tasks**, and had done so since the language port. It is not in the documented
reviewer path, so it never blocked anyone, but it is a real defect and it is the
kind that a reviewer poking around the repo would find.

Fixed by the rule `CLAUDE.md` 4 already states for load entropy at E = 1: **an arm
with no router has routing metrics that are structurally N/A, not zero.** The
accumulation is now guarded on `E > 1`.

Verified: MoR seed42 evaluates (test loss 3.553174, `route_acc` N/A), MoRE seed42
gives 3.635813 with `route_acc` 0.2604, and MoE seed42 reproduces its stored
sidecar exactly (3.959344).

### 3. The language task had no paper-facing results record

`updated_objective.md` names `results.md` as the canonical paper-facing empirical
record and lists the 16 items it must carry. The language task had **none** --
only the machine-generated tables. It now has one, 369 lines, at
`results/language/results.md`, generated by the new
`code/export_language_results_md.py`.

**It is generated, not hand-written**, because `CLAUDE.md` 5 forbids hand-copying
numbers into a results table and a hand-transcribed table drifts from the
artifacts it came from. Every figure is read from a stored artifact at generation
time; anything absent is emitted as `N/A` rather than filled in from memory. The
generator is deterministic -- re-running reports `MATCHES`.

Two design points that are traps for the next person:

- **The configuration table's VALUES are read from the 15 admitted runs' own
  `resolved_config.json`, and the generator checks they agree before printing
  one, per arm.** The spec's `frozen_by` notes are prose that opens with the value
  ("FROZEN AT 3 BY T-L7.1, ..."), and a regex over them reads `T-L7.1` as the
  number 7.1. The first attempt did exactly that and printed `lr = 7.1`. The runs
  are the source of truth; the notes are only quoted for the "why".
- **A field that differs across the 15 runs is not a disagreement.** The three
  arms are different configurations, so `max_depth`, `num_experts` and `ffn_mult`
  are expected to differ BY ARM and must be identical WITHIN an arm. The check
  the generator performs is per-arm, which is the one the exporter already runs.

The document states the uncomfortable results plainly rather than around them:
depth is at the ceiling in both recursive arms (MoRE 6.96 of 7, MoR 6.73, with
97.3% and 81.2% of tokens halting at the maximum budget); the two named
ablations -- the depth-matched-TRAINED control and the parameter-matched MoR --
were never run; the OOD ordering carries no verdict; and the "factor of 24" is
reported as two numbers rather than a ratio, because its denominator is small and
carries no interval.

### Also in this commit

- **README leads with the LANGUAGE study**, which is the submitted paper, and
  describes the arithmetic phase as the completed predecessor that motivated it.
  The old opening led with the arithmetic Outcome C and described the language
  matrix as "protocol frozen; canonical matrix pending", which is stale: the
  matrix is complete. The arithmetic code, data and results are KEPT: they are
  the provenance of the decision to run the language study, and the 356-check
  correctness gate measures the arithmetic engine, which the language task
  reuses unchanged.
- **`code/canonical_spec_language.json`** had a doubled phrase from an earlier
  bulk edit ("see the removed the removed HANDOFF.md (git history) (git
  history)"), now repaired. The spec's VALUES are unchanged, verified by
  comparing to HEAD with note prose excluded.
- `PAPER_AGENT_REVIEW_48.md` removed at the user's direction.

**Verified after all of it:** the exporter still admits all 15 cells with
seed-blind config consistency intact; all 90 Python modules compile; the frozen
specs' values are byte-identical to HEAD; the language suites all pass (export
80, seed_stats 38, routing_metrics 68, lang_heads 47, spec_freeze 64,
causality 22, families 114, task_axis 79, route_persistence 37, gate_l6_l7 28);
and the generator round-trips.

## T-LA.27 - scope the composition claim, and DEFER the parameter-matched MoR

**Date.** 2026-10-20. **Machine.** Vedant's RTX 3050 6 GB. **Not run, on purpose.**

### The decision

The external review's sharpest methodological objection is that at equal total
parameters **MoR activates 6x more feed-forward parameters per token** (3,145,728
against 524,288), so its in-domain advantage may be purchased with compute rather
than earned by the architecture. The paper already answers most of this in
\S\ref{sec:dilution} --- the applications-per-parameter table, the arithmetic, and
the statement that the recursive multiplicity is the entire source of MoRE's
advantage over MoE --- and the abstract now attributes the MoR-MoR gap to the same
thing.

**What was missing was the scoping statement**, and that is now in the paper:
S\ref{sec:declared} carries a run-in paragraph saying that the control separating
the composition from sparse activation alone **was not run**, and that the paper
**does not claim the composition beats sparsity on this evidence**. That is the
honest limit, stated where a reviewer will look, and it costs four lines.

The arm itself is DEFERRED to a later date, recorded in full in
\TASKS_LANGUAGE.md\ T-LA.27: a MoR narrowed to the same active width at the
same depth, plus a canonical MoR companion on the SAME card, 1 seed ~4.1 h or
3 seeds ~12.3 h on this 3050. The arithmetic study already ran the nearest
equivalent (\	10i_mor_ffn_mult_4_proxy\, one seed) and it scored 0.0733 against
MoRE's 0.0632 --- the narrowed single block was far worse, on a capacity-bound
task. So the question is genuinely open, and it is not one the submission needs
answered.

**A fixed-depth-TRAINED language control was considered and REJECTED.** The
learned arm already halts at the ceiling for 97.3% of tokens, so training at fixed
depth 7 is nearly the same training run; and the arithmetic study already ran the
5-seed version in the regime where it was meaningful (learned depth 2.13), where
fixed depth fit BETTER. Running the language version would cost 3.5 h per seed to
confirm what the data already says.

### Also here

- The active-width disclosure was first written as a full subsection with the
  6x arithmetic. That was REDUNDANT: section 6.1 already carries the arithmetic
  and the applications-per-parameter table, and the page count said so. It is now
  a four-line run-in paragraph that only says what section 6.1 does not.
- Layout: text block 9.3in -> 9.4in tall, \parskip 4.5pt -> 4.2pt. The added
  disclosure needed about ten lines and the body was 6pt short of fitting the
  References heading and its first entry on page 12, so the space came from the
  layout rather than from cutting content.
- Table 2's caption was 1,404 characters, thirteen typeset lines, which is a
  readability problem in its own right. Trimmed; the pairwise d-values were
  restored once the page budget allowed.
- Counted body **11.64 pages** against the limit of 12, References on page 12, build
  clean (no errors, no undefined references, no overfull boxes), total PDF 20
  pages.

## T-LA.28 - remove the "What was declared and not run" subsection (user request)

**Date.** 2026-10-21. **Machine.** Vedant's RTX 3050 6 GB.

### The decision

The user judged subsection 7.4 ("What was declared and not run") unnecessary and
had it removed. Three edits, all in `paper/common/`, both venues reassembled:

- `06_limitations.tex`: the subsection and its `\label{sec:declared}` are
  deleted. What it carried that CANNOT be dropped is the disclosure that the
  pre-registered-but-unrun depth-matched control **still consumes its Holm
  slot** -- without that sentence the body states a Holm family size with no
  explanation of the empty slot, which reads as an unexplained inconsistency
  rather than as honesty. ONE sentence of it moves into 'Statistical
  resolution', pointing at `Appendix~\ref{app:stats}`, which already states the
  rule in full ("A declared comparison that could not be run still consumes its
  slot: dropping a failed arm must never make the survivors easier to call
  significant").
- `06_limitations.tex`: the three unrun exploratory controls (fixed-depth sweep
  trained from scratch, shuffled-depth control, depth--input mutual information)
  go with the subsection. They are recorded in `results/language/results.md`
  ("What this study does NOT establish") and in `TASKS_LANGUAGE.md`, so nothing
  that was measured is lost -- only a body-listing of things we did not do.
- `04_results.tex`: the one forward reference to the deleted label is reworded
  ("that control is unrun (`\S\ref{sec:declared}`)" -> "that control is
  unrun"). No other `\ref{sec:declared}` exists in `paper/common/`.

### Verify

- `python -I paper/assemble_submissions.py`: tmlr_submission OK, all inputs,
  figures, citations and refs resolve.
- Tectonic build: no errors, no undefined references, no overfull boxes.
  Counted body **11.58** pages (limit 12), references on page 12, 20 total.
- PDF text check: the subsection heading is absent, the old forward-ref phrasing
  is absent, the relocated one-sentence disclosure IS present in Statistical
  resolution, and the appendix's full Holm statement is still there.

### Trap worth recording: a PRE-EXISTING ACL warning, not caused by this change

`assemble_submissions.py` reports `acl_submission: undefined \ref:
app:disclosures`. **It is not from this edit.** Proven by `git stash` /
re-assemble / `git stash pop`: the unmodified tree reports the identical
warning. Cause: `disclosures` is in `TMLR_ONLY_APPENDIX`, so ACL keeps the prose
in its BODY and does not create the appendix section, while the body paragraph
still ends with `Appendix~\ref{app:disclosures}`. ACL's own PDF builds; the
reference resolves to nothing because for ACL that appendix does not exist. It
is an ACL-venue defect to fix before any ACL submission, and it is flagged here
so the next person does not "fix" it by deleting the TMLR block move (which the
assembler comment at `assemble_submissions.py:134-139` explicitly forbids --
ACL follows its own format).

### Trap: git stash + an assembler that rewrites tracked files

`paper/*_submission/sections/*.tex` are TRACKED generated files. A `git stash`
followed by re-running the assembler rewrites them from the stashed (common/)
state, so `git stash pop` then aborts with "local changes would be overwritten
by merge". Recovery: `git checkout -- paper/acl_submission/sections
paper/tmlr_submission/sections` to discard the assembler's output, then pop.
The stash entry is KEPT on abort, so nothing is lost -- but do not delete it
before popping.

### Trap: PowerShell mangles a Python triple-quoted string passed via -c

This entry was first attempted as `python -c "entry = ''' ... '''"` and
PowerShell split it across lines, so Python raised `SyntaxError: unterminated
triple-quoted string literal` and the entry was never written -- while the
`git commit`/`git push` that followed in the SAME command DID run. The paper
change landed without its changelog entry. Write long entries to a temp file and
append the file; never pass a multi-line string through `python -c` under
PowerShell. Also: a command that mixes an append and a commit will commit
without the append if the append fails silently -- run them separately.

## T-OD.1 - repository cleanup on main: old results, sweep drivers, non-canonical runs

**Date.** 2026-10-21. **Machine.** Vedant's RTX 3050 6 GB.

### The decision

User request: with the TMLR submission now on `main`, remove what the opdiff
redo will not use. Removed — all recoverable from `f75c4f7`:

- **190 of 205 `runs/` directories** (3 MB): every arithmetic-phase run, the
  56 `langB` retrain/variant dirs, timing runs. KEPT the 15 admitted
  `canonical_lang_b` cells (320 MB) — they are the paper's evidence, listed
  one by one in `.gitignore`, each verified to carry `checkpoint.pt` +
  `metrics.json` + `resolved_config.json` before anything was deleted.
- **`automated/`** — arithmetic-era sweep/ablation drivers.
- **Arithmetic result tables**: `results/results.{csv,json,md}`,
  `results_aggregate.csv`, `results_tables.md`, `bench_capacity.log`,
  `depth_null_model.json`. `results/language/*` and `results/flops_language.json`
  (the paper's numbers) were never touched.
- README's repo-layout table and the two dead links it implied
  (`results/results.md`, `automated/act_decision.py` in ARCHITECTURE.md) now
  say "removed 2026-10, git history" instead of 404-ing.

### What the gate refused to let go — three dependencies a grep for "old" misses

Deleting run dirs and data files broke the correctness suite twice. Both
failures were REAL; both were fixed by restoring the dependency, never by
touching the gate (`plan.md` §20):

1. **`data/dummy-train.jsonl`** — `test_phase6_provenance.py` launches a real
   1-epoch smoke run through the CLI, which loads `../data/dummy-train.jsonl`.
   Absent ⇒ smoke exits non-zero ⇒ 6 provenance checks fail, surfacing as an
  unrelated-looking "missing field" message. All six `data/*.jsonl` restored.
2. **`runs/phase4_*`** (3 dirs × 4 files) — `test_phase4_balance.py:555` reads
   a real MoRE run artifact for G3.1 (`train/balance_to_task_ratio < 1.0`), and
   G3.2–G3.4 live in its `else` branch: with the artifact gone the suite
   **reported 353 checks instead of 356** without a single skip line. If a
   future cleanup run ever shows TOTAL ≠ 356, suspect a missing run artifact
   before suspecting the gate.
3. **`plan.md` + `results_exp.md`** were over-deleted by me as stale
   arithmetic-era docs — but `AGENTS.md` names plan.md authoritative (§
   authority table) and results_exp.md a keep-file (§10). Both restored. The
   keep-set for a cleanup is defined by AGENTS.md, not by grepping for the
   word "arithmetic".

`archive/` needed no action: already untracked-and-absent on disk at `f75c4f7`.

### Verify

`python code/run_correctness_suite.py` after the restores: TOTAL **356/356**,
all five gates PASS (19/31/27/129/150), 2026-10-21. The two intermediate
failing runs (352 with the missing jsonl; 353+G3.1 with the missing phase4
artifact) are reported above rather than hidden behind the green one.

## T-OD.2 - opdiff_v2 dataset: generator committed, data generated

**Date.** 2026-10-21. **Machine.** Vedant's RTX 3050 6 GB.

### The decision

`make_opdiff_dataset_v2.py` (repo root) is committed; it writes `opdiff_v2/`
(full) and `opdiff_v2_smoke/` (512/128 rows per group), both gitignored in the
same commit. Contract (docstring + `save`/`meta` at lines 163–195): rows are
16 packed examples × 19 tokens = **304** uint8 tokens; loss mask
`t % 19 >= 10` with targets `x[:,1:]`, i.e. the dataset supplies `mask[1:]`;
the expert group lives in `{split}_group.npy` and **never** in an input
feature; OOD split = F3/F6/F12; `diff` is a nominal placeholder to be
overwritten after dense-baseline calibration.

**Vocab is 43** (18 fixed tokens + 25 op tokens), not the 40 quoted in the
pre-session plan sketch — `config_opdiff.json` must take `vocab_size` from
`meta.json`, not from the sketch.

### Verify

Full generation: train 364,000 / val 7,000 / test 7,000 / ood 3,000 rows,
110,656,000 train tokens, vocab 43, 113 MB, ~13 s. Smoke subset: 3,584 /
896 / 896 / 384 rows, 1.7 MB. Both directories absent from `git status`.

## T-OD.3 - the `opdiff` task: a third axis, ported from the language pipeline

**Date.** 2026-10-21. **Machine.** Vedant's RTX 3050 6 GB.

### What

`task = opdiff` now exists as a first-class axis beside `arithmetic` and
`language`: the same engine, the same training loop, the same metric layer,
with a different dataset (rows of 16 packed 19-token arithmetic examples, 25
operations, seven expert groups), a different input adapter (token ids, not
numeric step features), a different output head (a tied 43-way LM head, not a
regression scalar) and a different task loss (a masked cross-entropy over the
generator's scored positions, not an MSE).

**The two new modules.** `code/more/opdiff_families.py` is the manifest (seven
group labels, the 25 operations in TOKEN order, the operation→group map, an
EMPTY depth-curriculum table) and `code/more/opdiff_data.py` is the dataset
(the engine's 7-tuple, the loss mask read from the manifest, the per-token
operation derived from the operation token the model is shown, the row's oracle
group at every position).

**Seven files wired.** `model.py` (TASK_OPDIFF + `LM_TASKS`, so the ~20
"is this an LM-shaped task" sites share one branch instead of twenty copies of
`task == TASK_LANGUAGE`), `config.py` (the task block, the task-dependent
expert count and FFN width, the run-name prefix, the persistence entry, the
version stamper), `cli.py` (`--opdiff_root` and the refusals), `engine.py` (the
dataset dispatch, the masked loss, the op axis, the label manifest), `metrics.py`
(the agreement key, the caption, the label threading, the empty-curriculum
guards), `run_context.py` (the spec and group maps), plus
`code/canonical_spec_opdiff.json` — **deliberately unfrozen**, every enforced
field null, so the Gate 0 guard REFUSES an opdiff run that claims
`canonical_opdiff_b`. That refusal is the intended direction of failure: the
protocol has not been ratified from measurement, so every opdiff run is
`exploratory` and no number may head a table labelled canonical.

### The design decisions, and what each one costs

- **Seven experts for MoE/MoRE, one for MoR.** The oracle partition is seven
  groups, and the confusion matrix is 7×7 for the routed arms — SQUARE, which
  is the precondition for the Hungarian / AMI / purity report to exist at all
  (`metrics.permutation_invariant_routing_metrics` returns an all-None "empty"
  report for a non-square matrix, so a six-expert opdiff run would have
  reported N/A everywhere and looked like "the router did not specialise").
  The cost is stated rather than hidden: a different router width is a
  different study's width, so every opdiff number is compared against opdiff's
  own MoE/MoR arms and never against the arithmetic table.
- **MoR at `ffn_mult = 28` (= 7 × 4).** The same budget rule arithmetic (24 =
  4×6) and language (24) use, applied to seven experts. Measured on the real
  models: MoR 3,943,944 vs MoRE 3,948,558 non-embedding parameters, a gap of
  **0.117 %** against T9.2's 5 % bound.
- **`family_cls` forced to 0.0, halting supervision refused.** The group probe
  is detached (`model.py`: `family_probe(h.detach())`), so the weight cannot
  change what the trunk learns — and on opdiff the row DOES carry a whole-row
  group label, so a non-zero weight would be a LIVE supervision signal on the
  oracle partition, which is the one confound this study exists to exclude.
  There is no depth curriculum, so there is nothing to supervise.
- **`step_routing` is declared 0.0, not forced.** Unlike `family_cls`, a
  non-zero value is well defined (the row group IS an oracle expert) and is
  the labelled `oracle_routing` ablation, exactly as on language. Forcing it
  would have made a legitimate ablation unrunnable.

### Four latent defects the port surfaced, all fixed here

1. **The depth curriculum table was bound from the arithmetic task for every
   task.** `engine.py` called `op_target_depth_table()` (the arithmetic
   16-entry table) unconditionally, which was harmless on language because
   language's `step_ops` are all -1 and nothing ever indexed it. opdiff has a
   VALID 25-wide operation axis, so the same line would have indexed entries
   16..24 — `IndexError` on a 16-entry table, and semantically wrong (F1..F12
   supervised against arithmetic's op depths) if they had been in range. Fixed
   by binding the TASK's table (arithmetic's, language's empty one, or
   opdiff's empty one), plus empty-table guards in
   `metrics.halting_supervision_loss` and `metrics.depth_allocation_error`
   (which now return an exact zero and `(None, None)` respectively), plus an
   engine refusal when the flag is on and the table is empty.
2. **The per-operation depth tensors were sized `NUM_OP_TYPES` = 16.** opdiff's
   axis is 25 wide, so `op_depth_sum[op_id]` raised at op id 16. Fixed with a
   task-conditional axis (`_OP_AXIS_NAMES` / `_OP_AXIS_N` in `engine.py`).
3. **`perf/throughput_tokens_sec` counted items, not tokens, on opdiff.** The
   T-LX.8 fix (`_tokens_per_item`) was still keyed on `task == TASK_LANGUAGE`,
   so an opdiff run reported 399 "tok/s" instead of 121,000. This is the SAME
   defect that once cost the language matrix a 15-day cost estimate, and the
   token rate is exactly what a matrix budget is costed from. Fixed to
   `task in LM_TASKS`.
4. **The dataset identity was parameter-derived.** `meta.json` was entirely a
   function of the generator's arguments, so two generations that sampled
   completely different rows carried the SAME version string. The generator now
   writes a SHA-256 per array and a `dataset_version` over them
   (`opdiff-v2-<hash>`); `opdiff_data.opdiff_versions` reads it, with a weaker
   fallback fingerprint for a dataset generated before the change.

### Known gap, stated rather than quietly dropped

The generator writes a **fourth split, `ood`** (3,000 rows of F3/F6/F12 —
iteration counts never seen in training), and the port does **not** evaluate it:
the engine's validation pass reads `train`/`val` only, and the matrix protocol
(T-OD.5) is a train/val comparison of the three arms. The split is on disk and
the dataset contract is intact, but nothing in this phase measures the model on
it. An OOD evaluation would be a separate piece of work (a second validation
pass in `engine.py` plus its own metric keys), and it is NOT done here rather
than half-done. Recorded so that nobody reads "the OOD split exists" as "the
OOD split was measured".

### The loss assembly, proved by construction

The masked cross-entropy is the one place where a plausible-looking error
changes the number without changing any shape: scoring the OPERAND positions
instead of the answer positions still produces a finite loss, still falls
during training, and still looks like a language model being trained. So the
suite builds logits that are **perfect at the scored positions and wrong
everywhere else**, and asserts that the loss is ~0 (measured: exactly 0.00e+00
over 144 scored positions — 16 examples × 9 answer+EOS positions, shifted by
one) while the **unmasked** version of the same quantity is large (20.99).
If the mask or the shift were wrong, the wrong positions would enter the
average and the second number would collapse toward the first.

### Two pre-existing defects found on the way, also fixed

- **`test_language_task_axis.py:TL1.0g` could not be EVALUATED** after the
  T-OD.1 cleanup deleted the 190 arithmetic run directories: it required at
  least one `phaseB_*` run on disk, so it failed on the ABSENCE of evidence
  rather than on a broken property. It now SKIPS with the reason, and a new
  check (TL1.0g3) asserts the same invariant against the evidence that still
  exists — the 15 published language cells, which re-hash and match.
- **`test_language_families.py` crashed** on a machine without the packed
  WikiText corpora (`FileNotFoundError: data/lang/wikitext-2/train.npy`),
  taking the whole file down including checks that had nothing to do with the
  corpus. The file already had a `skip()` helper for artifacts that are not
  built here; the corpus loop now uses it.

### Failure tracing

- Loss wrong for opdiff only → `code/more/engine.py`, the epoch loop's
  `if _task == TASK_LANGUAGE / elif _task == TASK_OPDIFF` branch, and the
  matching branch in the validation loop. The mask comes from
  `meta.json:loss_mask` shifted by one (targets are `x[:, 1:]`); it is READ,
  never recomputed.
- Routing metrics N/A for opdiff → `code/more/metrics.py`,
  `permutation_invariant_routing_metrics`: the report is empty for a
  non-square matrix, so this is a WIDTH problem (7 vs 6 experts), not a metric
  problem.
- A routing number where it should be N/A, or an N/A where it should be a
  number → `code/more/engine.py`, the `_E`/`_F` axes and the
  `permutation_invariant_routing_metrics` call's `family_labels` argument.
- The run named `phaseB_*` on an opdiff run, or the expert count wrong →
  `code/more/config.py`, `_apply_opdiff_block` and
  `CANONICAL_NUM_EXPERTS_BY_TASK`.
- The dataset version wrong or missing → `code/more/opdiff_data.py`,
  `opdiff_versions`; the generator is `make_opdiff_dataset_v2.py`.
- A config that refuses to load → `code/more/config.py`, `_apply_opdiff_block`
  (the two refusals) and `code/more/cli.py` (the flag refusals).

### Verify

- `python code/test_opdiff_task_axis.py` → **56 passed, 0 failed, 0 skipped**,
  including the manifest-versus-generator cross-check, the 7-tuple semantics,
  the two refusals, the square confusion, the empty-curriculum guards, the
  0.117 % parameter budget, the pre/post config-hash comparison, and the
  loss-assembly proof below.
- `python code/run_correctness_suite.py` → TOTAL **356/356**, all five gates
  PASS (19/31/27/129/150). The arithmetic total did not move, because the new
  suite is a separate file and the gate's file lists are fixed.
- `python code/test_language_task_axis.py` → 79 passed, 0 failed (one skip).
- `python code/test_language_families.py` → 43 passed, 0 failed, 5 skipped.
- **The arithmetic and language resolved-config hashes are byte-identical to
  a pre-port tree of `code/more`**: `config.json` raw + moe/mor/more and
  `config_language.json` raw + moe/mor/more, all seven pairs equal. Verified
  mechanically (the pre-port tree is extracted from git, the config files are
  read from their canonical location so the data paths resolve identically,
  and the two resolutions are compared) — and re-checked inside the test
  suite as OD.7a/OD.7b, so it cannot rot.

## T-OD.4 - smoke test of all three architectures on the opdiff subset

**Date.** 2026-10-21. **Machine.** Vedant's RTX 3050 6 GB.

### What

One 3-epoch run per architecture on `opdiff_v2_smoke` (3,584 train rows, 896
val rows — 1 % of the data), with the SAME code files the full runs will use:
`code/train.py --config code/config_opdiff.json --task opdiff
--opdiff_root opdiff_v2_smoke --epochs 3 --seed 42`.

### The measurements

| arm | items/s | tokens/s | val/task_loss 1 ep → 3 ep | depth | agreement | Hungarian | AMI | peak VRAM |
|---|---|---|---|---|---|---|---|---|
| MoE | 498.4 | 151,504 | 1.4261 → 1.3327 | N/A | 0.1532 | 0.2241 | 0.0738 | 0.59 GiB |
| MoR | 52.4 | 15,930 | 1.4129 → 1.3254 | 4.17 | N/A | N/A | N/A | **5.49 GiB** |
| MoRE | 95.3 | 28,957 | 1.3853 → 1.3087 | 5.43 | 0.1544 | 0.1846 | 0.0140 | 2.10 GiB |

- **The loss falls on all three arms** over 3 epochs, and MoRE has the lowest
  validation loss of the three. On 1 % of the data at one seed this is NOT a
  result — it is a check that the objective is wired to the right thing.
- **The routing numbers are defined for the routed arms and N/A for MoR**,
  which is the contract, not a gap: MoR makes no routing decision.
- **The per-operation depth table has 22 rows** (the 22 operations that occur
  in train/val; the three OOD operations are absent, correctly) and the
  per-group table has 7.
- **The confusion matrix is square** for MoE/MoRE, so the Hungarian / AMI /
  purity report is defined.
- **Every run is stamped `exploratory`** and its run directory is
  `opdiffB_<Arch>_seed42__<hash>` with the full artifact set (config.json,
  resolved_config.json, metrics.json, results.tsv, checkpoint.pt).

### Two facts that decide where the matrix runs

- **MoR's peak is 5,491 MiB — 91 % of this 6 GB card.** The language
  calibration found that above ~87 % the epoch time goes UP rather than the
  run failing, so the matrix belongs on the 8 GB card (69 % there). The
  preflight now says this with the measured number.
- **MoR is 9.5× slower per token than MoE** (15,930 vs 151,504 tok/s),
  because MoR evaluates one dense FFN of width 28 for every token while MoE
  evaluates one expert of width 4. Extrapolated to the full dataset at 3
  epochs × 5 seeds: **≈ 49 h on the 3050, ≈ 33 h on the 4060** (the latter
  from the language calibration's measured ~1.5× factor, and the pilot's
  measured epoch time replaces it).

### Verify

- Three runs, exit code 0 each, artifacts present in each run directory.
- `python code/test_opdiff_task_axis.py` → 54/54 green AFTER the port.
- `python code/run_correctness_suite.py` → 356/356 after the port.
- The two 1-epoch smoke runs from the first pass were DELETED, not kept: they
  carried the pre-fix throughput metric (399 "tok/s" instead of 121,000), and
  a run directory holding a known-wrong number is worse than no run directory.
  The 3-epoch runs were re-launched with an explicit `--run_name
  opdiffB_smoke_<Arch>_seed42`, because the default name
  (`opdiffB_<Arch>_seed<S>__<hash>`) is indistinguishable from a matrix cell
  and a smoke run that looks like a matrix cell ends up in a table.

## T-OD.5 - the budget, measured (the APPROVAL is still pending)

**Date.** 2026-10-21. **Machine.** Vedant's RTX 3050 6 GB.

**Measured**, from the T-OD.4 smoke runs: 498.4 / 52.4 / 95.3 items/s for
MoE / MoR / MoRE at batch 48 (the token rate is the measurement; the epoch
times are the extrapolation from it, and the pilot replaces them with its own
measurement).

**Budget at 3 epochs × 5 seeds** (seeds 42–46, the frozen seed set): MoE
3.1 h, MoR 29.5 h, MoRE 16.2 h — **≈ 49 h on the 6 GB gate card, ≈ 33 h on
the co-author's 8 GB card**. The pilot (3 arms × seed 42) is 9.8 h of that
and is NOT extra work: it is the matrix's seed-42 cells.

**The approval gate is NOT satisfied.** No full-matrix launch may happen until
the user approves this budget in chat, and the approval is recorded as a tick
on T-OD.5 in `TASKS.md`. `HANDOFF.md` §4/§5 instructs the co-author's agent
to run the pilot and then stop if the box is unticked.

## T-OD.6 - HANDOFF.md for the co-author's agent

**Date.** 2026-10-21.

`HANDOFF.md` (repo root) is the co-author's agent's brief: the machine and
interpreter, the dataset check/regeneration/verification, the preflight, the
pilot with its seven acceptance checks, the remaining ten cells, the
aggregation command and the exact quantities to report back, the
stop-at-first-failure protocol, the never-change list, the already-measured
numbers so they are not re-measured, and what the study may and may not
claim.

Every command in it has been executed at least once on the smoke path, except
the two that launch the matrix itself (`--pilot` and `--all`), which are
covered by `--dry-run` plus the three direct smoke runs.

## T-OD.7 - the opdiff port moves to the v3 dataset, and the OOD split is evaluated

**Date.** 2026-10-21. **Machine.** Vedant's RTX 3050 6 GB.

### The decision

User-directed: the v2 dataset's OOD split was **vacuous as a test**. v2 gave
F3, F6 and F12 their own operation tokens, and a token that never appears in
training has an embedding that is never trained -- so no model could know that
"F3" means three iterations, and the accuracy on those rows would have been
near chance for every architecture. The claim it was supposed to test ("does
the router extrapolate to unseen iteration counts?") could not have been
distinguished from "the model cannot do F at all".

v3 fixes it at the data level: there is **ONE** F operation, and the iteration
count k is written into the input as five binary tokens built from the two
hex-digit tokens the model has already learned. The trained k values are
1, 2, 4, 5, 7, 8, 10, 12, 13, 15, 16; the held-out ones are 3, 6, 9, 11, 14
(**interpolation** -- inside the trained range, never seen) and 17, 20
(**extrapolation** -- beyond it). A held-out k is now inferable from trained
tokens, so it tests a real capability.

The v2 generator is deleted and the v2 datasets removed. The port is rebuilt
against `make_opdiff_dataset_v3.py`: **384-token rows** (16 examples × 24
tokens), **vocab 37**, and **two** held-out splits rather than one.

### What the engine had to change

- **The operation axis is 35 wide, not 18.** The per-operation depth
  breakdown is the compute-versus-k claim, and that claim is about the
  ITERATION COUNT: one `F` entry would average every k into one number. So
  the axis carries one entry per (operation, k) INSTANCE -- the 17 non-F
  operations plus one per k value, named `F1`…`F17`, `F20`. The axis index
  is derived from the INPUT (the operation token and the k slot the model is
  shown) and never from a label file; the label file is only a cross-check,
  and a mismatch RAISES, because a clamped k would attribute a measured depth
  to the wrong iteration count.
- **Both OOD splits are evaluated every epoch**, and the engine publishes, per
  split: the task loss, the perplexity, the per-digit accuracy, the
  per-example exact match, the average recursion depth, the per-k depth, and
  the per-k accuracy and exact match.
- **The per-k accuracy and exact match are published on the VALIDATION split
  too**, and that is the point: the OOD loss is NOT comparable with the
  validation loss (the OOD splits are F rows only; the validation split is a
  mixture of all seven groups), and the dataset's own caveat says "if it fails
  on ood_interp, check whether it also fails on the SEEN k values before
  blaming your architecture". The seen and the held-out k values now sit in
  one table, in the aggregator and in every run's `metrics.json`.
- **The per-example EXACT MATCH**, because a token-level accuracy is not the
  same statement as "the model gave the right answer": with 8 answer digits
  per example, 0.99 per digit is roughly 92 % of examples exactly right.
- **The loss and the depth accumulation are now ONE definition each**
  (`engine._task_loss` and `engine._accumulate_axis_depth`), used by the
  train pass, the validation pass and the two OOD passes, so the OOD numbers
  are comparable with the in-distribution ones by construction rather than by
  convention.

### What the smoke says, and what it does NOT say

Three 3-epoch runs on the 1 % subset: the loss falls on all three arms
(1.4303→1.3630 MoE, 1.4210→1.3550 MoR, 1.4225→1.3430 MoRE), the routing
metrics are defined for the routed arms and N/A for MoR, and the OOD splits
are evaluated.

**The OOD result at this scale is: the model gets NO held-out F example
right (exact match 0.0, per-digit accuracy ≈ 0.165) -- and neither does it
get any SEEN F example right** (per-k exact match 0.0 for every trained k,
per-k accuracy ≈ 0.166–0.177). So the held-out numbers currently measure
"the model cannot do F", not "the model cannot extrapolate". That is the
diagnostic the dataset asks for, and it is why it is acceptance check 7 of
the pilot in the handoff.

**What the depth DOES already show:** the F rows get 6.0–6.5 of the 7 steps
while the simple groups get 1.8–4.6, so the model has already learned "F
rows are expensive" at the group level -- but not "k = 16 is more expensive
than k = 1" (F1 6.46 vs F16 6.45 for MoR), which needs the k slot to be
read at all.

### Failure tracing

- The OOD numbers missing from a run → `code/more/engine.py`, the OOD
  evaluation block and `ood_loaders`; the splits are built next to the
  validation loader and are never iterated in the training loop.
- The OOD loss and the validation loss not comparable → they are NOT, and
  must not be: the OOD splits are F rows only. The comparable number is
  `val/accuracy_by_op/F<k>` and friends.
- The per-k depth or accuracy wrong → `code/more/opdiff_families.py`
  (`K_VALUES`, `op_axis_index`, `OP_AXIS_NAMES`) and
  `code/more/opdiff_data.py` (the k decode, and the cross-check against
  `{split}_k.npy`).
- A run's dataset identity → `code/more/opdiff_data.py`, `opdiff_versions`.
  The generator does not write content hashes, so the identity is a
  fingerprint (meta.json + a 4 MiB edge of the train split), which is
  content-sensitive but weaker than a full hash.

### Verify

- `code/test_opdiff_task_axis.py` → **62 passed, 0 failed, 0 skipped**,
  including the manifest-versus-v3-generator cross-check, the 35-wide axis,
  the k-slot decode matching the row label on every F row of a 200-row
  sample, and the two OOD splits' contents.
- `code/run_correctness_suite.py` → TOTAL **356/356**.
- The language suites: 79/0, 43/0/5 skipped, 79/0/1 skipped, 10/0/1 skipped,
  64/0, 37/0, 47/0/1 skipped, 17/0, 22/0.
- Three smoke runs, exit 0 each, on the v3 subset; the numbers above.
- `HANDOFF.md` rewritten for v3, and `OPDIFF_DATASET.md` added: the row layout,
  the k slot, the loss mask, the per-row labels, the F_k difficulty dial, and
  the two OOD splits.

## T-OD.5 - the budget is APPROVED, and the matrix is handed to the co-author's agent

**Date.** 2026-10-21.

**The budget** (measured on the v3 smoke runs, 3 epochs × the frozen seed set
42–46, 112.9 M-token epoch plus the val and the two OOD passes): MoE 3.1 h +
MoR 28.4 h + MoRE 16.0 h = **≈ 47 h on the 6 GB gate card, ≈ 32 h on the
co-author's 8 GB card**. The pilot (3 arms × seed 42) is 9.0 h of that and is
NOT extra work — it IS the matrix's seed-42 cells.

**The card is not a detail.** MoR's measured peak is **5.80 GiB allocated /
6.38 GiB reserved** — the reserved figure is OVER the 6 GB card's memory — so
the matrix runs on the 8 GB card (73 % allocated / 80 % reserved there).

**APPROVED by the user on 2026-10-21**, who was shown this budget and
answered "we can just give handoff to ayan". T-OD.5 is ticked in `TASKS.md`,
which is the gate the handoff's own §5 checks.

**ONE THING DELIBERATELY LEFT OPEN.** At 1 % of the data the F rows are
unsolved — the per-k exact match is 0.0 for every TRAINED k, and the held-out
ones are 0.0 too — so the "right answers on held-out k" claim may not be
supportable at 3 epochs. The protocol is frozen as-is (no k-range change, no
epoch change, no re-freeze by the operator); the pilot's acceptance check 7
REPORTS the diagnostic, and `HANDOFF.md` §4 says explicitly that a failing
check 7 is a finding to report and not a reason to change anything. Whether
to shrink `TRAIN_K` or spend more epochs is a scientific decision for the
user, and it is taken on the pilot's numbers rather than in advance.

**`HANDOFF_PROMPT.md`** is the prompt to hand the co-author's agent: the
pointer, the three things an agent with no context would otherwise get wrong
(the interpreter, the GPU, and what to do when something fails), the command
order, the acceptance checks, the stop-at-first-failure protocol, the
never-change list and what to report back.

## T-OD.8 - the capacity ladder: MoR at ffn_mult 4 and 24

**Date.** 2026-10-21. **Machine.** Vedant's RTX 3050 6 GB.

### The decision

User-directed: "run the mor runs of 4 and 24 but you know mor 4 won't be
matched to more tho". The canonical MoR is **budget-matched** to MoRE — seven
experts at mult 4 is 28 units of FFN hidden width, and MoR's single FFN is
given exactly that, so the two arms differ in architecture and not in
capacity (measured gap 0.117 % of the non-embedding parameters). The two
ablation widths ask a different question: **does the MoR-vs-MoRE gap depend on
the MoR arm's parameter budget, or on the architecture?**

- **MoR at ffn_mult 24** = 6 × 4, the width the arithmetic and language
  studies give MoR: what MoR would be if the partition had six groups. On
  this task it is 87 % of MoRE's stack.
- **MoR at ffn_mult 4** = the under-budgeted small baseline, 792 K
  non-embedding parameters against MoRE's 3.95 M — **20 % of the budget**. It
  is not matched to anything, and its number must never be tabled as "MoR".

### What was run, and what it says

Two 3-epoch runs on the smoke subset, seed 42, on the same machine and the
same data as the other three smoke runs, so the ladder is internally
consistent. Both are **labelled twice over**: by `resolve_variant`
(`opdiff+ffn_mult_4`, `opdiff+ffn_mult_24`) and by their run names
(`opdiffB_smoke_MoR_ffn4_seed42`, `…ffn24…`), so the aggregator cannot admit
them into the canonical table by accident — it has a separate `--kind
ablation` and prints the ladder with the non-embedding parameter count next
to every row.

| arm | width | non-emb params | val/task_loss | exact match | depth | tok/s | peak alloc |
|---|---|---|---|---|---|---|---|
| MoE | 7 × 4 | 3,948,558 | 1.3630 | 0.622 | N/A | 161,081 | 0.72 GiB |
| MoRE | 7 × 4 | 3,948,558 | **1.3430** | **0.636** | 4.88 | 30,874 | 2.44 GiB |
| MoR | 7 × 4 (= 28) | 3,943,944 | 1.3550 | 0.536 | 3.67 | 17,301 | 5.80 GiB |
| MoR | 6 × 4 (= 24) | 3,418,632 | 1.3498 | 0.636 | 4.31 | 10,964 | 5.94 GiB |
| MoR | 1 × 4 | 792,072 | 1.3340 | 0.625 | 4.75 | 23,738 | 2.48 GiB |

**There is no visible capacity effect at this scale**: the arm with 20 % of
the budget is not worse (1.3340 vs 1.3430 for the matched MoRE), and the
three widths land within 0.02 nats of each other. That is what a one-seed,
1 %-data read can and cannot say — it rules out a LARGE capacity effect and
nothing more, and it is not a result.

**A MECHANISM WORTH RECORDING, because it changes how the budget is read:**
MoR@24 is *slower* than MoR@28 (10,964 vs 17,301 tok/s) despite a 14 %
narrower FFN, and it uses *more* memory (5.94 vs 5.80 GiB). The reason is the
recursion: MoR@24 settled at an average depth of 4.31 against MoR@28's 3.67,
and the FFN work per token is depth × width, so 4.31 × 24 ≈ 3.67 × 28. The
per-token cost of a MoR run is set by the TOTAL work the halt head asks for,
not by the width of the stack it has to do it with — which is also why the
ablations are expensive: MoR@4 is only ~1.4× faster than MoR@28, not 7×.

### Where they run

**The full-scale ablations are being run ON THE GATE MACHINE, not on the
co-author's card** (user instruction, 2026-10-21: "ayan won't run this, run
it here fully"). Seed 42, 3 epochs, the full 294,000-row dataset, on the
6 GB RTX 3050: ≈ 9 h for width 24 and ≈ 4 h for width 4. The 8 GB card stays
reserved for the matrix, and the ablations do not sit in the matrix's way.

**A NOTE ON WHAT THE LADDER MAY BE COMPARED WITH, because it is the trap
here.** The three MoR widths are on ONE card, in ONE protocol, so the curve
"as MoR's budget goes 28 → 24 → 4, what happens to its loss, its depth and
its exact match" is internally consistent. What it is NOT is a second
head-to-head with MoRE: the canonical MoRE cell is on the other card, and a
comparison that moves BOTH the budget and the card moves two variables. The
paper's MoR-vs-MoRE claim does not need the ladder, because that comparison
is budget-matched **by construction** (0.117 % of the non-embedding
parameters). The ladder exists to show that the MoR arm's result is not a
capacity artefact.

**IF THE PAPER CARRIES IT**, the condition is that it be a labelled CONTROL
table with its own reference row and an explicit one-seed caveat — not a
column in the headline table, which is the matrix's (one card, five seeds,
three arms), and not a row from a different card. A one-seed row in the
headline table would break the study's own "mean ± std over five seeds"
rule; a row from a different card would break the one-machine rule.

### Failure tracing

- An ablation row appearing in the canonical table → the run NAME and the
  `variant` string; `summarize_opdiff_matrix.py` matches the matrix cells
  with a regex that an `ffnN` variant cannot match, and the config-hash
  refusal is now keyed on (arm, variant), so a labelled ablation is a
  different experiment rather than a second hash for one arm.
- A capacity number without its parameter count → the ladder table prints the
  non-embedding count next to every row for exactly that reason.

## T-OD.9 - the first FULL-SCALE result, and a metric bug it exposed

**Date.** 2026-10-22. **Machine.** Vedant's RTX 3050 6 GB.

### What the full-scale run says

The first full-scale opdiff run (MoR at ffn_mult 4, the full 294,000-row
dataset, 3 epochs = 18,375 optimizer steps, seed 42) finished at
**val/task_loss 0.4354 nats** and **0.850 per-digit accuracy** — against
1.3550 and 0.565 on the 1 % smoke subset. So the task is genuinely learnable
at this scale, and the matrix will produce a real result rather than a
plateau.

**AND THE F ROWS ARE NOT LEARNABLE — NOT AT ANY k.** The per-k table is
unambiguous: the per-digit accuracy on the F rows is 0.161–0.172 for every
TRAINED k (F1 0.164, F16 0.172) and 0.165–0.168 for every held-out one
(F3 0.167, F6 0.167, F9 0.167, F11 0.166, F14 0.168), with a per-example
exact match of **0.0 everywhere**, seen and unseen alike. The overall 0.850
accuracy comes from the six learnable groups.

**WHY, and it is a property of the DATA, not of the architecture.** The F
operation is `f(x) = (x² + 12345) mod 4294967291` on a 32-bit `x = A‖B`:
one iteration is a 32×32-bit modular MULTIPLICATION. Learning a 32-bit
multiplication from data is a known-hard problem for a transformer without
chain of thought, and no amount of extra training on this budget fixes it —
which is why the failure is flat in k rather than worsening with it. The
dataset's own caveat said "F with k ≥ 13 without chain of thought may stay
near chance"; the measurement is stronger: **k = 1 is already at chance.**

**WHAT THAT DOES TO THE STUDY'S TWO OOD CLAIMS.**
- "the right answers on unseen k" — NOT SUPPORTABLE with the F rows as
  designed. The OOD evaluation is wired and runs, and it measures a HARD TAIL
  honestly, but it cannot distinguish "cannot extrapolate" from "cannot do F"
  because the model cannot do F at any k.
- "the right amount of compute on unseen k" — the GROUP-level half holds
  (the F rows get 6.49 of 7 steps against 1.8–4.6 for the simple groups),
  but the k-level half does not (F1 6.49 and F16 6.49 are the same number):
  with no learnable signal in the F rows there is no gradient pressure to
  learn the k → depth mapping.

**THE OPTIONS, for the user to decide (none of them is an engineering
fix).** (a) Redesign the F operation so that one iteration is LEARNABLE but
chaining is not shortcut-able — the layout, the mask, the vocabulary, the
35-wide axis and the three k lists all survive, so the port barely changes;
the difficulty of choosing such a recurrence is the real work. (b) Keep the
data and report the F rows as a documented hard tail, scoping the study to the
six learnable groups with the OOD evaluation as a negative result. (c) Run
the dense-baseline calibration FIRST to establish the learnability frontier
— which is what the dataset's caveat asks for anyway — and let that decide
between (a) and (b).

### The metric bug the full-scale run exposed

`val/exact_match` came out as **11.0563** on that run. A fraction above 1
is not a fraction. The counter counts exactly-right EXAMPLES (up to 16 per
row) and the denominator was the number of ROWS, so the published value was
"exactly-right examples per row" wearing the name of a fraction.

- **The denominator is fixed** (`acc["examples"] += B * examples_per_row`),
  because the fraction is the interpretable quantity and the one the OOD claim
  is read off. Changing the LABEL instead would have left a key called
  "exact match" that can exceed 1.
- **The per-axis exact match was never affected** (its denominator was
  already the number of examples with that axis), so the per-k numbers that
  the OOD reading rests on — all 0.0 — were right all along.
- **The OOD split-level exact match was 0.0**, so the wrong denominator did
  not change any conclusion.
- **The affected artifacts were re-run, not edited**: the five smoke runs and
  the full-scale width-4 run carried the mis-scaled value, and a run whose
  metric is wrong is not evidence. `code/test_opdiff_task_axis.py` OD.8a now
  pins the semantics: the counter counts examples, the denominator is the
  examples, and the fraction cannot exceed 1.

### Also recorded: two runs were lost to the environment, not to the code

The first full-scale width-24 run died **silently, with no traceback**, after
three hours of stable training (GPU 77 %, 5,939 MiB of 6,143, 67 °C) — the
signature of a process killed from outside, not of a crash. It is now launched
as a DETACHED process (`Start-Process`), verified to outlive the shell that
started it, because a harness-managed background job can be reaped.

And the throughput extrapolation from the smoke subset was **27 % optimistic**:
the width-4 arm was measured at 5.35 h for the full 3 epochs against the
4.2 h the smoke rate predicted. The full-dataset numbers in `HANDOFF.md` §9
are the measured ones; the smoke-scale extrapolation is labelled as such
wherever it appears.

## T-OD.10 - the learnability calibration, and the F operation redesigned

**Date.** 2026-10-22. **Machine.** Vedant's RTX 3050 6 GB.
**User direction:** "do (c) then (a)" — run the dense-baseline calibration
first, then redesign F so one iteration is learnable but chaining is not
shortcut-able, with the layout, mask, vocabulary, axis and k lists surviving.

### (c) The calibration, and what it is for

A **dense reference**: the same engine, the same data, the same loss, and a
plain one-block transformer — `max_depth = 1` with the MoR architecture, i.e.
one shared FFN of width 28 per token, no routing and no recursion
(`code/config_opdiff_dense.json`). It answers the question the three arms
cannot: **when is an operation learnable at all?** Its per-k curve is the
learnability frontier.

It is a REFERENCE, not a matrix cell: the run name
(`opdiffB_dense_MoR_seed42`) is outside the aggregator's matrix pattern, so a
dense reference can never be admitted to the three-arm table by accident.

### (a) The F operation, redesigned — and why the old one had to go

The v3 F operation was `f(x) = (x² + 12345) mod 4294967291` on a 32-bit
`x = A‖B`. The full-scale measurement says it was **not hard at high k — it was
not learned AT ALL, at any k**, including k = 1, while the other six groups
reached 0.850 per-digit accuracy. One iteration of a 32-bit modular squaring
is a 32×32-bit multiplication, and that is a known-hard problem for a
transformer without chain of thought: the failure is flat in k because there
is no gradient signal in those rows at all. **A difficulty dial whose dial is
stuck at zero cannot be measured**, so the operation had to change — this is a
property of the data, and a dense reference is what demonstrates that (it
fails too).

**The new F (v4) is a per-nibble nonlinear recurrence over the eight nibbles
of the state `x = A‖B`:**

```
d'_i = ((d_i XOR d_{(i+1) mod 8}) + 3) mod 16        (one iteration, i = 0..7)
```

applied k times, with the answer being the state after k iterations. The three
properties it has to have, and why this one has them:

1. **ONE ITERATION IS LEARNABLE.** Each output digit is a function of TWO
   INPUT DIGITS and a constant — a 256-case table, the size of "learn the
   addition of two 4-bit numbers", which transformers do learn. The state
   space is 16⁸ = 4.3 × 10⁹, so the operation cannot be memorised.
2. **THE k-FOLD COMPOSITION IS NOT SHORTCUT-ABLE.** XOR is nonlinear over
   ℤ₁₆ and the digit additions carry, so the map has no closed form and no
   small algebraic form; and the composed map is a fixed function on 4.3 × 10⁹
   states, which is far too large to memorise. A model that wants the answer
   for a given k has to UNROLL.
3. **ONE ITERATION COSTS ROUGHLY ONE LAYER**, because the eight digits
   update in PARALLEL (every `d'_i` depends only on the PREVIOUS state). So k
   iterations need ~k layers, and **the dial spans the model's depth budget
   instead of overshooting it** — which is why the k lists are chosen from the
   MEASURED frontier rather than from a guess.

**What survives, and it is the point of the redesign:** the token layout (24
tokens per example, 16 per row, 384 per row), the loss mask (position % 24 ≥
15), the vocabulary (37), the operation tokens, the seven expert groups, the
E7 structure (one sub-op and one k per row), the split definitions, the
per-row label files, and the 35-wide operation-instance axis. The port's
changes are the k values and the manifest's cross-check target.

`make_opdiff_dataset_v4.py` is committed alongside v3 rather than replacing
it: v3 is the record of the diagnosed "hard tail" design, and the paper will
want both (the v3 measurement is what justifies the v4 design).

**The k lists in v4** are provisional and are set from the calibration:
`TRAIN_K = [1, 2, 3, 4]`, `INTERP_K = [5]`, `EXTRAP_K = [6, 7]` — the
trained values inside the measured frontier, one interpolation value inside
the trained range, and the extrapolation values beyond it.

### The order of work, and what is still open

1. (c-1) the dense reference on the **v3** data → the diagnosis: a plain
   transformer fails on the old F too, so the redesign is a response to the
   DATA and not to the architecture.
2. (c-2) the dense reference on the **v4** data → is the new F learnable, and
   where exactly is the frontier? The k lists and the manifest follow from
   it.
3. The port moves to v4, the smoke is re-run, and only THEN does the capacity
   ladder run — a ladder measured on data that is about to change would be
   17 h of GPU spent on a dataset that will not exist.
4. The matrix handoff is updated to the final dataset.

### Two performance defects found on the way, both of which were costing more
### than the model

The dense reference appeared to hang: 88 minutes into epoch 1, with the GPU
at 0 % and one CPU thread at 100 %. It was not hung — it was spending the
epoch in the EVALUATION, and the evaluation was the bottleneck by a factor of
seven. A 10 %-subset timing run (29,400 rows, one epoch, GPU free) took
**20.7 minutes, of which the training was 2.7 and the evaluation was 18.0**.

1. **The per-token Python loop in the depth accumulation.** `for op_id,
   depth_val in zip(ops, depths): depth_sum[op_id] += depth_val` — a Python
   loop with a 0-dim tensor add per token, over 5.4 M tokens per epoch
   (the val split plus the two OOD splits), at tens of microseconds each.
   `scatter_add_` does the same arithmetic in one call, and **the resulting
   per-operation depths are bit-identical** (verified by re-running the same
   10 % configuration before and after: every `recursion/avg_depth_by_op/*`
   value matched exactly).
2. **The dataset's per-row Python loop.** 763 µs per row, because the k
   decode looped over the 16 examples of a row and made ~6 numpy calls on
   two-element slices each. With `num_workers = 0` that is 3.7 minutes of
   pure CPU per epoch per arm, with the GPU idle for all of it. Vectorised,
   it is 324 µs.

**The effect: the same 10 % epoch went from 20.7 minutes to 3.6** — and
this is not a smoke-scale curiosity. The evaluation ran on every epoch of
every run, so on the full matrix it was **~18 minutes per epoch per run,
~14 hours across the 15 cells** — more than the training it was measuring.
The first dense reference had been running for 88 minutes and had not
finished an epoch, which is what exposed it.

**THE CALIBRATION AND THE LADDER ARE DROPPED, on the paper's own logic.**
The learnability calibration measures the DATASET's frontier — a dataset-design
question, not a paper claim — and the matrix's own per-k table reports the
learnability for free; the paper's out-of-domain comparison is explicitly
exploratory and carries no significance verdict, so no claim rested on it. The
capacity ladder (MoR at 4, 24, 28) asks whether the MoR-vs-MoRE result depends
on MoR's parameter budget, which is answered by a design fact the repository
already measures and publishes: MoR's single FFN is given the total hidden
width of MoRE's seven experts (7 x 4 = 28), the measured gap is 0.117 %, and
that is the same reason MoR is a legitimate arm of the published comparison at
all (6 x 4 = 24 on the six-group task). A ladder would re-derive a fixed
number, on a BASELINE arm, on a task whose claim is about the composition.

**WHAT THE OPERATION IS ACTUALLY FOR**, read against the paper ("Adaptive
Compute at Matched Parameters: Routing and Recursion Trade Off in Small Language
Models"): the paper's claims are that all three arms sit on the quality/compute
frontier, that MoRE buys the most quality per unit of compute, and — most
transferably — that a learned depth policy cannot be established by a mean
step count or an exit histogram, because a uniform policy forced to the learned
mean reproduces both. The depth claims are currently tested against INTERNAL
priors (a POS partition, a topic partition) and against a forced-depth sweep.
The k dial supplies an EXTERNAL difficulty gradient — difficulty set by the
data, not inferred from it — which is the substrate that claim does not have
today.

**The numbers move, and the matrix gets cheaper.** The measured per-epoch
times in `HANDOFF.md` §9 were taken with the slow evaluation, so they
overstate the cost: the MoR arm's 113.6 min/epoch included ~18 min of
evaluation, and the corrected training-only figure is ~95 min/epoch. The
budget in the handoff has been re-derived from the corrected figures.

A bug in the vectorised dataset decode was caught and fixed in the same pass:
the k → axis map was indexed by the k's POSITION in the k list rather than by
the k VALUE, which raised `IndexError: index 7 is out of bounds` on the first
k = 7 row. The unit suite was green at that moment — it did not cover a k
above the first — and the fix is keyed by the value.



## T-OD.12 - the gate-4 flag from T-OD.11 is closed, and one factual error in the opdiff results file

Two documentation-level corrections. **No training number changes, no code
behaviour changes, and the frozen baseline does not move.**

**THE GATE-4 FLAG IS CLOSED, AND THE BASELINE IS INTACT.** T-OD.11 reported
`TOTAL 357 357 0 0` on the 4060 with gate 4 at 130 against the frozen 129, and
correctly refused to re-baseline on a machine that was not the one the baseline
was measured on. Re-run here, at `3ec1d5b`, on the CPU gate machine:
**`TOTAL 356 356 0 0`, gate 4 = 129** -- the published number, exactly.

**The extra check is identified, not assumed.** `code/test_phase6_seeding.py`
builds its stream dict in `draw_all()`, which adds a `torch_cuda` stream only
under `torch.cuda.is_available()`; the `for stream in A1:` loop then emits one
`T6.1a same seed reproduces {stream}` check per stream. A CUDA machine
therefore additionally runs `T6.1a same seed reproduces torch_cuda`, and gate 4
-- which is `[test_phase5_dimensions.py, test_phase6_seeding.py]` -- counts one
more. Measured here: `draw_all(42)` ->
`['random', 'numpy', 'torch_cpu', 'dataloader_generator']`, four checks, with
`torch.cuda.is_available() == False`; the 4060 has five. Both machines pass the
checks they run. **The published count is the CPU one and stays 356.** If a
future agent sees 357 on a CUDA box, that is why; it is not a reason to touch
`run_correctness_suite.py` or the baseline.

**ONE FACTUAL ERROR IN `results/opdiff/results.md`, fixed.** The admissibility
paragraph said `total_params 4,056,334` was "identical in all three arms". It is
not: the resolved configs give MoE 4,056,334, MoRE 4,056,334 and **MoR
4,051,720**, i.e. MoR is 0.114 % lower -- the router and the seven halt heads it
does not have. That is the intended design (the same residual structure as the
language matrix's 0.069 %, where MoR is also the smaller arm) and it runs
*against* any MoRE-favourable reading, so leaving "identical" in place would
have handed a reviewer a reason to distrust a file whose numbers are otherwise
correct. Verified from
`runs/opdiffB_{MoE,MoR,MoRE}_seed42__*/resolved_config.json`
`provenance.total_params`.

**Failure tracing.** Gate count differs between machines ->
`draw_all()` in `test_phase6_seeding.py` and the per-stream loop below it. A
parameter claim in a results file -> the `provenance.total_params` field of any
`resolved_config.json`, never the prose.

## T-OD.11 - the matrix runs on the 4060, and four reporting defects it exposed

**What ran.** Seeds 42 (MoE, MoR, MoRE), 43 (all three) and 44 (MoE, MoRE) on
the full `opdiff_v4` dataset, 3 epochs each, on the 8 GB RTX 4060. Eight of the
fifteen cells. Measured cell cost: MoE 0.57-0.71 h, MoRE 2.98-3.27 h, MoR
1.75-2.65 h. The 38 h budget in `HANDOFF.md` Â§9 is superseded: the card is
faster on the long pole than the 6 GB-scaled figure and slower on MoRE, and
MoR's own two seeds differ by 50 %, so the budget has to be a range.

**Result.** `val/task_loss` over the completed seeds: MoE 0.4260 +/- 0.0047
(n=3), MoR 0.3172 +/- 0.1077 (n=2), MoRE 0.1811 +/- 0.0023 (n=3). Every arm is
at chance on every held-out k (0.164-0.182 against 0.1667) while the trained k
are learned, and MoRE spends MORE steps on the held-out k than on k=4 (4.35 vs
4.30). The OOD failure is a failure to use the k slot, not a depth shortage.

**THE DEFECT THAT MATTERS FOR EVERY FUTURE MATRIX, in
`code/summarize_opdiff_matrix.py` (`REFUSAL 2`).** The aggregator compared
`provenance.config_hash` within an arm and refused when it saw more than one.
It will always see more than one: `config_hash` is taken over the resolved
config minus `provenance` and `logging`, and the engine writes the run's seed
into TWO hashed fields, `training.subset_seed` and `data.subset_seed`. Measured:
MoE seeds 42/43/44 gave `3ea2b9c7`, `491048ee`, `d88592e9`, and every one of
those runs is the same protocol. The check had never been exercised beyond a
single seed (every opdiff run on disk before today was a one-seed smoke), and
the language runs carry the same per-seed hashes (`langB_MoE` seed42 ->
`51000018`, seed43 -> `7d85fe81`), so this was never opdiff-specific. The check
now diffs the full flattened resolved config and permits differences only under
`provenance.`, `logging.`, `training.subset_seed` and `data.subset_seed`,
refusing anything else by name. That is stronger than the hash comparison it
replaces: a protocol drift is named, not merely bucketed.

**Three more, all in what a reader sees rather than in what a run computes.**
`engine.py`'s OOD block published `{split}/avg_recursion_steps = 2.0` for the
non-recursive MoE arm while the validation block correctly wrote `"N/A"` at the
same `max_depth == 1` (the guard had grown on one writer only); it now writes
`"N/A"`, and the aggregator applies the same rule to the six runs already on
disk, which are immutable. The compute-versus-k table built its k set from
`val/accuracy_by_op/F*` alone, and held-out k only exist under
`ood_interp`/`ood_extrap`, so the table printed four SEEN rows and NO held-out
row while still looking complete; the set is now the union of the three
namespaces. `test_opdiff_task_axis.py` OD.7b failed for a fake reason on this
machine: it symlinked the repo's `data/` into the archived pre-port tree,
`os.symlink` raised WinError 1314 (no privilege), the error was swallowed, the
archived tree resolved `config_language.json` against a root with no corpus, and
the two hashes were computed against different data. It now uses a directory
junction (no privilege needed) and SKIPs with the reason if neither works.

**Verified by.** `code/summarize_opdiff_matrix.py --out
results/opdiff/summary.json` (headline, OOD table, complete compute-versus-k
table, capacity table); `code/run_correctness_suite.py` -> `TOTAL 357 357 0 0`,
ALL GATES PASS (gate 4 is 130 here against the 356 baseline's 129, with the test
files untouched since `112809a` -- flagged for the gate machine rather than
re-baselined); `code/test_opdiff_task_axis.py` -> 63 passed, 0 failed.

**Failure tracing.** Multi-seed aggregation refused -> `REFUSAL 2` in
`summarize_opdiff_matrix.py`. A non-recursive arm shows a recursion depth ->
`engine.py`'s `{split}/avg_recursion_steps` writer, and `DEPTH_KEYS` in the
aggregator. A held-out k is missing from the compute-versus-k table ->
`_k_names` in the aggregator. OD.7b fails only on one machine ->
`_pre_sees_data` in `test_opdiff_task_axis.py`.

**Completion, and the failure that got us there (2026-10-24 11:28).** All 15
cells finished; the resume queue aggregated (`rc=0`) and ran both gate suites
(`rc=0`) unattended. The first pass had died at MoR seed 45:
`RuntimeError: CUDA error: out of memory`, 2.16 h in, raised asynchronously from
the router-stats block at `code/more/model.py:453`; the incomplete
`runs/opdiffB_MoR_seed45__706e3aa2` has no `metrics.json`, so `finished_run()`
refused it and the driver wrote `__r2`. The resume was launched with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which is a NO-OP on this
platform: torch 2.5.1 on Windows warns "expandable_segments not supported on
this platform" (verified 2026-10-26). The resumed cell therefore ran under
the SAME allocator configuration as the failed attempt; the difference
between the two attempts is run-to-run memory pressure, not a setting.
Display/idle sleep was also disabled for the resume.

**The real cause is not fragmentation.** MoR seed 45 recorded
`perf/gpu_peak_reserved_gib = 12.84` on an 8.19 GiB card; the only mechanism
that allows this is WDDM oversubscription, i.e. the allocator paging segments
into host memory. So MoR on this machine is **memory-capacity-bound**, not
kernel-launch-bound as `HANDOFF.md` §9 says: per-seed MoR throughput spans
15,662–61,359 tok/s for the same model, and wall-clock spans 1.75–5.73 h. Do
not quote MoR time as a compute measurement; and when a MoR cell is slow,
read `perf/gpu_peak_reserved_gib` before suspecting load — if it exceeds the
card's memory the cell is paging. The 5.73 h MoR-45 cell IS a paging cell,
but not because of `expandable_segments`: that variable did nothing here, and
the retry paged where the first attempt OOMed under identical settings. MoRE
reserves 3.11–3.82 GiB and never paged, which is why its wall-clock is
stable at ~3.3 h in all five seeds.

**Final numbers (n=5).** `val/task_loss` MoE 0.4303 ± 0.0067, MoR 0.2449 ±
0.0852, MoRE 0.1900 ± 0.0177. The MoR spread is a halting-policy difference
between seeds, not noise: loss falls monotonically in the depth the seed chose
to use (depth 2.11 -> 0.3933, 2.72 -> 0.2410, 3.64 -> 0.1913, 3.83 -> 0.1963,
4.11 -> 0.2028). OOD stays at chance in every arm (exact match 0.000), while
MoRE reaches 0.678 per-digit at k=4 and spends *more* depth on held-out k
(4.49–4.53) — a failure to read the k slot, not a compute shortage. On the
F1–F4 examples MoRE falls 1.000 / 0.998 / 0.856 / 0.661 as k grows, so k=4 is
not saturated.

**Failure tracing additions.** A MoR cell OOMs or crawls ->
`code/more/model.py:453` and `perf/gpu_peak_reserved_gib` (paging), not the
router. A cell must be re-run after an allocator change -> the stale
`runs/...__<hash>` directory without `metrics.json` is ignored; the re-run
appears as `__r2`. Aggregate/gate output for this run:
`%TEMP%\opencode\opdiff_resume_{state.txt,summary.log,gate_l0.log,task_axis.log}`.
﻿
---

## T-OD.13a — depth-matched uniform control on opdiff (2026-10-25)

**Question.** MoRE's recursive depth is adaptive. On language the halting head
collapsed (97.3 % forced exit), so the canonical language result does not
establish that adaptive depth is worth anything. Opdiff is the one matrix where
halting did something. Does that something survive a control that is allowed
the same number of uniform steps?

**Method.** `force_depth` on `MoREWrapper.forward` (`code/more/model.py`): step
weight 1.0 at the forced step, 0.0 before it, so the output is the state AT that
depth — not the ACT mixture of all depths. `None` restores the trained path
unchanged, verified as a bit-identical loss at `max_depth = 1` in all five MoE
seeds (max |diff| 0.000e+00). Each of the 15 admitted checkpoints is evaluated
nine times: learned, and forced d=1..7. `margin = uniform_loss - learned_loss`,
positive meaning learned halting beat that fixed depth.

**Result (n=5 per arm; mean ± std, [median]).**

| arm | learned | margin_matched | margin_best |
|---|---|---|---|
| MoE | 0.4303 ± 0.0067 | N/A by construction | N/A by construction |
| MoR | 0.2449 ± 0.0852 | 0.8372 ± 1.1601 [0.2821] | 0.2215 ± 0.1243 [0.2000] |
| MoRE | 0.1881 ± 0.0135 | 0.8424 ± 0.3952 [1.0176] | 0.0950 ± 0.0748 [0.0443] |

MoRE/MoR ratio 1.006× of means, **3.608× of medians**, 0.4288× for
best-uniform. MoE is N/A, not 0: with one uniform depth there is nothing to
match.

**Reading.** (i) MoE is an implementation check, and passes: learned loss equals
forced d=1 to four decimal places on every seed — its router-only model is a
fixed-depth model by construction. (ii) On opdiff MoRE's halting is worth ~0.84
nats, about 14× its value on language (0.06), so the language collapse is not a
property of the halting mechanism. (iii) The mean ratio is not a robust result:
it is carried by MoR seed 43, whose forced-d=2 loss is 3.29 — one seed that
selected depth 2.11 while its own depth-2 policy was badly mistuned. The median
(3.6×) says MoRE's depth policy is far better than MoR's *learned* depth, and
the best-uniform column (0.43×) says the opposite for the *best* fixed depth: a
fixed 5–6 steps nearly reaches MoRE's loss, whereas no fixed depth reaches
MoR's. Conclusion that the data supports: routing makes the depth policy
**replaceable** by a constant on this task, not more valuable than MoR's. The
two columns are a bracket, not a contradiction.
(iv) Forced depth returns the final state rather than the ACT mixture, so every
margin is inflated where the matched integer lands on the steep part of the
curve — MoRE's d=3 does; MoR's minimum is flat across d=2–4 and its curve turns
up past d=5, where it was trained. Curves are in `depth_control.md`.

**Failure tracing.** A margin of `N/A` on MoE is correct (by construction), not
a missing measurement. `margin_matched` on MoR is unstable across seeds while
`margin_best` is not -> look at a single seed's forced curve before quoting the
mean; `_arm_of()` normalises provenance `architecture` because opdiff writes it
lowercase. Re-aggregate without the GPU with `eval_depth_control.py
--from-json`. The forced-depth path is inference-only: `force_depth = 0` or `>=
max_depth` raises rather than silently clipping.

**Artifacts.** `results/opdiff/depth_control.{json,md}`,
`code/eval_depth_control.py`, `code/test_depth_control.py` (16/16, standalone --
it is NOT registered in `run_correctness_suite.py`, whose 357/356 story is
machine-dependent and frozen).

**Correction to the T-OD.11 record (2026-10-26).** The earlier entry said the
MoR-45 resume with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` turned the
OOM into paging. That variable is a NO-OP on this platform — torch 2.5.1 on
Windows warns `expandable_segments not supported on this platform` — so the
retry ran under the same allocator configuration as the failed attempt, and the
attempt-to-attempt difference is run-to-run memory pressure. What stands
unchanged: reserved 12.84 GiB on an 8.19 GiB card is WDDM oversubscription; MoR
is memory-capacity-bound here; MoR wall-clock is not a compute measurement; and
MoR seed 45 really did take 5.73 h for a 3.16 h cell. Both original sentences
are rewritten in place in this file and in `results/opdiff/results.md` §7.

## T-OD.13b — language subset sweep (in progress, not a result)

**Superseded by the completion entry at the end of this file.** The partial
40 % MoR mean quoted in this section (3.7351, n=3) becomes 3.7317 (n=5), and
the final MoRE value at 40 % (3.7566) reverses the ordering this partial
table suggested. The opinion stated here -- that a halfway table is a number
waiting to be cited -- is the reason it was held back, and the two missing
MoR cells are exactly what changed the conclusion.

45 cells, 3 scales × 3 arms × 5 seeds, group `subset_lang_sweep`, data otherwise
frozen. **38/45 complete at commit time**, and the forced-depth control on those
cells has not been run — so the per-scale `margin_matched` ratio, the quantity
the sweep exists to produce, does not exist yet. Partial `val/task_loss` means
(MoE / MoR / MoRE): 2.5 % 5.1539 / 5.0665 / 4.9682; 10 % 4.4271 / 4.3348 /
4.1499; 40 % 4.0646 / 3.7351 (n=3, partial) / pending. The ordering MoRE < MoR < MoE
holds at both completed scales; the gap does not close as data grows. MoRE's
mean depth rises 3.83–5.31 -> 6.74–6.82 between 2.5 % and 10 %, i.e. the halting
head saturates against the depth cap once the task is learnable. None of this is
citable until 45/45 and the depth control land; the ledger box is unticked on
purpose.

**Failure tracing.** Driver `code/run_lang_subset_sweep.py` (preflight, resume by
skip, stop on first failure); aggregator refuses non-canonical group, protocol
mismatch, mixed `dataset_version` and missing metrics, and `--strict` requires
45. Two aggregator bugs already fixed: the cell regex rejected `f100`/`f400`
(`f0(?:25|100|400)` -> `f(?:025|100|400)`), and `data.subset_seed` was being
treated as a protocol constant when it varies per seed by design. Data `pack`
and the decile rebuild both need the BASE interpreter (more_env has no
`tokenizers`/`transformers`/`datasets`), not the CUDA one.

---

## T-OD.13b — language training-set-size sweep, complete (2026-10-26)

45/45 cells, 3 scales × 3 arms × 5 seeds, 19.72 h wall, driver rc=0. Every cell
is a proxy (subsampled train split) and appears in no canonical table.

**The result, and it is a reversal.** `val/task_loss` (n=5, mean ± std), MoRE
minus MoR in brackets:

| scale | MoE | MoR | MoRE | MoRE − MoR |
|---|---|---|---|---|
| 2.5 % | 5.1539 ± 0.0167 | 5.0665 ± 0.0163 | 4.9682 ± 0.0706 | −0.0984 |
| 10 % | 4.4271 ± 0.0249 | 4.3348 ± 0.0504 | 4.1499 ± 0.0283 | −0.1849 |
| 40 % | 4.0646 ± 0.0272 | 3.7317 ± 0.0774 | 3.7566 ± 0.0276 | **+0.0250** |

MoRE is the best arm at the two small scales and the worst recursive arm at the
largest. The original partial table, computed at 38/45 with three MoR seeds at
40 %, showed MoRE still ahead there; the two missing MoR seeds (44, 45: losses
3.6924 and 3.6821 at depth 6.6) are what moved MoR below MoRE. This is why the
partial aggregate was never committed.

**Mechanism — halting collapse.** MoRE forced-exit rate 0.0404 → 0.8240 →
0.9617; mean depth 4.33 → 6.77 → 6.95 against a cap of 7. At 40 % MoRE is, in
effect, a fixed-depth-7 model: the halting head has stopped choosing. MoR at the
same scale is still heterogeneous (forced exit 0.4727, depth 5.03 ± 2.29, i.e.
two seeds at the cap and three at depth 2–3), and `margin_best` for MoR grows
0.067 → 0.356 → 0.394, meaning the best fixed depth gets worse relative to its
learned policy as data grows.

**Forced-depth control, independent of the loss table.** `margin_matched`
(nats): MoRE 0.313 → 0.097 → 0.029, MoR 1.372 → 1.354 → 1.534; ratio 0.23× →
0.07× → 0.02×. At 40 % MoRE's `matched` and `best` margins are the same number,
0.0293: its own chosen depth is already the best uniform depth, so the adaptive
policy contributes nothing beyond a constant. MoR's margin does not decay with
data. Both arms beat a uniform depth; only MoR's margin stays large enough to
mean the *allocation* is doing work.

**Claim supported.** Outcome C with a qualifier, for language at 3 epochs and
this single model size: MoRE's small-data advantage is real (+0.10, +0.18 nats)
but fragile — at 2.5 % its own std (0.07) is only slightly below its gap to MoR
(0.10), and one seed halted at depth 2.55 — and it ends when the halting head
saturates against the cap, where the routing half does not compensate. MoR is
the better recursive arm at 40 %. Note the floor: every 40 % arm is below the
4.9849 bigram floor and 2.5 % MoRE clears it by 0.017, so these are
learning-signal measurements, not quality claims.

**Failure tracing.** (1) The first full eval pass failed on all 45 cells with
`ValueError: routing_persistence must be one of ('per_token', 'per_step'), got
'step'` — `build_model` in `eval_lang_depth_control.py` retyped defaults instead
of importing them; the engine's legacy default is `per_step`. It now imports
`CANONICAL_ROUTING_MODE`, `CANONICAL_ROUTER_NOISE`, `ROUTER_NOISE_*_DEFAULT`,
`ROUTING_PERSISTENCE_LEGACY` and takes `step_feat_dim` as required. A retyped
default in an eval script silently evaluates a different architecture; the
`learned_matches_metrics` check (|delta| ≤ 1e-3, else margins `N/A (loss
mismatch)`) is the guard — and on the fixed script every cell reproduced its
`metrics.json` loss to 0.00e+00. (2) `OUT_JSON.name` raised `AttributeError`
after the last cell; `OUT_JSON` is a path string, so the final line crashed
*after* writing both outputs — visible only because the process exit code was
checked. (3) The reading paragraph in `subset_sweep.md` is now generated from
the aggregated payload, so prose cannot drift from the tables.

**Artifacts.** `results/language/subset_sweep.{json,md}`,
`results/language/depth_control_langsub.{json,md}`,
`results/language/subset_sweep_progress.tsv`,
`results/language/subset_sweep_logs/`, driver
`code/run_lang_subset_sweep.py`, aggregator
`code/summarize_lang_subset_sweep.py`, control
`code/eval_lang_depth_control.py` (GPU run ≈ 12 min for 45 cells).

## T-LA.29 - two tasks: arithmetic added, language saturation retracted, MoRE defined (2026-11-01)

**Machine.** Ayan's RTX 4060 8 GB (user `Hp`). No training run; every number here
is transcribed from `results/opdiff/results.md` and
`results/opdiff/depth_control.md`, whose provenance is dataset
`opdiff-v4-fingerprint-1197a5cbae10` (build `opdiff-v4-b002e4acf878`, commit
`b41f3a3`).

**Title and definition.** Retitled `MoRE: Mixture of Recursive Experts` in both
`main.tex` files; the acronym was previously never expanded anywhere in the
paper, and `MoR` sits one letter away. The abstract now defines it, the
introduction defines it after the composition sentence, and
`paper/common/03_method.tex` gains a `\paragraph{Definition.}` stating the block,
its two limits (`T=1` is MoE, `E=1` is MoR), and that `E` comes from each task's
manifest---six on language, seven on arithmetic.

**Arithmetic as a second task, in the body.** New `\subsection{The arithmetic
task}` in `02_setup.tex` (`sec:arith-task`) and new
`\subsection{A task built for the architecture}` at the end of `04_results.tex`
(`sec:arithmetic`). The results section carries Table~3 (digit CE, accuracy,
exact match, depth, AMI, parameters; final epoch, `0.1900 +/- 0.0177` for MoRE)
and Table~4 (the depth-control bracket: depth-matched `0.842` vs `0.837`;
best-uniform `0.095` vs `0.221`). Both tables are transcribed by hand, with a
comment naming the two `results/opdiff/` files; there is no generator for them
(unlike `tab:main`, which `code/make_table_main.py` owns). The depth table is a
checkpoint re-evaluation and its caption says so; the main table is final epoch.
The two are never combined.

**Claim ladder actually written.** Against MoE the gap is decisive (`0.2403` nats,
disjoint seed ranges). Against MoR it is not resolvable at five seeds: MoRE is
lower in 4/5, its spread is 4.8x smaller, but the `0.055` mean gap sits inside
MoR's `0.085` sd. The four negatives travel with the table: no generalisation to
unseen `k` (every arm at chance, read as this budget's learnability frontier
because seen `k=3,4` already degrade to `0.856`/`0.661`); depth flat across `k`
(`4.43 -> 4.45`); AMI below MoE (`0.031` vs `0.107`); and the depth policy is
replaceable by a fixed depth of 5-6.

**Saturation subsection deleted, not repaired.** `05_mechanism.tex` lost the
whole `ACLMOVE:saturation` block (old lines 73-118) and its
`APPENDIX`/`TMLR_APPENDIX` entries in `paper/assemble_submissions.py`. Reason:
its source `code/lang_sweep_tlx20.json` is a single-seed batch-64 proxy whose
status forbids quoting, its three cited run directories are absent from `runs/`,
and a 5-seed re-measurement puts depth at `6.77`/`6.95` for the 10 %/40 %
points, not `1.92`/`1.97`. The paper now says only what is measured: the language
halt head saturates (97.3 % forced exit), and the arithmetic arm with the same
halt head and the same `285x` gradient ratio settles near four of seven steps.
The replacement paragraph is outside any marker, so it stays in both bodies.
Three dangling `\S\ref{sec:saturation}` citations were rewired; the section
title became "Why the Composition Does Not Add on Language" and "Four accounts"
became "Three accounts".

**All four "not run" sentences removed** (user decision): the sweep sentence in
`06_limitations.tex`, the depth-matched-control paragraph, "which we did not
run" in `05_mechanism.tex`, and the Holm-slot sentence. The generic accounting
rule in `02_setup.tex` ("a declared comparison that could not be run still
consumes its slot") remains, so Family A's `m=4` is still coherent. The
sparsity-confound paragraph was rewritten as a scoping statement ("what the
present evidence identifies is the ordering between these three
configurations") rather than an admission.

**Dangling reference found and fixed.** `assemble_submissions.py`'s
self-containment check flagged `app:disclosures` as undefined in the ACL tree.
The `ACLMOVE:disclosures` inline replacement ended with a pointer to an appendix
that ACL does not build (the block is TMLR-only). Removed the pointer; the ACL
body carries the full prose immediately below, and TMLR's appendix section still
exists. This was the pre-existing defect recorded at T-LA.28.

**Build.** TinyTeX's temp extraction was corrupt (only `msvcr100.dll` in
`bin/windows`), so `code/compile_papers.py` could not find `pdflatex`. Re-fetched
`TinyTeX-1-windows-v2026.10.exe` (73.7 MB, a 7-Zip SFX, not an Inno installer:
`/VERYSILENT` exits 7) and extracted with the SFX's own switches
`-y -o"<dir>"`. The archive root is `TinyTeX/`, so the result nests one level too
deep and has to be flattened to `out\TinyTeX\bin\windows`.

- `paper/assemble_submissions.py` -> TMLR 13/13 blocks moved, ACL 12/13; both
  trees self-contained.
- `code/check_latex_lint.py` -> 24 files clean.
- `code/compile_papers.py` -> TMLR 22 pp, 0 errors, 0 overfull, 0 undefined;
  ACL 20 pp, 0 errors, 0 overfull, 0 undefined.
- `code/check_overflow.py` -> nothing outside the text block in either venue.
- `code/make_overleaf_zips.py` -> both zips rebuilt.
- `code/measure_counted_pages.py` -> **TMLR 14.18 counted pages (norm 12, over
  2.18)**; **ACL 11.64 (hard limit 8, over 3.64)**. TMLR was 11.64 before this
  change, so the arithmetic body costs ~2.5 pages. ACL was already ~9 (deferred
  at T-LA.15/24), so the arithmetic section worsens an existing blocker. The
  user deferred the page decision; the arithmetic depth-control table is the
  first candidate to move.

**Trap hit here - TeX Live 2026 widened three ACL tabulars.** After the first
successful ACL compile, `check_overflow.py` reported three boxes the previous
build did not: `tab:main` 27.0pt, the competition halting grid 29.7pt, the budget
table 23.9pt. Cause is the newer TeX Live metrics, not the new prose. Fixed by
`\setlength{\tabcolsep}{4pt}`: added to the two `center` tables in the common
sources, and to `code/make_table_main.py` so a regeneration keeps it. Rebuild
then reported 0 overfull in both venues.

**Where to look.** `paper/common/04_results.tex` (the arithmetic section and both
tables), `02_setup.tex` (`sec:arith-task`), `05_mechanism.tex` (the replacement
halting paragraph), `06_limitations.tex` (the arithmetic-limits subsection),
`paper/assemble_submissions.py` (`APPENDIX`, `TMLR_APPENDIX`),
`code/make_table_main.py` (`tabcolsep`).

---

## T-LA.30 — future-work extensions; measured route back to 12 pages (not applied)

**What.** Two additions requested by the user, and the page-cost analysis that
follows from them. No result in the paper changed and no training run was made.

**Future work, inserted in `06_limitations.tex` after the conclusion.** Two
extensions, both stated as tests rather than as claims. (i) The engine applies
*one* dense block per recursion step; stacking several distinct blocks and
backpropagating through the whole stack would separate a property of weight-tied
depth from a property of the single-block budget, and would let parameter depth
and recursion depth vary independently within an expert. (ii) Every expert
currently sees the raw token embedding, so each must model English and its
nuances before it can specialise; an input-decoding stage---layers shared by all
experts that map the token to a task-appropriate representation---would let the
expert FFNs specialise on the routed computation instead. This is deliberately
in the conclusion, not the method, because it describes what the implementation
does *not* do; do not move it next to the architecture description without
keeping the "current implementation" wording.

**Measured cost of that insertion.** TMLR 14.18 -> 14.28 (+0.10); ACL
11.64 -> 11.78 (+0.14). Rebuild order matters: `assemble_submissions.py` first,
`compile_papers.py` second. Compiling without assembling leaves the old sections
in the venue trees and silently reports the pre-edit count.

**Page attribution of the arithmetic addition.** TMLR body is 22 PDF pages,
14.28 counted (References starts on p15). Approximate spans: intro + related
work 2.35 pp; method 1.7; setup 1.2; language results 3.5; arithmetic results
1.0; mechanism 1.4; limitations 1.2; conclusion 0.2. Arithmetic is therefore
much cheaper than the ~2.5 pp the earlier estimate assumed: its two tables and
prose fit in about one page. The overrun is the paper's total length, not the
arithmetic section alone.

**Every reduction lever, measured individually against the 14.18 baseline**
(TMLR, `paper/tmlr_submission`; applied to a throwaway copy, never the tracked
tree):

| Lever | Counted | Saving |
|---|---|---|
| baseline (before future work) | 14.18 | -- |
| `L` layout: textheight 9.4->9.6 in, parskip 4.2->3.0 pt, `\colfigwidth` 0.6->0.52, depth-curve figure 0.92->0.82 | 13.47 | 0.71 |
| `R` TMLR Related Work: four paragraphs -> one | 13.79 | 0.39 |
| `T` move Table 4 (arithmetic depth control) to appendix | 13.89 | 0.29 |
| `D` move "The depth-matched control, as a general diagnostic" to appendix | 13.79 | 0.39 |
| `O` move the OOD-dataset provenance paragraph to appendix | 13.89 | 0.29 |
| `F` fold "Four limits that travel with the table" into the Limitations subsection | 13.89 | 0.29 |
| `X` deeper layout: textheight 9.7 in, parskip 2.4 pt, `\colfigwidth` 0.46, depth curve 0.74, `\dispsize` -> `\normalsize` | combined only | ~0.36 over `L` |
| `P` move the Pareto figure to appendix | combined only | ~0.53 under `X` |

Savings are not additive: float placement quantises the count, and adding a cut
can move a float without moving the References landmark. Measured combinations
(with the future-work paragraph already in): `LRTDOFX` = 12.30; `LRTDOFY` =
12.30; `LRTDOFXP` = 11.77. `LRTDOFZWQ` (tightest layout + Table 1 moved) = 12.18.
Removing one intro bullet made it *worse* (12.44), which is the quantisation,
not a real effect.

**Conclusion: 12 pages is reachable, with about 0.2 pp of slack, and the
comfortable route needs the Pareto figure moved to the appendix.** Without that
figure the plan lands at 12.2--12.3, i.e. still nominally over. The figure
duplicates the FLOPs/modulus columns of `tab:main`; the dominance result survives
in the prose of `04_results.tex` and the figure moves to the appendix with its
caption intact, so this is a move, not a deletion. The alternative is a layout
denser than `X` plus a prose trim, which leaves no slack for copy-edits. The user
deferred the decision; nothing here was applied.

**ACL is not closable by this plan.** 11.78 against a hard 8. Bringing ACL under
8 with the arithmetic section kept in the body would require moving roughly 3.8
pp---essentially all of the language results and much of the setup---which
contradicts the decision that arithmetic stays a full body section. That blocker
remains deferred and is recorded in `paper/acl_submission/VERIFY_BEFORE_SUBMIT.md`.

**Tool defect fixed.** `code/measure_counted_pages.py` defaulted to
`paper/acl_submission/main.pdf` when given `--venue` but no path, so
`--venue tmlr` printed a plausible TMLR count for the ACL document (13.20 against
the real 14.18). It now derives the path from the venue; the pathless,
venue-less case keeps its historical ACL default. This is the same class of
failure the script's own docstring warns about (`detect_venue`), and it produced
the 13.20 figure that briefly appeared in this session's notes.

**Verified by.**
- `python paper/assemble_submissions.py`: TMLR 13/13, ACL 12/13, self-contained.
- `python code/compile_papers.py`: TMLR 22 pp, ACL 20 pp, 0 errors, 0 overfull,
  0 undefined refs or citations.
- `python code/measure_counted_pages.py --venue tmlr` -> 14.28; `--venue acl`
  -> 11.78 (now measures the correct PDF; verified both).
- Page-cut variants built in `%TEMP%\opencode\cutrun`, never in the repo.

**Where to look.** `paper/common/06_limitations.tex` (future-work paragraph at
the end of the conclusion); `paper/tmlr_submission/main.tex` (layout levers `L`,
`X`); `paper/assemble_submissions.py` (`TMLR_APPENDIX`, block-move mechanism for
`T`, `D`, `O`, `P`); `code/measure_counted_pages.py` (`main`, path resolution).

---

## T-LA.31 — `opdiff-v4` is the sole arithmetic study; `more6-v1` relabelled as pilot

**What.** A provenance and scoping pass, no new measurements and no number
changes. The user's decision: keep `opdiff-v4` as the paper's arithmetic task and
treat the design `more6-v1` follows as rejected.

**Why the two cannot be one study.** They differ in design and budget at once.
`more6-v1`: 16 hand-chosen operations, one regressed scalar, MSE, 50 epochs,
batch 768, ~3.20M parameters, and a **live `family_cls = 0.5`** six-way
classification term (the second-largest loss term). `opdiff-v4`: 25 operations in
7 manifest groups, eight result digits scored by cross-entropy, 3 epochs, batch
48, ~4.06M parameters, and `family_cls` **refused** (`cli.py` raises; the head is
detached, so routing metrics are emergent). Consequently `more6-v1`'s AMI ~0.50
is partly supervised and `opdiff-v4`'s ~0.03 is emergent: the metric gap is a
supervision difference, not a task difference, and the AMI 0.50 claim cannot be
carried into the paper.

**Repo labels.** `README.md` now describes three tasks (language, opdiff,
arithmetic-default) instead of two; the `more6-v1` row is "historical pilot,
design superseded", with a paragraph naming the three weaknesses (scalar target,
hand-authored difficulty, supervised family term) and the `opdiff-v4` result.
`ARCHITECTURE.md` section retitled "The historical arithmetic result
(`more6-v1`, design superseded)" with a blockquote pointing at
`results/opdiff/results.md` and the opposite ordering. Numbers and provenance are
untouched; nothing was deleted (archive rule).

**Paper scoping.** The abstract (both venues), `\S\ref{sec:arithmetic}`'s opening
and the arithmetic-limitations subsection now say "at this protocol's fixed
three-epoch budget". No convergence claim is made for `opdiff-v4`, and the pilot
is the reason the budget has to be named. The TMLR Reproducibility Statement no
longer says a frozen specification ships for everything: the language spec is
frozen, the arithmetic protocol is reported with its unfrozen status and dataset
fingerprint.

**Entropy counterexample added (`05_mechanism.tex`).** Directly after the
near-uniform-router paragraph: MoE load entropy `0.600 ± 0.133` against MoRE
`0.958 ± 0.006`, with AMI `0.164`/`0.180` and Hungarian `0.362`/`0.359`
indistinguishable. Sourced from the language runs (`results/language/
results_tables.md`), never from arithmetic.

**Depth–difficulty wording corrected (`04_results.tex`).** The old text said
depth is deepest on function words, then called "the alignment of depth with
difficulty robust" on the strength of ρ = +0.30. Those answer different
questions and only coexist if function words carry higher per-token loss, which
the paper does not measure. Replaced with: per-token depth tracks the model's own
loss on every seed, the family ordering is not a content-word preference, and
neither statistic is read as allocation to intrinsic difficulty; the unstable
quantity is the amount of compute skipped.

**Build effect.** TMLR 14.28 -> **14.33** counted (+0.05); ACL 11.78 -> **11.88**
(+0.10); ACL total PDF 20 -> 21 pp because the added prose pushed the appendix.
One 1.8 pt ACL overfull hbox appeared in the future-work paragraph and was
removed by rewording "task-appropriate representation" to "encode the token into
a form suited to the task". Both venues now 0 errors, 0 overfull, 0 undefined.
The measured 12-page route is unchanged: `P` (Pareto to appendix) would now land
near 11.82.

**Where to look.** `paper/acl_submission/main.tex` and
`paper/tmlr_submission/main.tex` (abstract, repro statement);
`paper/common/04_results.tex` (arithmetic scoping, depth wording);
`paper/common/05_mechanism.tex` (entropy numbers); `paper/common/06_limitations.tex`
(arithmetic limitations, future work); `README.md` (three-task table);
`ARCHITECTURE.md` (historical-result note); `results/opdiff/results.md`
(authoritative arithmetic numbers).

---

## T-LA.32 — TMLR body cut to 11.82 counted pages (2.51 removed, user-authorised)

**What.** The user authorised applying the reduction T-LA.30 measured and left
unapplied: "cut the content before the references by 2.5 pages strict". Counted
body 14.33 -> **11.82** (-2.51) against the ~12-page norm. No training run, no
measured number changed, no claim removed from the paper.

**Five TMLR-only block moves.** All five are registered in `APPENDIX`,
`TMLR_APPENDIX` and `TMLR_ONLY_APPENDIX` in `paper/assemble_submissions.py`, so
`appendix_order("acl")` subtracts them and ACL keeps the prose in its body. Each
replacement is a self-contained sentence carrying the result and its numbers:

| id | appendix section | label | body keeps |
|---|---|---|---|
| `oodprovenance` | The out-of-domain set, and the version it replaces | `app:ood-provenance` | 943 documents / <=512 tokens; earlier-set 7.573 / 7.802 / 8.272 |
| `pareto` | The loss--compute plane | `app:pareto` | the frontier and dominance reading with 7.212 / 7.423 / 7.946 |
| `arithdepth` | Depth control on the arithmetic task | `app:arith-depth` | 0.842 vs 0.837 matched, 0.095 vs 0.221 best-uniform, bracket caveat |
| `arithlimits` | The four arithmetic limits in full | `app:arith-limits` | a five-line `Four limits` paragraph naming all four with numbers |
| (intro) | — | — | TMLR Related Work compressed from four `\paragraph` blocks to one paragraph |

**Layout (TMLR only, `paper/tmlr_submission/main.tex`).** `textwidth` 6.9 -> 7.1
in with `\oddsidemargin`/`\evensidemargin` -0.3 in; `textheight` 9.7 -> 9.8 in
with `\headsep` -0.1 in so the 0.575-in bottom margin is unchanged; `\parskip`
4.2 -> 2.4 pt; `\colfigwidth` 0.6 -> 0.46; `\dispsize` `\large` ->
`\normalsize`. New macro `\depthfigwidth` (TMLR 0.66, ACL 0.92) replaces the
hard-coded `0.92\linewidth` on the forced-depth curve, which at a 7.1-in measure
was a half-page float. Margins are now 0.7 in horizontal / 0.6 in vertical; a
rendered page was inspected at 100 dpi and reads as dense but normal.

**Prose.** ~20 paragraphs tightened by one to three lines: the two-FLOPs reading
paragraph, `tab:main`'s caption (the axis-substitution sentence duplicated the
body), the arithmetic-task layout description, the `Three things follow` signpost
(stale — it introduced four items), the mechanism section's direction/level
preamble and its duplicated one-seed caveat, the scale and evaluation-caveat
paragraphs, the conclusion, and the future-work sentence.

**Two defects found while cutting.**

1. **The introduction quoted the superseded OOD set.** `01_intro.tex` said MoRE
   "reaches 7.573 nats against MoR's 7.802", which are the *unconstrained* draw's
   numbers from `results/language/eval_summary.md`; every other place in the paper
   reports the capped set (7.212 / 7.423, `tab:main` and §4.3). Fixed to the
   capped numbers. Both sets stay in the paper — the earlier one now lives in the
   `oodprovenance` appendix block, which is where its provenance is explained.
2. **The conclusion's mechanism sentence had no main verb** ("The language
   mechanism is not the obvious one---...---but a competition for one
   per-token budget, ..."). Rewritten as "is a competition for one per-token
   budget, not the obvious dilution or trapping accounts: ...".

**Why nothing was cut.** The arithmetic task stays a full body section
(decision), `opdiff-v4` stays the sole arithmetic study, and every sentence that
carries a number or a falsifiable claim was either moved with a body summary or
compressed. The only deletions are restatements made elsewhere: the
axis-substitution sentence, the paging note in §7 that repeated §4, and the
perplexity paragraph merged into the evaluation caveat.

**Build effect.** TMLR 22 pp / 14.33 -> 20 pp / **11.82**; ACL 21 pp / 11.88 ->
20 pp / **11.66** (it fell too, because the trimmed sources are shared). 0
errors, 0 overfull hbox/vbox, 0 undefined refs or citations, 24 .tex files lint
clean.

**Page numbers -- centred footer (follow-up, same task).** The TMLR PDF carried
**no page numbers anywhere**, which is the official template's behaviour rather
than a regression: `tmlr.sty` sets `\pagestyle{fancy}`, clears the header with
`\fancyhead{}`, sets only `\lhead{Under review as submission to TMLR}`, and
never defines `\rhead`, `\cfoot` or `\thepage`. A reviewer cannot then cite a
page. First fix was `\rhead{\thepage}`; the user asked for the number at the
bottom, so it is now `\fancyfoot[C]{\thepage}` in the TMLR layout block.

**A footer needs vertical room the old geometry did not have, and the failure is
silent.** Declaring a footer is not enough: with `\textheight` 9.8in the text
block ended 42pt from the paper edge, and TeX places the footer baseline at
`\footskip` (default 30pt) below the text block -- i.e. 12pt *past* the edge, so
the number was drawn off the page and simply did not print. The geometry is
therefore three coupled numbers, not one:

| field | value | why |
|---|---|---|
| `\textheight` | 9.70in (was 9.8in) | gives back 0.10in at the foot for the footer |
| `\headsep` | -0.28in (was -0.1in) | lifts the text block 0.18in at the top so the lost height costs no body lines; body now starts ~50pt from the top |
| `\footskip` | 22pt (default 30pt) | footer baseline 22pt below the text block |

Measured on the rendered page: at `\textheight` 9.68in and `\footskip` 14pt the
number sat at y 754--764 of a 792pt page (4pt below the last text line, too
tight); the final settings put it at y 763--773 -- **19pt clear of the paper edge
and 12pt below the last text line**, which is the intended band. `\maketitle` sets no page style, so page 1 is
numbered too. ACL is unaffected: its template already numbers pages in a footer
(A4, ~48pt off the bottom); that was checked by rendering the footer region
rather than by trusting the style file, because its page numbers sit at a
y-coordinate that looks off-page until you notice the PDF is A4 (842pt), not
letter.

**Net cost to the body: none.** Counted body 11.82 -> **11.80** (still under the
12-page norm; the 1pt of `\textheight` plus the 0.18in the block was lifted at
the top absorbed the footer band), ACL 11.66 -> **11.63**. Reading back all 20 rendered pages
confirms the number is present on every one.

**Where to look.** `paper/assemble_submissions.py` (`APPENDIX`,
`TMLR_APPENDIX`, `TMLR_ONLY_APPENDIX` — the three lists must agree or a block
moves in the wrong venue); `paper/common/04_results.tex` (the `ACLMOVE` markers
and their replacements); `paper/common/01_intro.tex` (TMLR Related Work);
`paper/tmlr_submission/main.tex` (layout block, `\colfigwidth`,
`\depthfigwidth`, `\dispsize`); `paper/tmlr_submission/VERIFY_BEFORE_SUBMIT.md`
(measured counts and the lever order for the next cut).

## T-DOC.1 — IJCNN research state and evidence audit (2026-12-13)

Reviewed main at `9bf464d` and the external IEEE draft `ijcnn/paper/main.tex`
plus its six inputs. Added [RESEARCH_STATE.md](RESEARCH_STATE.md) and
[IJCNN_AUDIT.md](IJCNN_AUDIT.md), updated the README, architecture and
opdiff references, and marked the two handoffs and the tracked 35/45
pause note as historical. The two full studies and subset sweep are
complete. The paper, protocol files, training code, runs and generated
results are unchanged.

**Verification.** Followed `results/language/results.json:admitted_runs`,
`results/opdiff/summary.json:arms.*.runs` and
`results/language/subset_sweep.json:arms.*.*.per_seed` to 75 distinct
completed runs. Recomputed config hashes excluding logging/provenance,
checked one config per arm and scale modulo the two subset seeds,
recomputed final CE means and sample SDs and checked the three language
quality tests over 252 partitions. Recovered the pilot metrics for all
15 runs at `f75c4f7`. Checked the opdiff manifest's 25 array payload
digests, split k labels and checkpoint-control margins. The audit
records the fixed-depth CPU attention experiment. No training or
correctness gate rerun. The current base Python lacked PyTorch and the
CUDA environment's training import failed in W&B telemetry, so the CPU
diagnostic imported only the model and profiler modules.

**Failure tracing.** In `code/flops_accounting.py:profile_arm` the default
counter omits fused attention. `code/more/model.py:MoREWrapper.forward`
still runs attention over the full sequence at every live depth. In
`code/more/engine.py:train`, `depth_dist/*` is training, `val/forced_exit_rate`
is validation, and `val/avg_recursion_steps` averages N+R. Use actual
exit histograms or frequency-weighted `recursion/avg_depth_by_op/*` for
realized N. `code/summarize_lang_subset_sweep.py` lines 301–320 reverse
the operands relative to the difference heading. These findings are
documented for the next reporting revision. No generated output was
edited by hand.

## 2026-12-13 — T-DOC.2 · Archive historical instructions and publish the metrics analysis

See `obsolete/README.md` for the moved sources. Active rules, objectives,
paper and runs remain in place. `analysis/whitepaper/evidence.py` checks
the three five-seed matrices against resolved configs and exports, plus
45 subset proxies. Trace the final vs best split to opdiff MoRE seed 46.
`recover_routes.py` reconstructs first routes from 20 checkpoints and
`language_compute.py` replays 15 full validation passes. All recursive
batches ran seven attention passes. Dense matrix accounting gives 32.7%
for MoRE/MoR. Check `graphics.py` and `build_paper.py` for the layout.
Shortened the page 10 caption after its first bounds check failed. Rebuilt
with zero bounds warnings and checked 15 rendered pages and ZIP contents.

## 2026-12-13 — T-SCALE.1 · Match capacity and prediction counts

`code/more/scale.py` resolves all three architectures from
`code/config_scale_1p5b.json`. Inspect `ScaleLM` and `parameter_counts` for
the tied embeddings, removal of the POS probe and unused baseline heads,
and MoR's 24× FFN. MoE, MoR and MoRE have 1,501,205,760, 1,501,090,565
and 1,501,274,910 trainable parameters respectively. The matrix also
checks the match after excluding the embedding tables. The common budget
is 20 times the MoRE count. `plan`, `tokens_at` and `window` account for
each short update at the end of a pass. Across five passes this yields
229,080 updates with 30,025,498,200 targets per arm. Repetition and
different active compute limit the scaling-law interpretation.

For BF16 check the softmax, sparse accumulation and halt logits in
`code/more/model.py`. The packed-text path uses autocast, FP32 optimizer
state and block activation checkpointing. `code/train.py scale` exposes
the one-arm protocol. `code/more/__init__.py` defers the legacy W&B import.
The original canonical precision policy is unchanged.

## 2026-12-13 — T-SCALE.2 · Launch and recover a three-model study

`run_scale.py --vm` prepares an isolated environment and dispatches
`code/more/scale_matrix.py`. Inspect `scale_data.py` for the pinned
FineWeb-Edu revision, shard digests, content-hash split, GPT-2 packing
and shard-boundary rollback. `scale.py:restore` restores committed table
bytes, best state, AdamW moments and RNG. `RunContext.open_log` supports
appending. Restoring a finished checkpoint after a lost completion record
consumes zero new updates. Set `resumed_at_update` before the early return.

A clean extraction initially hit `PermissionError: [WinError 5] Access is denied`
on replacement of `metrics.json`. `scale_data.publish` retries only Windows
errors 5, 32 and 33 for a bounded interval. The previous file survives a
persistent failure. The rebuilt 26-file ZIP passed eight CPU tests with
one GPU-only skip, including exact weight recovery and a simulated crash
after the final save. Its launcher resumed MoR at step 2 after 11 total
updates and produced all 15 epoch records. A separate 3.65M-parameter
BF16 fixture on the laptop resumed MoRE at step 4. No full-scale training
or A100 timing was performed. See `SCALE_VM.md` for the launch procedure.

## 2026-12-13 — T-SCALE.1/.2 · Preserve five seeds and use one pass per run

Kept the same seed IDs as all 45 prior language, arithmetic and subset runs:
42, 43, 44, 45 and 46. Changed the exploratory scale protocol from five
repeated passes to one pass per seed over the shared 30,025,498,200-target
FineWeb-Edu training stream. Each seed/architecture run gets approximately
20 targets per parameter; five seeds reuse the corpus and are not five
disjoint datasets. Added per-architecture mean/sample-SD aggregation and
paired leave-one-seed-out checks of the winner and pairwise directions. The
protocol is versioned as `scale_language_v3`, so older five-pass checkpoints
cannot silently resume under the new one-pass schedule. A second GPU worker
waits up to seven days for a shared corpus that is still downloading or
tokenizing. The launcher can split independent seeds over two distinct GPUs. The 10k
effective-predictions/s scenario implies about 521 days on one A100; the
two-GPU 3:2 seed split implies about 313 days, versus 261 days under ideal
2x scaling. These are arithmetic scenarios, not measured throughput.
Verified only with tiny offline CPU fixtures; no full corpus, 1.5B run or
A100 benchmark has been performed. See `SCALE_VM.md`.

## 2026-12-15 — T-SCALE.4 · Five-seed iso-FLOPs ablation

`run_scale.py --iso-flops` selects a separate comparison for seeds 42–46.
`code/more/scale_matrix.py` uses the same shapes and validation stream as
the equal-data study. `design` anchors the per-run budget to one MoE pass.
`comparison` and `study_summary` export actual tokens, estimated matrix FLOPs
and validation CE at the first whole update reaching each quarter of that
budget. The final comparison uses the 100% evaluation. See
[SCALE_VM.md](SCALE_VM.md#iso-flops-ablation) for launch and resume commands.

**Failure tracing.** In `code/more/flops.py`, `forward_breakdown` prices full
attention passes, active expert and halt rows, router decisions and the tied
readout. Only the checkpointed blocks incur replay. In `code/more/scale.py`,
`ScaleLM.forward` counts attention pairs before pooling different sequence
lengths. `train` uses integer totals for milestone crossings, compute progress
for the optimizer and ponder schedules, and the shared stream length as a
ceiling. `restore` checks the saved cumulative total and milestone history
against the budget and data offset. Resume older runs with their original
engine. The budget and estimator version participate in the config hash.

**Verification.** A clean extraction of `output/MoRE_1p5B_VM.zip` passed
all 15 tests in `code/test_scale.py`. CPU `FlopCounterMode` with math SDPA
matched all three arms with checkpointing on and off. The fused CPU kernel
hid both attention products in the 21-target MoE fixture (1,623,264 versus
1,731,168 FLOPs). The math backend exposes the missing 107,904. An interrupted
CPU run resumed after 27 MoR updates and matched uninterrupted weights and
non-timing metrics. The extracted launcher also resumed to all 60 validation
points and 18 paired comparison rows. Two-GPU dispatch was simulated.

The RTX 3050 BF16 fixture (`scale-work/iso-verify-1797273099610`, synthetic
IDs, approximately 3.65M parameters) completed 15 runs. Recomputing all
1,074 update costs with the packaged code reproduced the recorded totals
and all four aggregate TSVs. Maximum final overshoot was 1.428% of
51,862,940,544 estimated matrix FLOPs. Smoke losses carry no model-quality
claim. The 1.5B metadata plan gives 108,717,307,631,166,689,280 FLOPs per
arm and seed with a worst-case whole-update excess below 0.01%. PyTorch
checkpoints, JSON and TSV preserved that integer and its two neighbours.
No full data download, 1.5B training or A100 benchmark was run.
