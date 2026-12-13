# IJCNN evidence audit

**Reviewed 2026-12-13.** The working source is `D:\res\ijcnn\paper\main.tex`
and its six included files under `sections\`. This audit compares that source
to MoRE `9bf464d`. The manuscript and saved results remain unchanged.
The [research summary](RESEARCH_STATE.md) gives the study design, verified
means and evidence links. Line references below identify the draft reviewed.
SHA-256 of `main.tex` followed by the six section files in filename order
is `3a9eba151e1e0c7fe2b88d3dc976756cc9709c834eb00776131fbd2ae09374a3`.

**What stands up.** Both primary loss rankings, the language test row,
the language loss gaps, the observed run-to-run variation, the capped Pile
ordering and the forced-loss curves agree with the saved evidence. The
largest issues affect the size of the compute advantage and how the draft
interprets halting.

## 1. The FLOP counter misses attention

**Affected passages** include `main.tex` lines 47–48, `01_intro.tex` lines
51–55, `03_setup.tex` on FLOP counting, the language table and efficiency
paragraphs in `04_results.tex`, and `07_conclusion.tex`. The draft says the
counts include attention. [The profiler](code/flops_accounting.py) builds
a model from each architecture's config, measures fixed-depth synthetic
passes at 1 and 7, checks an intermediate depth, then interpolates to the
observed mean depth. A zero interpolation residual checks linearity only.

[The saved totals](results/flops_language.json) can be reconstructed
**exactly without any attention**. At depth 1 MoE/MoRE cost 5,249,536
counted FLOPs/token. The tied vocabulary projection contributes 4,194,304,
the selected FFN 1,048,576, router 3,072, halt head 512 and diagnostic family
probe 3,072. Each extra MoRE step adds exactly 1,049,088, the FFN and halt
head alone. The single-expert arm also has zero residual after its linear
layers are counted.

### CPU check

With PyTorch 2.6.0+cu126 on CPU, `eval()`, `no_grad()`, seed 42, batch 8,
length 256 and the three seed-42 resolved shapes, the default MHA fast path
reproduced the saved fixed-depth counts. For each model the comparison used
the same initialized weights, inputs and mask. It used `flops_accounting.build`
and `FlopCounterMode` directly, loading model submodules separately because
the local W&B import failed. No training or checkpoint loading was involved.

- Disabling `torch.backends.mha` fast path exposed **524,288** additional
  projection FLOPs/token/step (`8d²`, d=256).
- Also selecting `torch.nn.attention.sdpa_kernel(SDPBackend.MATH)` exposed
  **262,144** more FLOPs/token/step in `aten.bmm` (`4Sd`, S=256).
  The combined difference was **786,432** per step. The largest absolute
  logit difference across the checks was below `2e-6`.
- The fixed-depth-7 MoRE count rose from 11,544,064 to 17,049,088 FLOPs/token.
  This measures the effect of exposing dense attention operations to the
  counter. It is a diagnostic on a uniform schedule.

To reproduce the comparison in an environment with the model dependencies,
use the same `net`, `x`, `mask` and `ops` in both calls. `net` comes from
`flops_accounting.build(mc, dc, k, fixed=True)`. Pass `fast=True` and then
`fast=False`. The math backend makes the two attention products visible on
the unfused path.

```python
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

def profile(net, x, mask, ops, fast):
    old = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(fast)
        fc = FlopCounterMode(display=False, depth=None)
        with torch.no_grad(), sdpa_kernel(SDPBackend.MATH), fc:
            logits = net(x, mask, None, ops)[0]
        return logits, fc.get_total_flops() / x.numel()
    finally:
        torch.backends.mha.set_fastpath_enabled(old)
```

**Implication.** Recompute the 2.19×, 8.87×, 25%, projection-excluded ratios
and gain-per-FLOP claims together. For adaptive runs the FFN cost follows
active tokens while attention follows **full sequence slots at each executed
step** (`model.py` lines 800–835). Report the attention convention, whether
the diagnostic probe is charged and the denominator for gain per FLOP.
Avoid multiplying every operation by mean exit depth. The **72%** figure
comes entirely from loss differences and survives. The measured **1.46×**
MoRE/MoR throughput ratio comes from [the same GPU evaluation](results/language/ood_pile_capped.json)
and is independent of FLOP accounting.
**Measured schedules, 2026-12-13.** The [replay](analysis/whitepaper/language_compute.py)
reproduced every language validation CE to within 0.000001 nats. All 23 batches
per recursive checkpoint executed seven full attention passes. The count uses
all 256 input positions, recorded active FFN calls, dense QK/AV and projections,
router, halt, vocabulary and diagnostic heads. [Per-run counts](analysis/whitepaper/language_compute.json)
give 6.03597M (MoE), 51.93253 ± 1.51081M (MoR), 16.98014 ± 0.00490M
(MoRE) matrix FLOPs per input token. The resulting ratio is **32.7%**.
The schedule is observed. The FLOPs are analytical, with both triangles counted.
GPU instructions, training FLOPs and wall time require separate measurements.
[The white paper](output/pdf/MoRE_Metrics_White_Paper.pdf) keeps these quantities separate.

## 2. What the controller does

- **Route input.** `01_intro.tex` lines 19 and 26 and `02_method.tex` lines
  9–38 place routing at the embedding. [`MoREWrapper.forward`](code/more/model.py)
  applies causal attention, residual and normalization first (821–835),
  dispatches (855–861), saves the first index and gate (894–907), then
  normalizes the FFN residual (910). Halted positions remain keys and
  values. The implementation still computes their attention queries.
- **ACT.** In `02_method.tex` the output equation needs the forced remainder
  at `t=T` even when the threshold has not been crossed. The implementation
  uses `stop = would_cross | last_step` and assigns remaining mass
  (`model.py` 1016–1027). Its ponder loss is `mean(N+R)/(T+1)` before
  the configured weight (1133–1137). `engine.py` 920–921 and 1150–1154
  ramp the coefficient to 0.001 over the first 20% of training steps.
  The 285× gradient comparison in the draft
  comes from T-LX.14, a 30-epoch development checkpoint on four validation
  batches. It cannot quantify the two three-epoch matrices.
- **Validation exits.** `04_results.tex` lines 100–108 pair validation
  depths with training exit rates. `halt/early_exit_rate` and
  `depth_dist/step_7_pct` are training summaries. On all validation
  positions, `val/early_exit_rate` gives MoR **15.69% ± 11.19%** (range
  5.01–31.91%) and `val/forced_exit_rate` gives MoRE **98.09% ± 0.42%**.
  Training gives 18.77% and 97.34% respectively. If matching the 255
  next-token predictions per block used by `depth/mean`, use
  `depth/hist/step_7` divided by the sum of that histogram per seed.
  That gives 84.64% and 98.47% reaching the cap for MoR and MoRE.
  See [`engine.py`](code/more/engine.py) 1244, 1373–1385, 1510–1517 and 1958–1964.
- **Forced-depth interpretation.** `04_results.tex` lines 77–103 compare
  forced depth 7 with mean depths 6.730 and 6.955. Rounding costs extra
  steps. Forcing also swaps the ACT mixture for the last state. The
  1.471 and 0.060 gaps measure sensitivity to both changes together.
  Neither establishes input dependence on its own. MoRE retains a small
  nonzero margin on language. The full sweep needs multiple passes.

## 3. Arithmetic measurements

**Scoring.** `03_setup.tex` lines 62–76 and `04_results.tex` lines 165–167
disagree about EOS. [The generator](make_opdiff_dataset_v4.py) and
`engine.py` 99–118 and 187–223 apply the same shifted mask for CE, accuracy
and exact match. There are nine scored targets per example, including EOS.
Teacher-forced exact match requires all nine correct. An always-correct EOS
plus eight random hex digits gives expected token accuracy
`(1 + 8/16)/9 = 1/6`. This reference assumes uniform digit guesses.

**Mean steps.** The arithmetic table describes realized recursion.
`val/avg_recursion_steps` aggregates `expected_depth = N+R` in
`model.py` 1133 and `engine.py` 1388–1401 and 1481–1484. That explains
the draft's 3.28 (MoR) and 3.99 (MoRE). For realized steps `N`, the
final-epoch means are **2.945 ± 0.903** and **3.367 ± 0.441**.

The following calculation uses the local v4 validation set.

1. Count the operation at each 24-token boundary of `opdiff_v4/val_x.npy`.
   Decode F's five bits using the `hex0` offset. Count each k separately.
   There are 112,000 examples in 7,000 rows. Each contributes 24 positions.
2. For each run in [`summary.json`](results/opdiff/summary.json), weight
   `recursion/avg_depth_by_op/<op>` by those counts and divide by 112,000.
   These values come from validation exit histograms despite the prefix
   (`engine.py` 1429–1451 and 1627–1634). Average the five run means and
   take sample SD. Subtracting `val/mean_remainder` directly introduces
   a small error because it averages batches equally.
3. Compare to `learned_mean_depth` in [the best-checkpoint control](results/opdiff/depth_control.json).
   All nine recursive runs with best = last agree to within `1e-6`.
   MoRE seed 46 has 3.982 final vs 3.560 best and CE 0.22135 vs 0.2119.
   Keep the control's 0.1881 mean loss distinct from the final 0.1900.

**Interpretation.** At `04_results.tex` lines 188–215, MoR loss does
not decrease monotonically with depth. Seed 44 is both shallower and
better than seed 45. MoRE's 4.82× smaller loss SD is descriptive. A
two-sided exact difference-of-means test on the five final losses per arm
gives `34/252` vs MoR. The comparison also changes active width. The
evidence supports lower observed spread, with the causal role of routing
still open. The best uniform margin of 0.095 is a minimum taken separately
for each seed. Uniform depth 5 or 6 spends more steps than MoRE learned.

**Generalization.** Actual `train_k` is 1–4. `ood_interp` contains 5 and
`ood_extrap` contains 6–7. Despite its name, the first is also beyond the
training range. MoRE's F depth peaks at 4.476 for k=3. The range rounds to
4.43–4.48. Held-out exact match rounds to zero, with one correct example
on MoRE seed 43, k=6. Avoid claims that the recurrence proves a required
number of layers or rules out every shortcut.

## 4. Statistical and reporting details

- `04_results.tex` lines 45–48 report 6.4× tighter spread for language.
  The **variance ratio** is 6.443. The **SD ratio** is 2.538.
  `1/252` is the exploratory **one-sided variance** permutation result.
  The two-sided mean tests have floor `2/252`.
- `03_setup.tex` lines 90–99 should identify the three measured quality
  tests explicitly. [`confirmatory_tests.json`](code/confirmatory_tests.json)
  records partial registration. The trained fixed-depth contrast is
  unfilled and consumes its Holm slot. The depth family concerns Spearman
  associations. The inference sweeps, Pile comparison, subset study and
  opdiff measurements are outside those registered comparisons.
- `06_limitations.tex` lines 5–18 predict monotonic improvement of MoRE
  relative to MoR. The [completed subset sweep](results/language/subset_sweep.json)
  already covers a 16× training-data range and the direction changes.
  Mention the result and the changing step budget. In
  [`summarize_lang_subset_sweep.py`](code/summarize_lang_subset_sweep.py)
  lines 301–320 the header says MoRE minus MoR but the operands are reversed.
  The Markdown prose has the correct signs.
- [The generated language report](results/language/results.md) §6 prints
  only the first admitted seed per arm (`export_language_results_md.py`
  346–355). Its §10 throughput row comes from the profiler's training
  metadata. Use the five-seed TSVs for epoch curves and the capped Pile
  evaluation for inference timing. On regeneration, check the JSON schema.
  `flops_accounting.py` now emits `training_throughput_items_sec_UNCOMPARABLE`
  while `export_language_results_md.py` 517–518 expects `throughput_items_sec`
  and hardcodes the old MoE count. Running the profiler without `--json`
  only prints the counts.
- In `03_setup.tex` the opdiff corpus has 112.896M tokens per epoch,
  fewer than the 134.738M packed WikiText tokens.

This is a source and evidence review. No paper sources, checkpoints,
exporters or published measurements were changed.
