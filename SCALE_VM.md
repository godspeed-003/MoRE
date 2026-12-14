# Five-seed MoE, MoR and MoRE study

From the extracted package or the root of the `scaled` checkout on the VM,
choose the experiment to run. Both use seeds 42–46, the same model shapes
and the same validation set. Mount a writable volume at `/mnt/persistent`.
The default command matches stored parameters and training data.

```bash
python3 run_scale.py --vm --work-dir /mnt/persistent/more-scale
```

This starts **real training**. The launcher creates `.venv-scale` next to
itself, installs [the CUDA dependencies](requirements-scale.txt), checks
the GPU, downloads and packs the data once, then trains MoE, MoR and MoRE
for one pass over the shared 30.025B-target corpus for each of five
independent seeds, 42–46. A single A100 runs five seed bundles
sequentially. To use two A100s concurrently:

```bash
python3 run_scale.py --vm --workers 2 --devices 0 1 \
  --work-dir /mnt/persistent/more-scale
```

Workers share the packed corpus and write independent seed directories.
The parent writes a comparison report only after all seeds and architectures
finish. Re-run the same command after interruption to resume incomplete runs
and skip completed ones. Two workers split the five seed bundles 3-to-2.
Run under a VM job manager or inside `tmux` to survive SSH disconnects.
No W&B account is required.

## Iso-FLOPs ablation

Use the following command on the VM for the **separate compute-matched
study**. This starts real training. Add `--workers 2 --devices 0 1` to
split the seeds over two GPUs. Repeat the same command to resume.

```bash
python3 run_scale.py --vm --iso-flops --work-dir /mnt/persistent/more-scale
```

The two studies can use the same work directory sequentially. The launcher
reuses the checksummed FineWeb-Edu streams and writes separate runs and
results under the prefix `fineweb-edu-iso-flops`. Running both studies
trains 30 models in total. Allow about 1 TiB of persistent storage if
keeping both sets of checkpoints. Use the original package to resume
any runs started before this change, since the engine fingerprint changed.

The shared budget per architecture and seed is **108,717,307,631,166,689,280
estimated training matrix FLOPs**, the cost of one MoE pass including
the short final sequence. A run begins at the same first training target
and stops at the first complete optimizer update reaching this budget.
MoR and MoRE may consume shorter prefixes. In the plan, `target_tokens`
and `optimizer_updates` are upper bounds. Read `tokens` and `step` in
the results for actual exposure. The full-scale bound on excess cost is
less than 0.01% of the budget, even at maximum depth. This is a bound on
rounding to whole updates. It gives no bound on hardware timing errors.

The [estimator](code/more/flops.py) counts two FLOPs per multiply-add.
It prices full attention, including masked positions and queries at halted
positions, for each executed pass. It prices FFNs and halt heads for active
rows, charges MoRE's router once per token per block, and includes the
vocabulary projection. The training estimate is three times forward matrix
work plus one replay of checkpointed blocks. The output projection is
outside the replay. The count excludes elementwise operations, softmax,
normalization, optimizer work, validation and I/O. Fused kernels can execute
different amounts of work. Measure throughput, GPU hours and peak memory
separately before making hardware-efficiency claims.

The learning rate uses the fraction spent through the current update.
The ponder penalty uses the fraction spent before that update. Validation
runs when compute first crosses 25%, 50%, 75% and 100% of the budget.
Use the last validation loss for the endpoint comparison. The lowest loss
seen during training can come from an earlier checkpoint.

- `fineweb-edu-iso-flops-milestones.tsv` contains 60 validation records
  after all 15 runs finish. Plot `val/task_loss` against `compute/flops_used`
  and show `tokens`. The nominal fraction is `compute/budget_fraction`,
  and `compute/fraction` is the actual fraction. Component costs and
  `compute/training_flops` describe the last update. Cumulative counts
  exceed 64 bits, so preserve them as Python integers when auditing.
- `fineweb-edu-iso-flops-seeds.tsv` records the 15 endpoints. The matching
  `-summary.tsv` includes mean and sample SD for loss and tokens, plus
  maximum overshoot. The `-seed-sensitivity.tsv` file reports paired
  differences with each seed held out in turn.
- Per-seed `milestones.tsv` replaces `epochs.tsv` for this study. Resume
  restores cumulative compute and validation history from `latest.pt`.
  Token-based runtime estimates below apply only to the equal-data study.

## Provision the VM

- Use Linux x86-64, Python 3.11 or 3.12 with venv and pip, and a current
  NVIDIA driver compatible with CUDA 12.6. Check that `nvidia-smi` sees the
  A100. Two-worker mode requires explicit, distinct GPU IDs.
  The bundled setup installs PyTorch 2.6.0+cu126. Use `--current-env`
  only for a preconfigured environment with the dependencies installed.
- Prefer **two 80 GB A100s** and 64 GiB host RAM; one 80 GB card is the
  sequential option. FP32 parameters, gradients
  and two AdamW moments alone use about 22.37 GiB. BF16 autocast and block
  activation checkpointing reduce activation memory. The peak depends on
  learned halting and the 55,296-wide MoR FFN. Fit on a 40 GB A100 and
  full-scale throughput remain unverified.
- Plan for at least **500 GiB free persistent storage** for the shared
  tokenized corpus, five seeds' checkpoints and logs, one temporary
  downloaded Parquet shard and atomic-save headroom. The 30.0B-token
  packed GPT-2 stream alone is about 55.9 GiB. Downloaded Parquet shards
  are temporary and removed after packing; they are not a persistent cache.
  The per-seed 120 GiB code warning is only a guardrail, not a complete
  five-seed capacity estimate. Put the virtual environment on the system
  disk and allow extra room there for Python packages and installation.
- Enable HTTPS for PyPI, PyTorch wheels, Hugging Face Hub and its
  download hosts, and the GPT-2 resources used by tiktoken. Keep source
  and the work directory on filesystems with working file locks and
  atomic renames. Only run one launcher per work directory at a time.

## Inspect or test before training

These optional commands use the current Python environment. The plan
and offline smoke paths need PyTorch, NumPy and filelock. The test suite
also imports tiktoken. Only the VM command installs dependencies.

```bash
python3 run_scale.py --plan
python3 run_scale.py --smoke --work-dir /tmp/more-check --max-updates 11
python3 run_scale.py --smoke --work-dir /tmp/more-check
python3 run_scale.py --plan --iso-flops
python3 run_scale.py --smoke --iso-flops --work-dir /tmp/more-check --max-updates 108
python3 run_scale.py --smoke --iso-flops --work-dir /tmp/more-check
python3 code/test_scale.py
```

The plan counts parameters on PyTorch's metadata device. The smoke run
uses synthetic IDs and roughly 3.65M parameters per model on CPU. The
default smoke pair pauses in MoR and then completes five short epochs
for every architecture and seed. The iso-FLOPs pair pauses after MoE
and 27 MoR updates in seed 42, then finishes all 15 runs. Add `--cuda`
to both commands of a smoke pair for a separate BF16 fixture.
Smoke losses have no scientific interpretation.

On the A100, adding `--max-updates 3` to the **VM command** prepares the
full corpus and commits three real updates across the matrix. Remove the
limit to continue. To estimate speed for any one architecture on that
VM without preparing data, the following optional command uses synthetic
tokens and allocates the full model in the installed environment.

```bash
.venv-scale/bin/python code/train.py scale benchmark --architecture mor --updates 3
```

Repeat with `moe` and `more` for separate estimates. Benchmark output
goes to a separate run group. `perf/post_warmup_tokens_sec` excludes the
first update of each process, validation, preparation and checkpoint I/O.
For each arm divide remaining predictions by measured tokens per second
and then by 86,400 to estimate training days. At an illustrative 10,000
tokens/s per arm, one architecture/seed run takes about 34.8 days; all three
architectures for one seed take 104.3 GPU-days; the full five-seed study
takes about **521 GPU-days** on one A100 before overhead. Rates can differ
substantially across arms and over training.
Multiply total GPU-hours by the VM hourly price and add storage costs.

## What each model sees

The source is Hugging Face's [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/100BT)
`sample-100BT`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`.
Credit Hugging Face and the FineWeb authors. See the [dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
and [ODC-By 1.0 license](https://opendatacommons.org/licenses/by/1-0/)
for attribution and use terms. Source documents can have separate rights.
The package contains no corpus or trained weights.

The builder shuffles the pinned shard list with seed 42, verifies each
download's size and SHA-256, and stops when both splits are full. It
reserves a document for validation when the first eight bytes of the
SHA-256 of its UTF-8 text, interpreted as a big-endian integer, give zero
modulo 1,000. Exact text duplicates stay on the same side. Near duplicates
can remain. GPT-2 BPE uses 50,257 IDs including end-of-text 50,256.
Documents are packed with end-of-text separators. Both little-endian
uint16 streams have one extra ID for next-token lookahead. Validation
scores the same 1,048,576 held-out targets throughout.

The [shared configuration](code/config_scale_1p5b.json) uses five causal
blocks, width 2,304, 18 heads, 2,048-token context, learned positions
and tied input/output token embeddings. Counts include each shared
weight once. The non-embedding column excludes token and position tables.

| Model | Trainable parameters | Non-embedding | Expert FFNs per block | Depth per block |
|---|---:|---:|---|---|
| MoE | 1,501,205,760 | 1,380,695,040 | 6 × 9,216, Top-1 | 1 |
| MoR | 1,501,090,565 | 1,380,579,845 | 1 × 55,296 | adaptive up to 7 |
| MoRE | 1,501,274,910 | 1,380,764,190 | 6 × 9,216, persistent Top-1 | adaptive up to 7 |

MoE has no halt heads. MoR has no learned routing decision. MoRE chooses
once per token per block and retains that choice through recursion. The
largest total gap is 184,345 parameters (0.0123% of MoRE). Stored capacity
is matched within 0.1% both with and without embeddings. Active FLOPs,
activation memory and training time vary.

The equal-data budget applies the approximate [Chinchilla](https://arxiv.org/abs/2203.15556)
heuristic of 20 predictions per stored MoRE parameter to each independent
model run. Every seed and architecture gets one pass over the same
30,025,498,200 training targets. The five seeds differ in initialization
and training RNG, not corpus identity: this is a controlled comparison, not
five corpora or 150B unique tokens. Each architecture processes 150.13B
targets across its five runs. The complete 3×5 equal-data study processes 450.38B
predictions. The 20:1 budget applies per run, not summed over seeds. Sparse
recursive compute also differs from the dense scaling-law setting; this is
not proof of compute optimality.

One pass takes 229,077 updates: 229,076 updates of 64 × 2,048 targets,
followed by 48,728 targets (23 full sequences and one sequence of length
1,624). Gradients are weighted by target count. Runs use an AdamW
schedule with betas 0.9 and 0.95, weight decay 0.1 on matrices, gradient
norm clipping at 1, 2,000 warmup updates to 0.00025 and cosine decay to
0.000025. Balance and ponder penalties apply where the architecture uses
them. The latter ramps over 20% of training. Use validation cross-entropy
in nats per token for comparison. Total loss includes auxiliary terms.

## Progress and restart

Under the work directory, `data/fineweb-edu/` contains one shared packed
corpus, shard progress and checksummed manifest. Each
`fineweb-edu-seed{42..46}/` directory contains one independent comparison.

| File | How to use it |
|---|---|
| `matrix.json` | Check the plans, corpus and code fingerprints, run IDs and completion state. |
| `runs/<id>/results.tsv` | Inspect every update, throughput, dispatch and validation. Missing values appear as N/A. |
| `runs/<id>/metrics.json`, `stdout.log` | Read the latest reported update and the console history. |
| `runs/<id>/config.json`, `resolved_config.json` | Reconstruct the source settings and actual arm, seed and data identity. |
| `runs/<id>/latest.pt` | Resume with weights, AdamW moments, update, target counts, epoch history and RNG state. |
| `runs/<id>/checkpoint.pt` | Load the weights at minimum measured validation CE. |
| `epochs.tsv`, `comparison.json` | Per-seed results; expect 3 rows and `complete: true` after one seed finishes. |
| `fineweb-edu-seeds.tsv` | The 15 seed/architecture validation records. |
| `fineweb-edu-summary.tsv` | Per-architecture mean and sample SD, only after all 5 seeds finish. |
| `fineweb-edu-seed-sensitivity.tsv` | Paired validation-loss differences for every architecture pair with all seeds and with each seed held out. |
| `fineweb-edu-study.json` | Records whether the best arm and every pairwise direction remain stable when one seed is held out. |

Equal-data validation runs every 1,000 updates and at the one-pass endpoint. The launcher
replaces `latest.pt` every 500 updates, on validation and at a requested
update limit. A hard stop can lose work since the last completed save.
On restart it repeats an unfinished data shard or restores the committed
update, archives trailing TSV rows, repairs a pending best-model save and
skips finished arms. CUDA runs use a fixed seed with nondeterministic
kernels, so bitwise equality after restart is not guaranteed.

## Equal-data runtime scenarios

No full 1.5B training or A100 throughput measurement has been made. Runtime
depends on architecture; MoR's recursive wide FFN can be materially slower
than its parameter-matched alternatives. For scale planning, the table below
uses a hypothetical *effective aggregate* throughput across all architectures
and all 450.38B predictions. The scenarios show how runtime depends on throughput.

| Effective predictions/s per A100 | 1 A100, sequential | 2 A100s, ideal 2× | 2 A100s, five-seed 3:2 split* |
|---:|---:|---:|---:|
| 2,000 | 2,606 days (7.1 y) | 1,303 days (3.6 y) | 1,564 days (4.3 y) |
| 5,000 | 1,043 days (2.9 y) | 521 days (1.4 y) | 626 days (1.7 y) |
| 10,000 | 521 days (1.4 y) | 261 days (0.7 y) | 313 days (0.9 y) |
| 20,000 | 261 days (0.7 y) | 130 days (0.4 y) | 156 days (0.4 y) |

`*`Assumes similar time per seed bundle. Since seeds are indivisible and
split 3-to-2, the optimistic study speedup is 1.67× rather than 2×.
Actual runtime may be substantially higher or lower. Before reserving a
long VM, benchmark each architecture on the provisioned A100 and use its
measured throughput in the corresponding work calculation.

On a replacement VM, mount the **whole work directory** and use the same
package and seed. Recreate the virtual environment from the launcher
on the new machine. Keep `latest.pt`, the TSV and the best weights together.
If a checksum, identity or missing-file check fails, restore a consistent
snapshot or use a fresh work directory for a separate experiment. For
interrupted downloads rerun the command. For CUDA allocation failures
check competing processes and available VRAM, especially during MoR.
Any change to the model, data or optimization policy should start a new
comparison for all three arms.
