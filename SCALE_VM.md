# Train MoE, MoR and MoRE on one A100

From the extracted package or the root of the `scaled` checkout on the VM,
run this command with a writable persistent volume mounted at `/mnt/persistent`.

```bash
python3 run_scale.py --vm --work-dir /mnt/persistent/more-scale
```

This starts **real training**. The launcher creates `.venv-scale` next to
itself, installs [the CUDA dependencies](requirements-scale.txt), checks
the GPU, downloads and packs the data once, then trains MoE, MoR and MoRE
in sequence for five epochs each. It defaults to seed 42. Use the same
command to resume. The default work directory is `scale-work/` beside
the script if you omit `--work-dir`. Run under a VM job manager or inside
`tmux` to survive SSH disconnects. No W&B account is required.

## Provision the VM

- Use Linux x86-64, Python 3.11 or 3.12 with venv and pip, and a current
  NVIDIA driver compatible with CUDA 12.6. Check that `nvidia-smi` sees the
  A100. With several GPUs visible the process uses the first one.
  The bundled setup installs PyTorch 2.6.0+cu126. Use `--current-env`
  only for a preconfigured environment with the dependencies installed.
- Prefer an **80 GB A100** and 64 GiB host RAM. FP32 parameters, gradients
  and two AdamW moments alone use about 22.37 GiB. BF16 autocast and block
  activation checkpointing reduce activation memory. The peak depends on
  learned halting and the 55,296-wide MoR FFN. Fit on a 40 GB A100 and
  full-scale throughput remain unverified.
- Allow at least **120 GiB free on persistent storage** per seed for
  approximately 11.19 GiB packed data, three 16.8 GiB restart states,
  three 5.6 GiB best models, temporary checkpoint replacements, logs
  and a temporary Parquet shard. Allow extra space for backups and
  roughly 20 GiB for Python packages and installation on the system disk.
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
python3 code/test_scale.py
```

The plan counts parameters on PyTorch's metadata device. The smoke run
uses synthetic IDs and roughly 3.65M parameters per model on CPU. The
two invocations pause just inside MoR and finish all 15 model-epochs.
Add `--cuda` to both smoke commands for a separate BF16 fixture.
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
tokens/s per arm the whole study takes about **104.3 GPU-days** before
overhead. Rates can differ substantially across arms and over training.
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

The budget applies the approximate [Chinchilla](https://arxiv.org/abs/2203.15556)
heuristic of 20 predictions per stored MoRE parameter to all three arms.
Each repeats the **same 6,005,099,640 training targets five times** in
the same order. That gives 30,025,498,200 predictions per arm and
90,076,494,600 across the three. Repetition and sparse recursive computation
limit what can be inferred from the dense scaling rule. Compute optimality
has yet to be established for this experiment.

Each epoch contains 45,815 updates of 64 × 2,048 targets plus one update of
35,960 targets (17 full sequences and one of length 1,144). Gradients are
weighted by target count. The 229,080 updates per arm share an AdamW
schedule with betas 0.9 and 0.95, weight decay 0.1 on matrices, gradient
norm clipping at 1, 2,000 warmup updates to 0.00025 and cosine decay to
0.000025. Balance and ponder penalties apply where the architecture uses
them. The latter ramps over 20% of training. Use validation cross-entropy
in nats per token for comparison. Total loss includes auxiliary terms.

## Progress and restart

Under the work directory, `data/fineweb-edu/` contains the packed streams,
shard progress and checksummed manifest. `fineweb-edu-seed42/` contains
the following outputs for the default seed.

| File | How to use it |
|---|---|
| `matrix.json` | Check the plans, corpus and code fingerprints, run IDs and completion state. |
| `runs/<id>/results.tsv` | Inspect every update, throughput, dispatch and validation. Missing values appear as N/A. |
| `runs/<id>/metrics.json`, `stdout.log` | Read the latest reported update and the console history. |
| `runs/<id>/config.json`, `resolved_config.json` | Reconstruct the source settings and actual arm, seed and data identity. |
| `runs/<id>/latest.pt` | Resume with weights, AdamW moments, update, target counts, epoch history and RNG state. |
| `runs/<id>/checkpoint.pt` | Load the weights at minimum measured validation CE. |
| `epochs.tsv`, `comparison.json` | Compare completed arms at epoch boundaries and at the fifth epoch. Expect 15 rows and `complete: true` at completion. |

Validation runs every 1,000 updates and at each epoch end. The launcher
replaces `latest.pt` every 500 updates, on validation and at a requested
update limit. A hard stop can lose work since the last completed save.
On restart it repeats an unfinished data shard or restores the committed
update, archives trailing TSV rows, repairs a pending best-model save and
skips finished arms. CUDA runs use a fixed seed with nondeterministic
kernels, so bitwise equality after restart is not guaranteed.

On a replacement VM, mount the **whole work directory** and use the same
package and seed. Recreate the virtual environment from the launcher
on the new machine. Keep `latest.pt`, the TSV and the best weights together.
If a checksum, identity or missing-file check fails, restore a consistent
snapshot or use a fresh work directory for a separate experiment. For
interrupted downloads rerun the command. For CUDA allocation failures
check competing processes and available VRAM, especially during MoR.
Any change to the model, data or optimization policy should start a new
comparison for all three arms.
