# SETUP.md — building the environment for a MoRE **language** run

For the exploratory 1.5B FineWeb-Edu comparison, use the
[A100 VM guide](SCALE_VM.md). This page covers the original WikiText runs.

Written for the machine that will actually run the canonical matrix (an 8 GB card).
Everything here has been executed on a 6 GB card; the only expected difference is
more VRAM headroom, which buys speed rather than a different protocol —
the protocol is **frozen** as of T-L7.1 and `batch_size 48` is one of the frozen
fields, not a value to re-pick for your card.

If a command below fails, **stop and report it** rather than working around it. Most of
these steps exist because a silent success would produce numbers that look fine and
aren't — see `changelog.md` for the specific cases.

---

## 0. What you are setting up

Two Python interpreters, deliberately:

| | used for | why separate |
|---|---|---|
| **CPU** — a plain Conda/system Python with `torch` CPU | every `test_*.py`, `run_correctness_suite.py` | the correctness gates must not depend on a GPU being present or on which GPU it is |
| **CUDA** — a venv with `torch==2.6.0+cu126` | training, timing, the seed matrix | the only place a run's numbers come from |

The exact versions this was developed against are recorded in `requirements.txt`
and, historically, in `ENVIRONMENT.md` (removed from the working tree; recoverable
from git history with `git log --all -- ENVIRONMENT.md`).

### If you already have one interpreter with both, skip sections 2 and 3

A single interpreter that has CUDA torch **and** everything in `requirements.txt`
serves both roles.

- **Use the full path to it.** A bare `python` that resolves to a different
  environment fails at `import torch` rather than quietly falling back to CPU --
  which is the good direction, but only if you notice.
- **Check the torch version against the gate baseline.** The
  `TOTAL 356 356 0 0` gate baseline was established on torch 2.6.0. A different
  count on another version is **not automatically a regression** -- diagnose it as
  a version difference before treating it as a code defect, and record which one
  it was. Anything else and you will "fix" a working codebase to match a number
  from a different torch.

---

## 1. Clone the repository

```bash
git clone <the-anonymised-artifact-url>
```

```bash
cd MoRE && git checkout claude/english-language-dataset-migration-92946e
```
```

## 2. CPU interpreter (the gates)

Any Python 3.12 with `torch` (CPU build), `numpy`, `scipy`, `datasets`, `tokenizers`,
`nltk`, `wandb`, `matplotlib`, `scikit-learn`. If you have Anaconda, its base
environment plus `pip install datasets tokenizers nltk wandb` is enough.

Confirm it, and note the path you used — call it `PY_CPU`:

```bash
python -c "import torch, numpy, scipy, datasets, tokenizers, nltk, wandb; print(torch.__version__, torch.cuda.is_available())"
```

`torch.cuda.is_available()` printing `False` here is **correct** — this interpreter is
the CPU one.

## 3. CUDA interpreter (the runs)

Built with `--system-site-packages` on purpose, so `numpy`/`scipy`/`datasets`/`nltk`
come from the base install and **only torch differs**. Two independent copies of numpy
is how a metric ends up computed by two slightly different libraries.

```bash
python -m venv --system-site-packages .venv_cuda
```

Then install CUDA torch **over** the inherited CPU torch. The
`--ignore-installed torch` is the step most often got wrong — without it pip sees the
inherited CPU torch, decides the requirement is satisfied, and you get a venv that
silently trains on CPU at ~1/40 the speed:

```bash
.venv_cuda/Scripts/python.exe -m pip install --ignore-installed torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
```

(On Linux/macOS the path is `.venv_cuda/bin/python`.)

Verify — this must print `True` and name your GPU:

```bash
.venv_cuda/Scripts/python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 4. The nltk tagger (needed only to rebuild the POS lookup)

```bash
python -c "import nltk; nltk.download('averaged_perceptron_tagger_eng')"
```

nltk 3.9 renamed this resource; the older `averaged_perceptron_tagger` will **not**
satisfy it, and `PerceptronTagger()` raises `LookupError` if it is missing.

## 5. Rebuild the dataset

`data/lang/**/*.npy` is **not** in git — 269 MB for the canonical corpus, and it is
fully reproducible from the tracked `tokenizer.json` plus the HF revision pinned in
`dataset_meta.json`. `token_family.npy` **is** tracked (8 KB) because it needs a
specific nltk model to reproduce.

Dev corpus first (~2 minutes) — it is the fast path for checking the pipeline works:

```bash
python data/lang/build_language_dataset.py --corpus wikitext-2 --stage all --cache_dir data/lang/_hf_cache
```

Then the canonical corpus. This downloads ~540 MB and takes ~10 minutes total (fetch,
then a 171 s tokenizer fit, then a 195 s encode):

```bash
python data/lang/build_language_dataset.py --corpus wikitext-103 --stage all --cache_dir data/lang/_hf_cache
```

The trivial floors and the frequency-decile/count artifacts, both corpora:

```bash
python data/lang/build_baseline_floors.py --corpus wikitext-2 && python data/lang/build_baseline_floors.py --corpus wikitext-103
```

```bash
python data/lang/build_depth_deciles.py --corpus wikitext-2 && python data/lang/build_depth_deciles.py --corpus wikitext-103
```

```bash
python data/lang/build_shuffled_control.py --corpus wikitext-2 && python data/lang/build_shuffled_control.py --corpus wikitext-103
```

**Do not run two of these concurrently on the same corpus.** They read-modify-write one
`dataset_meta.json`; running the floors and the family lookup at the same time once
erased all four floor keys with no error at all.

`token_family.npy` is tracked, so you should not need `build_family_lookup.py`. If you
do rebuild it (~19 min on 6 cores), use `--workers` and expect the hash to match only
if your nltk model version matches.

## 6. Verify the rebuild reproduced the tracked dataset

This is the step that makes everything after it trustworthy:

```bash
python code/test_language_data.py
```

Expect **`0 failed`**. The suite checks the `.npy` files you just built against the
SHA-256 values recorded in the tracked manifest, so a pass means your corpus is
byte-identical to the one every number in `TASKS_LANGUAGE.md` was measured on. A hash
mismatch is a **STOP**: report it with the corpus name and the two hashes.

## 7. Run every gate

```bash
python code/run_correctness_suite.py
```

Must print `TOTAL 356 356 0 0` and `CORRECTNESS SUITE: ALL GATES PASS`. **Any other
count is a STOP** — do not proceed, do not "fix" the count, report the actual output.
Takes ~4 minutes and launches two real 1-epoch arithmetic training runs.

```bash
python code/test_lang_causality.py && python code/test_lang_heads.py && python code/test_lang_recursion.py && python code/test_language_families.py && python code/test_language_task_axis.py
```

Expected: `22`, `47`, `17`, `114`, `79` passed, `0 failed` throughout (one skip each in
`test_lang_heads` and `test_language_families`, both corpus-availability skips).

Then the route-persistence suite, which is the one that checks MoRE is MoRE:

```bash
python code/test_route_persistence.py
```

Expected `37 passed, 0 failed, 0 skipped`. It runs the same randomly-initialised model
twice, once per persistence mode, and asserts the token keeps its depth-1 expert at all
seven depths under `per_token` while the legacy `per_step` control still re-routes. If
a *control* check fails, the `per_token` result next to it has stopped being evidence —
read the file's docstring before touching anything. No GPU, no training, ~10 s.

Then the two Phase L-7 suites, which check the frozen protocol rather than the code:

```bash
python code/test_language_spec_freeze.py && python code/test_language_gate_l6_l7.py
```

Expected: `64 passed, 0 failed, 0 skipped` and `28 passed, 0 failed, 0 skipped`. The
second one prints the three arms' parameter-count table — **MoRE must be 5,584,908**.
If it is not, the arms are not budget-matched and nothing downstream means anything.
The first one pins `spec_version` to the exact string `L7.2-TLX.12-route-persistence`;
if it fails there, someone amended `canonical_spec_language.json` without recording the
amendment, which is the one thing that file exists to prevent.

Finally the reporting path, which is worth running **before** the matrix rather than
after it:

```bash
python code/test_language_export.py
```

Expected `60 passed, 0 failed, 0 skipped`. It builds 15 fixture runs from the newest
real language `metrics.json` on disk and puts them through the real exporter, so it
proves the aggregation command works *before* 39 GPU-hours depend on it. If it
**skips** everything, you have no finished language run to borrow a key set from —
do `--smoke` (§9) first and re-run.

## 8. W&B — settle this BEFORE the first canonical run

An unconfigured W&B kills the run in `wandb.init` **after** the run directory has been
created, leaving a `config.json` and `resolved_config.json` with no `metrics.json`.
That already happened once here. Pick one:

```bash
wandb login
```

or, to skip W&B entirely (fine for calibration, and what was used for every smoke run):

```bash
export WANDB_MODE=offline
```

If you go offline, also set `WANDB_DIR` to somewhere **outside** the repo so no
`wandb/` directory lands in the tree.

## 9. Your first language run

Do **not** hand-write a `train.py` command. There is one entry point, and it checks
everything that can be wrong before it spends a GPU-hour:

```bash
python code/run_language_matrix.py --preflight
```

That verifies CUDA is genuinely usable (it runs a real matmul, not just
`is_available()`), the corpus is built, the POS lookup exists, the spec is frozen, the
frozen config is **accepted by the proxy guard on all three arms**, W&B is settled,
and there is disk room for 15 checkpoints. It refuses rather than warns. ~15 seconds.

Then prove the machine can actually train, on the dev corpus, in about ten minutes:

```bash
python code/run_language_matrix.py --smoke
```

That run is stamped `langB_smoke` and **cannot** contaminate the matrix — wikitext-2
carries its own `dataset_version`, so the guard would refuse it as canonical even if
the label were wrong. Run it from the repo root; the runner resolves the config path
itself.

What a correct start looks like:

```text
[Dataset] MoRELanguageDataset(wikitext-2/train: 10,527 blocks x 256 tokens, V=8192, lang-wikitext-2-bpe8192-len256-9f870794)
[Dataset] floor = 5.398304166059712 nats/token (bigram, T-L2.5)
[Model] Total parameters: 5,584,908
[Train] task=language: the confusion diagonal is published as val/routing_agreement_with_pos
[Train] halting: ponder_weight=0.001, supervision=OFF (pure ACT)
```

`5,584,908` must match exactly for MoRE. If your parameter count differs, something in
the config resolved differently and the arms are no longer budget-matched — stop and
report it.

The language matrix is complete. See [the run list](results/language/results.json) and [study status](RESEARCH_STATE.md).
A hand-written `train.py` command is still possible and still works, but the two
flags easiest to forget — `--config code/config_language.json` and
`--experiment_group canonical_lang_b` — fail *quietly*: without the second, the run
completes, writes a full directory, is stamped `exploratory`, and is then silently
absent from the results table.

---

## Things that will bite, and what they mean

| symptom | cause |
|---|---|
| `ModuleNotFoundError: No module named 'torch'` on the CUDA machine | the bare `python` was used; only `python` has torch (§0) |
| `config.json not found` | `train.py` was run from the repo root instead of inside `code/` — or just use `run_language_matrix.py`, which resolves the path itself |
| `torch.cuda.is_available()` is `False` in `.venv_cuda` | the `--ignore-installed torch` step was skipped |
| the guard says `experiment_group=exploratory` on a run you meant to be canonical | `--experiment_group canonical_lang_b` was omitted; this fails **quietly** and the run is then absent from the results table |
| `LookupError: averaged_perceptron_tagger_eng` | step 4 not done |
| `FileNotFoundError: .../train.npy` | step 5 not done for that corpus |
| `data.seq_len = N but ... was packed at seq_len = 256` | the corpus on disk was built at a different length; repack or drop the override |
| a hash mismatch in `test_language_data.py` | **STOP** — your corpus is not the one the numbers were measured on |
| `UsageError: No API key configured` | step 8 |
| `ValueError: path is on mount 'C:', start on mount 'D:'` | a path argument crossed drives; report it, this class of bug has bitten twice |
| CUDA OOM on the MoR arm | do **not** lower `batch_size` — it is a frozen protocol field and changing it makes the run non-canonical. 48 peaks at a measured 5,342 MiB, so an 8 GB card has room; report the actual failure instead |
| `code/seed_stats.py` prints instructions and exits 2 | it is a library with no CLI; use `export_results.py --task language`. Before T-L10.0 it exited 0 printing nothing |
| the exporter wrote 15 rows of MSE into `results/` | `--task language` was omitted, so it exported the arithmetic matrix; language output goes to `results/language/` |
| `CONSISTENCY FAILURE ... admitted rows span 2 values of code_git_commit` | the matrix was split across a `git pull`. Pull before you start and not again until the 15 runs are done |
