# The opdiff dataset — what it is, and why it is built this way

The generator is `make_opdiff_dataset_v4.py` for the current design;
`make_opdiff_dataset_v3.py` is kept alongside it because it is the record of
the ORIGINAL F operation, and the measurement on it is what justifies the
change (see "The F operation, and why it changed" at the end). This file
explains the data contract, and it is the reference for anyone reading a
metric that came out of a run.

```bash
python make_opdiff_dataset_v4.py --out opdiff_v4
python make_opdiff_dataset_v4.py --out opdiff_v4_smoke --train_rows_per_group 64 --eval_rows_per_group 64 --ood_rows_per_k 64
```

---

## Row design

**Row.** Each row packs 16 examples of 24 tokens each, or **384 tokens**.
Causal attention spans the whole row. A later example can attend to earlier
examples in the same group, including their answer tokens.

**One example (24 tokens, the same layout for every operation):**

```
[OP] k4 k3 k2 k1 k0  a3 a2 a1 a0  b3 b2 b1 b0  [SEP]  r7 r6 r5 r4 r3 r2 r1 r0  [EOS]
 0    1..5            6..9         10..13         14     15..22                  23
```

- `OP` — the operation token (19…36).
- `k4…k0` — the **iteration count of the F operation, in binary**, five tokens
  drawn from the two hex-digit tokens the model has already learned (`3` = '0',
  `4` = '1'). For every non-F operation the slot holds five NULL tokens (2),
  so the layout is identical for all operations.
- `a…`, `b…` — the two 16-bit operands, four hex digits each.
- `SEP` — the separator (0).
- `r7…r0` — the answer, eight hex digits.
- `EOS` — end of example (1).

**Group purity:** all 16 examples in a row use operations from the same group,
and rows never mix groups. A row is therefore a single well-defined difficulty.

**No group token in the input:** the router has to infer the difficulty from
the operation token (and, for F, from the k slot). The group is saved
separately, for analysis and for the reward/label side only — never as an
input feature.

**Loss mask:** it covers the answer digits and the EOS in each example
(`position % 24 ≥ 15`), so 9 of the 24 tokens of each example are scored and
**144 of the 384 per row**. `meta.json` stores the full mask; the engine
consumes `mask[1:]`, because the targets are `x[:, 1:]` and the mask is
indexed by the position whose value is predicted.

| group | operations in a row |
|---|---|
| E1 | AND, OR, XOR, NOT |
| E2 | SHL, SHR, REV, MIN, MAX |
| E3 | ADD, SUB |
| E4 | MUL |
| E5 | DIV, MOD |
| E6 | SORT, MEDIAN |
| E7 | F(k) for k in TRAIN_K, plus GCD |

For E7, each row uses a single sub-op **and a single k**, because mixing F1 and
F4 in one row would blur the per-row difficulty.

---

## Per-row labels, for your loss and your reward

Each split has these files:

| file | contents |
|---|---|
| `*_x.npy` | the tokens, shape `(rows, 384)`, uint8 |
| `*_group.npy` | the expert group, 1 to 7 |
| `*_diff.npy` | Nominal difficulty of 1–6 for E1–E6, 9 for GCD and `7 + log2(k)` for F. No supervised depth target was used. |
| `*_k.npy` | the exact iteration count `k` of the row, 0 when the row is not an F row. This is the label the compute-versus-k analysis is read against. |
| `*_sub.npy` | the op token for E7 and OOD rows, −1 otherwise |

The token vocabulary is **37**: SEP 0, EOS 1, NULL 2, the 16 hex digits
3…18, and the 18 operation tokens 19…36.

---

## The F operation, and why it changed

**The v3 design (kept for the record).** `f(x) = (x² + 12345) mod 4294967291`
on a 32-bit `x = A‖B`, applied k times. The answer is the final x as eight hex
digits. All counts share one F token. The five binary slots carry k.

**Why it had to change.** The first full-scale run (MoR at ffn_mult 4, the
full 294,000-row dataset, 3 epochs = 18,375 optimizer steps) measured the F
rows near chance on scored tokens with zero exact match even at k = 1.
That made v3 unsuitable for separating failure to learn one iteration from
failure to compose several. See T-OD.9–10 in [changelog.md](changelog.md).

**The v4 design.** The F operation is a per-nibble nonlinear recurrence over
the eight nibbles of the state `x = A‖B`:

```
d'_i = ((d_i XOR d_{(i+1) mod 8}) + 3) mod 16        (one iteration, i = 0..7)
```

applied k times. Each output nibble depends on two previous nibbles, a
256-case lookup for one iteration. The design aimed to make one iteration
learnable and to test whether depth grows with k. It does not establish
a lower bound of one network layer per iteration. The measured MoRE depth
varies little across the four seen k values.

The layout, loss mask, vocabulary, operation tokens, groups and label files
retain the v3 schema. The recurrence and the k lists changed. The loader
supports both versions. Evaluate each version separately.

---

## The OOD part — and the problem with it

The v4 matrix trained on **k = 1, 2, 3, 4**. The split names are inherited
from an earlier design. **Both held-out splits are beyond the training
range** in this study. See [the generator](make_opdiff_dataset_v4.py)
and `opdiff_v4/meta.json`.

| split | iteration counts |
|---|---|
| `ood_interp` | k = 5, the first length beyond the training range |
| `ood_extrap` | k = 6 and 7 |

**The flaw in the FIRST version of this split, and why it is not repeated
here.** v2 gave F3, F6 and F12 their own operation tokens. A token that never
appears in training has an embedding that is never trained, so no model could
know that "F3" means three iterations, and the accuracy on those rows would be
near chance for every architecture. The claim it was meant to test ("does the
router extrapolate to unseen iteration counts?") could not have been told apart
from "the model cannot do F at all". **In v3 and v4 there is ONE F operation
token and k is written out in the input**, so a held-out k is inferable from
trained tokens and the test is of a real capability.

**Observed result.** All arms scored near the 1/6 reference for random
digits and correct EOS on unseen k. Exact match was effectively zero.
See [the study summary](RESEARCH_STATE.md) and [audit](IJCNN_AUDIT.md).

**Caveats, and what to do about them.**

Read `val/accuracy_by_op/F<k>` and `val/exact_match_by_op/F<k>` for the
seen F examples before interpreting the held-out F-only splits. The overall
validation loss also covers the other operations. T-OD.10 dropped the
planned all-k calibration. A failure at the unseen counts alone cannot
identify whether the difficulty is reading k or carrying out the recurrence.

---

## Measured properties of the generated dataset

Full generation (`--train_rows_per_group 42000 --eval_rows_per_group 1000
--ood_rows_per_k 1000`):

| split | rows | what it is |
|---|---|---|
| train | 294,000 | 42,000 rows per group × 7 groups |
| val | 7,000 | 1,000 per group, disjoint inputs from train |
| test | 7,000 | 1,000 per group, disjoint from train and val |
| ood_interp | 1,000 | E7, k=5 |
| ood_extrap | 2,000 total | 1,000 each for k=6 and k=7 |

- **112,896,000 training tokens** (294,000 × 384), below WikiText-103's 134.7M.
- **vocabulary 37**, row length 384, example length 24, 16 examples per row.
- Generation takes about 10 seconds.
- 144 scored positions per row (9 per example × 16 examples).
- Verified over a 300-row sample per split: **0 wrong answers, 0 row-purity
  violations, 0 group violations**, and the decoded k always matched the
  label. Val and test do not overlap with train.
