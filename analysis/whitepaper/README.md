# MoRE white paper supplement

Read [the paper](../../output/pdf/MoRE_Metrics_White_Paper.pdf) and the [audit](../../IJCNN_AUDIT.md).
The ZIP contains the same analysis directory. CSVs use UTF-8 with BOM, sample SD and seed columns. Use the original run ID to join to checkpoints. A missing metric is unavailable and must never be substituted by zero.

## Files and denominators

- manifest.csv covers five seeds, three arms, three studies. Only language belongs to canonical_lang_b. Opdiff-v4 is exploratory. The earlier more6-v1 scalar experiment belongs to canonical_phase_b. Compare losses within a study only. epoch_loss.csv holds training and validation curves. Pilot validation was measured on even epochs.
- language_metrics.csv, opdiff_metrics.csv and pilot_metrics.csv retain recorded scalars and categories plus derived values. Each row identifies an architecture, a key, a status, valid sample size and five seeds. Means require five valid numbers. The status distinguishes disabled objectives, aliases documented below, one-expert or one-step quantities and legacy units. Strings have no numeric means. See [metric definitions](../../results_exp.md) for the historical contract.
- contrasts.csv gives unadjusted two-sided unpaired exact tests of final means. All 252 assignments include the observed one. Language quality uses four Holm slots at 0.05 including the unfilled trained control. The prior MoR vs MoE result was known at registration. The other tests are descriptive. subset_proxies.csv holds 45 distinct language runs, outside those tests. f025, f100, f400 correspond to 2.5%, 10%, 40%. Force margins are forced minus learned CE.
- family_scores.csv gives per-seed support, precision, recall and F1 under raw index and one-to-one matched assignments at the final epoch. Use family, not saved_label, for POS. Language and opdiff name raw accuracy val/routing_agreement_with_pos and val/routing_agreement_with_group. Only the pilot uses val/routing_accuracy. The Hungarian assignment maps family index to expert index, starting at 0. Cluster purity allows multiple experts per family. Collapse flags and assignments are categorical.
- routing_counts.json gives unnormalized validation counts at **best** checkpoints. Rows are families, columns are raw experts. For heatmaps reorder columns by assignment per seed, divide by each row sum, then average seeds. The replay reconstructs the first causal attention and router only. Of 20 models, 19 have best = last. Both diagonals match final metrics within one token in those 19. MoRE opdiff seed 46 peaked early. The pilot lacks saved cell counts.
- language_compute.json gives forward matrix FLOPs per **input** position. Count dense attention projections and both length-by-length products for every executed step, even where a fused kernel could skip masked work. FFNs and halt heads follow active positions. The router follows persistence, the tied projection and diagnostic probe run once. replay/exit_mean counts all positions. depth/mean omits each block's unscored last position. Neither number measures hardware utilization.

## Metric crosswalk

1. Compare val/task_loss (= val/loss). train/task_loss omits auxiliary terms. train/total_loss includes the weighted objective. Classification and family classification describe the pilot. Modern probe/family_ce reads detached states. Step routing is logged with zero weight. train/step_cls_ce may be absent. train/routing_balance_loss = train/aux_routing_loss = switch_aux_term minus entropy_term. Ratio is the absolute weighted contribution divided by task loss. train/halting_loss = train/ponder_cost before weighting. Supervised halting is off.
2. Language perplexity is exp(CE), bits per token is CE / ln(2), bigram improvement is reference minus CE. POS partition entropy describes label frequencies.
3. For a confusion matrix, raw accuracy is trace / total. Matching maximizes trace over permutations. Macro recall averages rows equally. Precision divides the matched cell by the column total, recall by the row total. AMI adjusts mutual information for chance.
4. Expert percentages refer to hard dispatches. Rank 1 is the busiest expert **within seed**. Soft entropy uses averaged probabilities. Normalize entropy by log(number of experts). Cosines measure parameter similarity.
5. halt/* and depth_dist/step_*_pct cover training. Forced exits include all capped exits. Early exits occur below the cap. Mean halt mass checks conservation. derived/epoch_exit_N reconstructs a mean from these percentages because train/avg_recursion_steps can be the last batch. val/avg_recursion_steps measures N + R. recursion/avg_depth_by_op and by_family use validation. The pilot alone has depth targets. Spearman compares ranks, without specifying direction of causation.
6. Tokens dispatched count active token-steps. Expert evaluations count FFN assignments, including repeated steps. Their ratio checks sparse top-1. Peak load is the worst observed dispatch fraction. experts_called_max counts distinct active experts at the busiest invocation. No capacity limit or noise was used. Router calls are per dispatch pass and are distinct from the number of assignments. A missing persistence field is legacy per-step behavior.
7. Epoch, throughput, CUDA allocated and reserved GiB describe the training environment. Language MoE and pilot legacy throughput_tokens_sec count items. derived/input_tokens_per_sec corrects current language MoE by ×256. The pilot has variable lengths. Training rates are not controlled inference timings.

## Rebuild from the MoRE checkout

Use Git history including f75c4f7 and a091514^, the saved runs and opdiff_v4 arrays. Original pilot configs predate the later path rewrite. Execute at repository root with Python 3.12, assertions enabled. The cached replay JSONs suffice for the last two commands. Optional replay requires PyTorch 2.6, NumPy, the original checkpoints and the manifest-matching WikiText array. Supply its directory through --wiki. The PDF uses ReportLab 4.4 with Segoe UI, Georgia and Consolas from Windows Fonts.

    python analysis/whitepaper/recover_routes.py --wiki data/lang/wikitext-103
    python analysis/whitepaper/language_compute.py --wiki data/lang/wikitext-103
    python analysis/whitepaper/evidence.py
    python analysis/whitepaper/build_paper.py

The last command refreshes tables and emits the PDF. Inputs and training artifacts remain untouched. The ZIP excludes run logs, weights, raw data, user directories and W&B stores. Offline logging does not guarantee the presence of a particular history in this checkout.
