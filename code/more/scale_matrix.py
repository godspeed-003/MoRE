"""Shared-data, restartable exploratory language matrices.

``run`` is the one-seed primitive.  ``run_study`` is the study entry point: it
keeps the frozen five-seed protocol (42--46), gives every seed the same packed
corpus, and writes a seed-level table plus a mean/std summary only after all
five seeds and all three architectures are complete.
"""
import csv
import gc
import hashlib
import json
from pathlib import Path
import shutil

from filelock import FileLock
import numpy as np
import torch

from . import scale as s
from . import scale_data as sd
from .flops import set_budgets, validate_progress


DEFAULT_SEEDS = (42, 43, 44, 45, 46)


def design(smoke, cuda, iso_flops=False):
    raw = json.loads(s.DEFAULT.read_text(encoding="utf8"))
    if smoke:
        raw["model"].update(d_model=64, n_heads=4, num_blocks=2, max_depth=3)
        raw["data"].update(seq_len=32, validation_tokens=33)
        # The fixture deliberately keeps several short epochs so the smoke
        # test exercises epoch-boundary validation and restart repair.  The
        # real scale protocol below is one pass over the full corpus.
        raw["training"].update(epochs=5, precision="bf16" if cuda else "fp32", accumulation=2,
                               warmup_updates=2, log_every=1, save_every=3, eval_every=5)
    fixture_tokens = 77 if smoke else None
    if smoke and iso_flops:
        # Many small updates keep the budget granularity visible. Leave a
        # short final sequence to check the one-pass cost calculation.
        raw["training"].update(epochs=1, accumulation=1, log_every=10, save_every=40)
        fixture_tokens = 80 * raw["data"]["seq_len"] + 13
    configs = {a: s.resolve(raw, a) for a in s.ARMS}
    plans = {a: s.plan(cfg, smoke_epoch_tokens=fixture_tokens)
             for a, cfg in configs.items()}
    ref = plans["more"]
    expected_epochs = 5 if smoke and not iso_flops else 1
    for plan in plans.values():
        if plan["epochs"] != expected_epochs or any(plan[k] != ref[k] for k in (
                "target_tokens", "tokens_per_epoch", "tokens_per_update", "optimizer_updates")):
            raise ValueError(f"Every model needs the same {expected_epochs}-epoch schedule")
        tolerance = .01 if smoke else .001
        if any(abs(plan[k]/ref[k] - 1) > tolerance for k in ("parameters", "non_embedding")):
            raise ValueError("Parameter match failed")
        if not smoke and abs(plan["parameters"]/1.5e9 - 1) > .001:
            raise ValueError("Expected 1.5B parameters")
    if iso_flops:
        # One MoE pass caps the shared compute. Other arms may reach the
        # target earlier and stop at different positions on the same stream.
        set_budgets(configs, plans, intervals=4)
    return raw, configs, plans


def corpus(work, train_tokens, val_tokens, smoke, iso_flops=False):
    source = sd.SOURCE if not smoke else dict(kind="synthetic-uniform-smoke", seed=42,
                                             vocab_size=sd.SOURCE["vocab_size"])
    fixture = "smoke-iso-flops" if iso_flops else "smoke"
    root = work / "data" / (fixture if smoke else "fineweb-edu")
    manifest = root / "manifest.json"
    if not manifest.exists():
        if smoke:
            root.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(source["seed"])
            counts = dict(train=train_tokens+1, val=val_tokens+1)
            hashes = {}
            for key, n in counts.items():
                path = root / (key + ".bin")
                rng.integers(0, source["vocab_size"], n, dtype="<u2").tofile(path)
                hashes[key] = sd.file_hash(path)
            sd.save_json(manifest, dict(spec=dict(source=source, limits=counts), counts=counts,
                                        sha256=hashes))
        else:
            sd.prepare(root, train_tokens, val_tokens)
    streams, digest = sd.open_streams(root, train_tokens, val_tokens, source=source)
    return streams, digest, source


def engine_digest():
    h = hashlib.sha256()
    for name in ("model", "scale", "scale_data", "scale_matrix", "flops", "seeding", "run_context", "config"):
        path = Path(__file__).with_name(name + ".py")
        h.update(path.read_text(encoding="utf8").encode("utf8"))
    return h.hexdigest()


def label_for(smoke, cuda, iso_flops):
    name = "smoke-" + ("cuda" if cuda else "cpu") if smoke else "fineweb-edu"
    return name + ("-iso-flops" if iso_flops else "")


def comparison(directory, state, configs):
    """Regenerate from completed, provenance-checked runs. Never rank a partial arm."""
    rows = []
    summary = {}
    iso_flops = "compute_budget" in configs["moe"]
    key = "final_budget" if iso_flops else "final_epoch"
    for arm, entry in state["runs"].items():
        if entry["status"] != "complete":
            continue
        root = directory / "runs" / entry["id"]
        cfg = configs[arm]
        metrics = json.loads((root / "metrics.json").read_text())
        saved = json.loads((root / "resolved_config.json").read_text())
        params = state["protocol"]["plans"][arm]["parameters"]
        if (s.config_hash(saved) != s.config_hash(cfg)
                or saved["provenance"]["seed"] != cfg["provenance"]["seed"]
                or saved["provenance"]["total_params"] != params
                or saved["provenance"]["experiment_id"] != entry["id"]
                or not all((root / f).is_file() for f in ("checkpoint.pt", "latest.pt", "results.tsv"))):
            raise ValueError(f"Incomplete or incompatible run for {arm}")
        plan = state["protocol"]["plans"][arm]
        if iso_flops:
            history = metrics["compute_history"]
            budget = cfg["compute_budget"]
            validate_progress(metrics, history, budget)
            if (not metrics["compute/target_reached"] or entry["tokens"] != metrics["tokens"]
                    or entry["step"] != metrics["step"]
                    or (arm == "moe" and (metrics["tokens"] != plan["target_tokens"]
                                         or metrics["compute/flop_overshoot"] != 0))):
                raise ValueError(f"Invalid compute endpoint for {arm}")
        else:
            history = metrics["epoch_history"]
            if len(history) != plan["epochs"] or metrics["tokens"] != plan["target_tokens"]:
                raise ValueError(f"Incomplete epochs for {arm}")
        if metrics["val/task_loss"] != history[-1]["val/task_loss"]:
            raise ValueError(f"Missing final evaluation for {arm}")
        for epoch, data in enumerate(history, 1):
            if data["tokens"] != s.tokens_at(plan, data["step"]):
                raise ValueError(f"Wrong token offset for {arm}")
            if not iso_flops and (data["epoch"] != epoch or data["step"] != epoch * plan["updates_per_epoch"]):
                raise ValueError(f"Wrong epoch boundary for {arm}")
            row = dict(architecture=arm, parameters=params, run=entry["id"], seed=cfg["provenance"]["seed"])
            for k in ("epoch", "step", "tokens", "val/task_loss", "val/perplexity",
                      "val/bits_per_token", "val/exit_N", "val/forced_exit_rate",
                      "val/attention_passes", "val/entropy_term", "val/switch_aux_term",
                      "best_val_loss", "best_step", "perf/gpu_peak_alloc_gib"):
                row[k] = data.get(k, "N/A")
            if iso_flops:
                row.update({k: v for k, v in data.items() if k.startswith("compute/")})
                row["compute/budget_fraction"] = epoch / budget["intervals"]
                row["perf/post_warmup_tokens_sec"] = data.get("perf/post_warmup_tokens_sec", "N/A")
            rows.append(row)
        summary[arm] = rows[-1]
    _write_tsv(directory / ("milestones.tsv" if iso_flops else "epochs.tsv"), rows)
    report = dict(complete=len(summary) == len(s.ARMS), dataset=state["protocol"]["dataset"],
                  group=state["protocol"]["group"], configs=state["protocol"]["configs"])
    report[key] = summary
    if iso_flops:
        report["milestones"] = rows
    sd.save_json(directory / "comparison.json", report)
    return report


def run(work, *, seed=42, smoke=False, cuda=False, plan_only=False, max_updates=None,
        update_counter=None, iso_flops=False):
    work = Path(work)
    raw, configs, plans = design(smoke, cuda, iso_flops)
    print(json.dumps(plans, indent=2), flush=True)
    if plan_only:
        return plans
    if not smoke and not cuda:
        raise ValueError("The 1.5B matrix requires CUDA")
    device = torch.device("cuda" if cuda else "cpu")
    s.check_device(configs["more"], plans["more"], device)
    if smoke:
        torch.set_num_threads(2)
    label = label_for(smoke, cuda, iso_flops)
    group = "scale_smoke_" + device.type if smoke else "scale_language_exploratory"
    if iso_flops:
        group += "_iso_flops"
    directory = work / f"{label}-seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    # Independent seeds may run in separate processes/GPUs; serialize only
    # writes for this seed, and protect the shared data-preparation phase with
    # its own lock.
    with FileLock(str(work / f"matrix-seed{seed}.lock"), timeout=0):
        if not smoke and shutil.disk_usage(work).free < 120 * 2**30:
            print("Check disk space. Allow 120 GiB free on a fresh run including atomic saves.")
        # FineWeb shard download and tokenization can take much longer than an
        # hour. Other seed workers must wait for the shared corpus rather than
        # fail while the first worker is preparing it.
        with FileLock(str(work / "corpus.lock"), timeout=7 * 24 * 3600):
            streams, digest, source = corpus(work, plans["more"]["tokens_per_epoch"],
                                             raw["data"]["validation_tokens"], smoke, iso_flops)
        for arm in s.ARMS:
            s.stamp(configs[arm], plans[arm], seed, digest, source, group)
        protocol = dict(group=group, seed=seed, dataset=digest, plans=plans, engine=engine_digest(),
                        configs={a: s.config_hash(cfg) for a, cfg in configs.items()})
        path = directory / "matrix.json"
        if path.exists():
            state = json.loads(path.read_text())
            if state["protocol"] != protocol:
                raise ValueError("Changed code, configuration or corpus. Use the original or a new work directory.")
        else:
            state = dict(protocol=protocol, runs={})
            sd.save_json(path, state)
        report = comparison(directory, state, configs)
        for arm in s.ARMS:
            cfg = configs[arm]
            plan = plans[arm]
            entry = state["runs"].get(arm)
            if entry and entry["status"] == "complete":
                print("Already complete", arm, flush=True)
                continue
            if not entry:
                ctx = s.RunContext.create(raw, cfg, runs_root=str(directory / "runs"), tee_stdout=False)
                entry = state["runs"][arm] = dict(id=ctx.experiment_id, status="running")
                sd.save_json(path, state)
            else:
                root = directory / "runs" / entry["id"]
                previous = json.loads((root / "resolved_config.json").read_text())
                if (s.config_hash(previous) != s.config_hash(cfg)
                        or previous["provenance"]["seed"] != seed
                        or previous["provenance"]["experiment_id"] != entry["id"]):
                    raise ValueError(f"Unexpected run identity for {arm}")
                cfg["provenance"] = previous["provenance"]
                ctx = s.RunContext(entry["id"], str(root), cfg, group)
            latest = Path(ctx.dir) / "latest.pt"
            if not latest.exists() and (entry.get("step") or (latest.parent / "checkpoint.pt").exists()):
                raise FileNotFoundError(f"Recover the missing training state at {latest}")
            with ctx:
                ctx.open_log(append=True)
                data = s.train(cfg, ctx, streams, device, plan, latest if latest.exists() else None,
                               stop_after=max_updates)
            done = data["compute/target_reached"] if iso_flops else data["tokens"] == plan["target_tokens"]
            updates_used = data["step"] - cfg["provenance"]["resumed_at_update"]
            if update_counter is not None:
                update_counter[0] += updates_used
            entry.update(status="complete" if done else "running", step=data["step"], tokens=data["tokens"])
            sd.save_json(path, state)
            report = comparison(directory, state, configs)
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
            if max_updates is not None:
                max_updates -= updates_used
                if max_updates <= 0:
                    break
        print("Matrix", "complete" if report["complete"] else "paused", directory, flush=True)
        return report


def _write_tsv(path, rows):
    """Publish a non-empty TSV atomically, preserving the metric values."""
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), delimiter="\t", restval="N/A")
        writer.writeheader()
        writer.writerows(rows)
    sd.publish(tmp, path)


def seed_sensitivity(work, rows, *, label):
    """Summarize paired architecture gaps on all seeds and all leave-one-out sets.

    This is a descriptive fragility check, not a second hypothesis test: each
    architecture pair uses exactly the same retained seeds in each row.
    """
    arms = tuple(s.ARMS)
    by_seed = {}
    for row in rows:
        by_seed.setdefault(int(row["seed"]), {})[row["architecture"]] = float(
            row["val/task_loss"])
    if (not by_seed or any(set(values) != set(arms) for values in by_seed.values())
            or set(by_seed) != set(DEFAULT_SEEDS)):
        return None

    pairs = ((arms[0], arms[1]), (arms[0], arms[2]), (arms[1], arms[2]))
    rows_out = []
    full_lower = {}
    exclusions = (None, *DEFAULT_SEEDS)
    for excluded in exclusions:
        retained = [seed for seed in DEFAULT_SEEDS if seed != excluded]
        arm_means = {arm: float(np.mean([by_seed[seed][arm] for seed in retained]))
                     for arm in arms}
        winner = min(arms, key=arm_means.__getitem__)
        for a, b in pairs:
            diffs = [by_seed[seed][a] - by_seed[seed][b] for seed in retained]
            mean = float(np.mean(diffs))
            if excluded is None:
                full_lower[(a, b)] = a if mean < 0 else b if mean > 0 else "tie"
            rows_out.append({
                "excluded_seed": "none" if excluded is None else excluded,
                "seeds_used": len(retained),
                "best_architecture_by_mean": winner,
                "architecture_a": a,
                "architecture_b": b,
                "full_data_lower_loss": full_lower.get((a, b), "pending"),
                "mean_val_task_loss_a": float(np.mean([by_seed[x][a] for x in retained])),
                "mean_val_task_loss_b": float(np.mean([by_seed[x][b] for x in retained])),
                "paired_delta_a_minus_b": mean,
                "paired_delta_sd": float(np.std(diffs, ddof=1)),
                "lower_loss_architecture": a if mean < 0 else b if mean > 0 else "tie",
                "same_direction_in_every_seed": all(x < 0 for x in diffs) or all(x > 0 for x in diffs),
                "pairwise_direction_matches_full": full_lower.get((a, b), "pending") ==
                    (a if mean < 0 else b if mean > 0 else "tie"),
            })
        if excluded is None:
            overall_winner = winner
            all_winners = [(excluded, winner)]
        else:
            all_winners.append((excluded, winner))
    path = Path(work) / f"{label}-seed-sensitivity.tsv"
    _write_tsv(path, rows_out)
    return dict(path=str(path), best_architecture_full=overall_winner,
                best_architecture_by_exclusion={
                    str(seed): winner for seed, winner in all_winners[1:]},
                best_architecture_stable=all(winner == overall_winner
                                             for _, winner in all_winners[1:]),
                all_pairwise_directions_stable=all(
                    row["pairwise_direction_matches_full"] for row in rows_out[3:]))


def study_summary(work, reports, seeds, *, smoke=False, cuda=False, iso_flops=False):
    """Write the cross-seed records and, only when complete, mean/std summary."""
    work = Path(work)
    label = label_for(smoke, cuda, iso_flops)
    key = "final_budget" if iso_flops else "final_epoch"
    final_rows = []
    datasets = set()
    for seed in seeds:
        report = reports.get(seed) or {}
        if report.get("dataset") is not None:
            datasets.add(report["dataset"])
        for arm, values in (report.get(key) or {}).items():
            row = {"seed": seed, "architecture": arm}
            row.update(values)
            final_rows.append(row)
    if len(datasets) > 1 or len({json.dumps(r.get("configs"), sort_keys=True) for r in reports.values()}) > 1:
        raise ValueError("Cannot compare seeds with different datasets or configurations")
    if iso_flops and len({r["compute/flop_target"] for r in final_rows}) > 1:
        raise ValueError("Cannot compare different FLOP budgets")
    final_rows.sort(key=lambda row: (int(row["seed"]), row["architecture"]))
    _write_tsv(work / (label + "-seeds.tsv"), final_rows)

    reports_complete = (tuple(seeds) == DEFAULT_SEEDS and
                        all((reports.get(seed) or {}).get("complete") for seed in seeds))
    rows_complete = (len(final_rows) == len(seeds) * len(s.ARMS) and
                     all({row["architecture"] for row in final_rows
                          if int(row["seed"]) == seed} == set(s.ARMS) for seed in seeds))
    complete = reports_complete and rows_complete
    if reports_complete and not rows_complete:
        raise ValueError("Seed reports claim completion but the 15 final architecture records are incomplete")
    summary_rows = []
    if complete:
        for arm in s.ARMS:
            arm_rows = [row for row in final_rows if row["architecture"] == arm]
            def numbers(key):
                return [float(row[key]) for row in arm_rows
                        if row.get(key) not in (None, "N/A")]
            task = numbers("val/task_loss")
            ppl = numbers("val/perplexity")
            bpt = numbers("val/bits_per_token")
            summary_rows.append({
                "architecture": arm,
                "seeds": len(arm_rows),
                "parameters": arm_rows[0]["parameters"],
                "val_task_loss_mean": float(np.mean(task)),
                "val_task_loss_std": float(np.std(task, ddof=1)),
                "val_perplexity_mean": float(np.mean(ppl)),
                "val_perplexity_std": float(np.std(ppl, ddof=1)),
                "val_bits_per_token_mean": float(np.mean(bpt)),
                "val_bits_per_token_std": float(np.std(bpt, ddof=1)),
            })
            if iso_flops:
                summary_rows[-1].update(
                    flop_target=arm_rows[0]["compute/flop_target"],
                    max_overshoot_pct=100 * max(numbers("compute/flop_overshoot")) / arm_rows[0]["compute/flop_target"],
                    tokens_mean=float(np.mean(numbers("tokens"))),
                    tokens_std=float(np.std(numbers("tokens"), ddof=1)))
        if iso_flops:
            _write_tsv(work / (label + "-milestones.tsv"),
                       [row for seed in seeds for row in reports[seed]["milestones"]])
        _write_tsv(work / (label + "-summary.tsv"), summary_rows)
        sensitivity = seed_sensitivity(work, final_rows, label=label)
    else:
        sensitivity = None

    result = dict(complete=complete, seeds=list(seeds), completed_seeds=[seed for seed in seeds
                 if (reports.get(seed) or {}).get("complete")], datasets=sorted(datasets),
                  final_rows=len(final_rows), summary_written=bool(summary_rows),
                  seed_sensitivity=sensitivity,
                  seed_table=str(work / (label + "-seeds.tsv")),
                  summary_table=str(work / (label + "-summary.tsv")) if summary_rows else None)
    sd.save_json(work / (label + "-study.json"), result)
    return result


def run_study(work, *, seeds=DEFAULT_SEEDS, smoke=False, cuda=False,
              plan_only=False, max_updates=None, allow_subset=False, iso_flops=False):
    """Run all canonical seeds against one corpus and aggregate final metrics.

    ``max_updates`` is a global additional-update budget across seeds.  This is
    useful for a controlled interruption test; a normal study omits it.
    """
    seeds = tuple(int(seed) for seed in seeds)
    if len(seeds) != len(set(seeds)) or any(seed not in DEFAULT_SEEDS for seed in seeds):
        raise ValueError(f"Study seeds must be a subset of {DEFAULT_SEEDS} without duplicates")
    if not seeds:
        raise ValueError("At least one study seed is required")
    if plan_only:
        return run(work, seed=seeds[0], smoke=smoke, cuda=cuda, plan_only=True, iso_flops=iso_flops)
    if not smoke and seeds != DEFAULT_SEEDS and not allow_subset:
        raise ValueError(f"The real comparison requires all canonical seeds {DEFAULT_SEEDS}")
    reports = {}
    remaining = max_updates
    for seed in seeds:
        if remaining is not None and remaining <= 0:
            break
        updates_used = [0]
        reports[seed] = run(work, seed=seed, smoke=smoke, cuda=cuda,
                            max_updates=remaining, update_counter=updates_used, iso_flops=iso_flops)
        if remaining is not None:
            remaining -= updates_used[0]
    if allow_subset and seeds != DEFAULT_SEEDS:
        result = dict(worker_complete=(len(reports) == len(seeds) and
                                       all(r.get("complete") for r in reports.values())),
                      worker_seeds=list(reports))
        print("Seed worker", "complete" if result["worker_complete"] else "paused",
              list(reports), Path(work), flush=True)
        return result
    result = study_summary(work, reports, seeds, smoke=smoke, cuda=cuda, iso_flops=iso_flops)
    if remaining is not None:
        result["remaining_updates"] = max(0, remaining)
        label = label_for(smoke, cuda, iso_flops)
        sd.save_json(Path(work) / f"{label}-study.json", result)
    print("Study", "complete" if result["complete"] else "paused", Path(work), flush=True)
    return result
