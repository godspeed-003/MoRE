"""One shared dataset and three sequential, restartable exploratory language runs."""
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


def design(smoke, cuda):
    raw = json.loads(s.DEFAULT.read_text(encoding="utf8"))
    if smoke:
        raw["model"].update(d_model=64, n_heads=4, num_blocks=2, max_depth=3)
        raw["data"].update(seq_len=32, validation_tokens=33)
        raw["training"].update(precision="bf16" if cuda else "fp32", accumulation=2,
                               warmup_updates=2, log_every=1, save_every=3, eval_every=5)
    configs = {a: s.resolve(raw, a) for a in s.ARMS}
    plans = {a: s.plan(cfg, smoke_epoch_tokens=77 if smoke else None)
             for a, cfg in configs.items()}
    ref = plans["more"]
    for plan in plans.values():
        if plan["epochs"] != 5 or any(plan[k] != ref[k] for k in (
                "target_tokens", "tokens_per_epoch", "tokens_per_update", "optimizer_updates")):
            raise ValueError("Every model needs the same five-epoch schedule")
        tolerance = .01 if smoke else .001
        if any(abs(plan[k]/ref[k] - 1) > tolerance for k in ("parameters", "non_embedding")):
            raise ValueError("Parameter match failed")
        if not smoke and abs(plan["parameters"]/1.5e9 - 1) > .001:
            raise ValueError("Expected 1.5B parameters")
    return raw, configs, plans


def corpus(work, train_tokens, val_tokens, smoke):
    source = sd.SOURCE if not smoke else dict(kind="synthetic-uniform-smoke", seed=42,
                                             vocab_size=sd.SOURCE["vocab_size"])
    root = work / "data" / ("smoke" if smoke else "fineweb-edu")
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
    for name in ("model", "scale", "scale_data", "scale_matrix", "seeding", "run_context", "config"):
        path = Path(__file__).with_name(name + ".py")
        h.update(path.read_text(encoding="utf8").encode("utf8"))
    return h.hexdigest()


def comparison(directory, state, configs):
    """Regenerate from completed, provenance-checked runs. Never rank a partial arm."""
    rows = []
    summary = {}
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
        history = metrics["epoch_history"]
        if (len(history) != 5 or metrics["tokens"] != cfg["training"]["target_tokens"]
                or metrics["val/task_loss"] != history[-1]["val/task_loss"]):
            raise ValueError(f"Missing final evaluation for {arm}")
        for epoch, data in enumerate(history, 1):
            if (data["epoch"] != epoch or data["tokens"] != epoch * cfg["training"]["tokens_per_epoch"]
                    or data["step"] != epoch * cfg["training"]["updates_per_epoch"]):
                raise ValueError(f"Wrong epoch boundary for {arm}")
            row = dict(architecture=arm, parameters=params, run=entry["id"], seed=cfg["provenance"]["seed"])
            for k in ("epoch", "step", "tokens", "val/task_loss", "val/perplexity",
                      "val/bits_per_token", "val/exit_N", "val/forced_exit_rate",
                      "val/attention_passes", "val/entropy_term", "val/switch_aux_term",
                      "best_val_loss", "best_step", "perf/gpu_peak_alloc_gib"):
                row[k] = data.get(k, "N/A")
            rows.append(row)
        summary[arm] = rows[-1]
    if rows:
        tmp = directory / "epochs.tsv.partial"
        with tmp.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        sd.publish(tmp, directory / "epochs.tsv")
    report = dict(complete=len(summary) == len(s.ARMS), dataset=state["protocol"]["dataset"],
                  group=state["protocol"]["group"], final_epoch=summary)
    sd.save_json(directory / "comparison.json", report)
    return report


def run(work, *, seed=42, smoke=False, cuda=False, plan_only=False, max_updates=None):
    work = Path(work)
    raw, configs, plans = design(smoke, cuda)
    print(json.dumps(plans, indent=2), flush=True)
    if plan_only:
        return plans
    if not smoke and not cuda:
        raise ValueError("The 1.5B matrix requires CUDA")
    device = torch.device("cuda" if cuda else "cpu")
    s.check_device(configs["more"], plans["more"], device)
    if smoke:
        torch.set_num_threads(2)
    label = ("smoke-" + device.type) if smoke else "fineweb-edu"
    group = "scale_smoke_" + device.type if smoke else "scale_language_exploratory"
    directory = work / f"{label}-seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(work / "matrix.lock"), timeout=0):
        if not smoke and shutil.disk_usage(work).free < 120 * 2**30:
            print("Check disk space. Allow 120 GiB free on a fresh run including atomic saves.")
        streams, digest, source = corpus(work, plans["more"]["tokens_per_epoch"],
                                         raw["data"]["validation_tokens"], smoke)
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
            done = data["tokens"] == plan["target_tokens"]
            entry.update(status="complete" if done else "running", step=data["step"], tokens=data["tokens"])
            sd.save_json(path, state)
            report = comparison(directory, state, configs)
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
            if max_updates is not None:
                max_updates -= data["step"] - cfg["provenance"]["resumed_at_update"]
                if max_updates <= 0:
                    break
        print("Matrix", "complete" if report["complete"] else "paused", directory, flush=True)
        return report
