"""Exploratory token-budget protocol for code/train.py scale.

Uses the same MoREModel blocks, tied embeddings, seeding and RunContext as
the small studies. No POS labels or family probe on FineWeb-Edu.
"""
import argparse
import copy
import csv
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .model import MoREModel
from .run_context import RunContext, RUNS_ROOT, config_hash
from .scale_data import SOURCE, batches, open_streams, prepare, publish, save_json
from .seeding import apply_seeding
from .flops import check_crossing, forward_breakdown, validate_progress

DEFAULT = Path(__file__).resolve().parents[1] / "config_scale_1p5b.json"
ARMS = ("moe", "mor", "more")


def resolve(raw, architecture=None):
    cfg = copy.deepcopy(raw)
    default = json.loads(DEFAULT.read_text())
    for group in ("model", "training", "data", "loss_weights"):
        if cfg[group].keys() != default[group].keys():
            raise ValueError(f"Invalid {group} fields")
    if cfg.keys() != default.keys() or cfg["protocol"] != "scale_language_v3":
        raise ValueError("Expected the exploratory scale_language_v3 protocol")
    cfg["task"] = "language"
    arm = cfg["architecture"] = architecture or cfg["architecture"]
    if arm not in ARMS:
        raise ValueError("Unknown architecture")
    m, t, d = cfg["model"], cfg["training"], cfg["data"]
    if d["vocab_size"] != SOURCE["vocab_size"]:
        raise ValueError("FineWeb-Edu packer uses the GPT-2 vocabulary")
    for n in [m[k] for k in m if k != "dropout"] + list(d.values()) + [
            t[k] for k in ("micro_batch", "accumulation", "eval_every", "save_every",
                           "log_every", "warmup_updates", "tokens_per_parameter", "epochs")]:
        if type(n) is not int or n <= 0:
            raise ValueError("Expected positive integer sizes and intervals")
    if m["d_model"] % m["n_heads"] or m["num_experts"] < 2 or m["max_depth"] < 2:
        raise ValueError("Invalid attention, expert or recursion dimensions")
    if t["precision"] not in ("fp32", "bf16") or not 0 < t["min_lr"] <= t["lr"]:
        raise ValueError("Invalid learning rate or precision")
    if not 0 <= m["dropout"] < 1 or not 0 <= t["weight_decay"] or not t["grad_clip"] > 0:
        raise ValueError("Invalid dropout, clipping or weight decay")
    if not all(type(t[k]) is bool for k in ("checkpoint_blocks", "deterministic")):
        raise ValueError("Expected boolean activation and determinism settings")
    lw = cfg["loss_weights"]
    if not 0 < lw["halting_warmup_fraction"] <= 1 or min(lw.values()) < 0:
        raise ValueError("Invalid loss weights")
    # Fix the budget from the same MoRE shape BEFORE converting to a baseline.
    m.update(routing_persistence="per_token", routing_mode="top1_sparse", router_noise="none")
    cfg["architecture"] = "more"
    t["reference_parameters"] = parameter_counts(cfg)[0]
    cfg["architecture"] = arm
    if arm == "mor":
        m["ffn_mult"] *= m["num_experts"]
        m["num_experts"] = 1
        lw["routing_balance"] = 0.
    if arm == "moe":
        m["max_depth"] = 1
        lw["halting"] = 0.
    if arm != "more":
        m["routing_persistence"] = "per_step"
    return cfg


class SingleExpert(torch.nn.Module):
    """A one-way softmax is always one. Give it no trainable parameters."""
    def forward(self, x):
        return x.new_zeros((len(x), 1))


class ScaleLM(MoREModel):
    """Same language trunk. Apply rematerialization around each shared block."""
    def __init__(self, cfg):
        d = cfg["data"]
        super().__init__(step_feat_dim=1, task="language", attention=True,
                         vocab_size=d["vocab_size"], max_seq_len=d["seq_len"], **cfg["model"])
        del self.family_probe
        for block in self.blocks:
            if cfg["architecture"] == "moe":
                # One fixed application. No learned decision to end recursion.
                block.fixed_depth = True
                block.expert_halt_heads = torch.nn.ModuleList()
            if cfg["architecture"] == "mor":
                block.moe_block.router = SingleExpert()
        self.remat = cfg["training"]["checkpoint_blocks"]

    def forward(self, x):
        mask = torch.ones_like(x, dtype=torch.bool)
        h = self.tok_embed(x) + self.pos_embed(torch.arange(x.size(1), device=x.device))
        sums = {}
        balance = ponder = 0.
        for block in self.blocks:
            if self.training and self.remat:
                result = checkpoint(block, h, mask, use_reentrant=False)
            else:
                result = block(h, mask)
            h, bal, cost = result[:3]
            route, halt = result[8], result[10]
            balance = balance + bal
            ponder = ponder + cost
            for key in ("dispatched", "expert_evaluations", "overflow", "router_calls",
                        "dispatch_steps", "entropy_term", "switch_aux_term", "attn_query_slots"):
                sums[key] = sums.get(key, 0.) + route[key]
            for key in ("forced_exits", "early_exits", "mean_halt_mass", "mean_remainder"):
                sums[key] = sums.get(key, 0.) + halt[key]
        blocks = len(self.blocks)
        positions = x.numel() * blocks
        sums["exit_N"] = sums["dispatched"] / positions
        sums["forced_exit_rate"] = sums["forced_exits"] / positions
        sums["attention_passes"] = sums["attn_query_slots"] / positions
        # Accumulate before combining microbatches of different sequence lengths.
        sums["attention_pairs"] = sums["attn_query_slots"] * x.size(1)
        for key in ("mean_halt_mass", "mean_remainder", "entropy_term", "switch_aux_term"):
            sums[key] /= blocks
        return self.lm_head(h), balance / blocks, ponder / blocks, sums


def parameter_counts(cfg):
    with torch.device("meta"):
        model = ScaleLM(cfg)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return params, params - model.tok_embed.weight.numel() - model.pos_embed.weight.numel()


def plan(cfg, *, smoke_epoch_tokens=None):
    params, trunk = parameter_counts(cfg)
    t, d = cfg["training"], cfg["data"]
    epochs = t["epochs"]
    ref = t["reference_parameters"]
    epoch_tokens, remainder = divmod(ref * t["tokens_per_parameter"], epochs)
    if remainder:
        raise ValueError("Choose a token budget divisible into equal epochs")
    if smoke_epoch_tokens is not None:
        epoch_tokens = smoke_epoch_tokens
    budget = epochs * epoch_tokens
    batch = t["micro_batch"] * t["accumulation"] * d["seq_len"]
    steps = math.ceil(epoch_tokens / batch)
    return dict(architecture=cfg["architecture"], parameters=params, non_embedding=trunk,
                difference_pct=100 * (params - ref) / ref, target_tokens=budget,
                epochs=epochs, tokens_per_epoch=epoch_tokens, updates_per_epoch=steps,
                tokens_per_update=batch, optimizer_updates=epochs * steps,
                final_update_tokens=epoch_tokens % batch or batch,
                fp32_adamw_state_and_grad_gib=params*16/2**30,
                packed_data_gib=(epoch_tokens+d["validation_tokens"]+2)*2/2**30,
                days_by_tokens_per_second={str(i): budget/i/86400 for i in (2000, 5000, 10000, 20000)})


def tokens_at(schedule, step):
    """Number of committed predictions, including every short end-of-epoch update."""
    if not 0 <= step <= schedule["optimizer_updates"]:
        raise ValueError("Invalid optimizer update")
    epochs, partial = divmod(step, schedule["updates_per_epoch"])
    return epochs * schedule["tokens_per_epoch"] + partial * schedule["tokens_per_update"]


def lr_at(t, step, total):
    warm = min(total, t["warmup_updates"])
    if step <= warm:
        return t["lr"] * step / warm
    phase = (step - warm) / (total - warm)
    return t["min_lr"] + .5 * (t["lr"] - t["min_lr"]) * (1 + math.cos(math.pi * phase))


def calculate(net, cfg, x, y, halting_weight):
    bf16 = cfg["training"]["precision"] == "bf16"
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
        logits, balance, ponder, stats = net(x)
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss = ce + cfg["loss_weights"]["routing_balance"] * balance + halting_weight * ponder
    stats.update(task_loss=ce.detach(), total_loss=loss.detach(),
                 routing_balance_loss=balance.detach(), ponder_cost=ponder.detach())
    return loss, stats


def window(net, cfg, stream, device, offset, count, halting_weight):
    d, t = cfg["data"], cfg["training"]
    # Sums count events, other statistics are weighted by valid targets. A
    # partial last update must neither repeat nor discard any training labels.
    counts = {"dispatched", "expert_evaluations", "router_calls", "dispatch_steps",
              "overflow", "attn_query_slots", "attention_pairs", "forced_exits", "early_exits"}
    totals = {}
    for x, y in batches(stream, offset, count, t["micro_batch"], d["seq_len"], device):
        loss, stats = calculate(net, cfg, x, y, halting_weight)
        fraction = x.numel() / count
        if net.training:
            (loss * fraction).backward()
        for k, v in stats.items():
            totals[k] = totals.get(k, 0.) + (v if k in counts else v * fraction)
    values = {k: float(v) for k, v in totals.items()}
    if not all(map(math.isfinite, values.values())):
        raise FloatingPointError("Nonfinite loss or diagnostic")
    if (values["expert_evaluations"] != values["dispatched"] or values["overflow"]
            or abs(values["mean_halt_mass"] - 1.) > 1e-5):
        raise ArithmeticError("Invalid sparse dispatch or ACT mass")
    return values


def report(values, prefix, arm):
    keys = ["task_loss", "total_loss", "attention_passes"]
    if arm != "mor":
        keys += ["entropy_term", "switch_aux_term", "routing_balance_loss"]
    if arm != "moe":
        keys += ["exit_N", "ponder_cost", "forced_exit_rate", "mean_remainder", "mean_halt_mass"]
    metrics = {prefix + "/" + k: values[k] for k in keys}
    if prefix == "val":
        metrics.update({"val/loss": values["task_loss"],
                        "val/perplexity": math.exp(values["task_loss"]) if values["task_loss"] < 709 else "N/A",
                        "val/bits_per_token": values["task_loss"] / math.log(2)})
    else:
        metrics.update({"dispatch/tokens_dispatched": values["dispatched"],
                        "dispatch/expert_evaluations": values["expert_evaluations"],
                        "dispatch/evals_per_token": values["expert_evaluations"] / values["dispatched"],
                        "dispatch/overflow_tokens": values["overflow"]})
        if arm != "mor":
            metrics["dispatch/router_calls"] = values["router_calls"]
            metrics["dispatch/router_calls_per_dispatch"] = values["router_calls"]/values["dispatch_steps"]
    return metrics


def atomic_save(path, payload):
    tmp = path.with_suffix(".pt.partial")
    torch.save(payload, tmp)
    publish(tmp, path)


def save_state(path, net, opt, cfg, progress):
    atomic_save(path, dict(config_hash=config_hash(cfg), seed=cfg["provenance"]["seed"],
                           model=net.state_dict(), optimizer=opt.state_dict(),
                           **progress, rng=torch.get_rng_state(),
                           cuda_rng=torch.cuda.get_rng_state() if next(net.parameters()).is_cuda else None))


def restore(path, net, opt, cfg, schedule, root):
    # A CPU optimizer can keep file-backed tensors alive on Windows. CUDA
    # copies optimizer states to device, so mmap limits host memory there.
    cuda = next(net.parameters()).is_cuda
    data = torch.load(path, weights_only=True, map_location="cpu", mmap=cuda)
    budget = cfg.get("compute_budget")
    if (data["config_hash"] != config_hash(cfg) or data["seed"] != cfg["provenance"]["seed"]
            or data["tokens"] != tokens_at(schedule, data["update"])
            or data["update"] <= 0 or cuda != (data["cuda_rng"] is not None)
            or (not budget and len(data["history"]) != data["update"] // schedule["updates_per_epoch"])):
        raise ValueError("Resume requires matching config, corpus, seed, device type and update schedule")
    if budget:
        metrics = data["metrics"]
        if (data.get("flops") != metrics["compute/flops_used"]
                or data["update"] != metrics["step"] or data["tokens"] != metrics["tokens"]
                or (data["tokens"] == schedule["target_tokens"] and data["flops"] < budget["target"])):
            raise ValueError("Inconsistent compute checkpoint")
        validate_progress(metrics, data["history"], budget)
    net.load_state_dict(data["model"])
    opt.load_state_dict(data["optimizer"])
    torch.set_rng_state(data["rng"])
    if cuda:
        torch.cuda.set_rng_state(data["cuda_rng"])
    # latest.pt is the commit point. A crash can leave a newer TSV tail or
    # interrupt publishing new best weights *after* the commit. Repair both.
    old = path.parent
    table = root / "results.tsv"
    if old.resolve() != root.resolve():
        shutil.copyfile(old / "results.tsv", table)
    with table.open("r+b") as f:
        if f.seek(0, 2) < data["table_bytes"]:
            raise ValueError("Checkpoint history is missing committed rows")
        if f.tell() > data["table_bytes"]:
            f.seek(data["table_bytes"])
            with (root / f"uncommitted-{time.time_ns()}.tsv").open("xb") as tail:
                shutil.copyfileobj(f, tail)
            f.truncate(data["table_bytes"])
    if data["best_step"] == data["update"]:
        atomic_save(root / "checkpoint.pt", net.state_dict())
    elif data["best_step"]:
        if old.resolve() != root.resolve():
            shutil.copyfile(old / "checkpoint.pt", root / "checkpoint.pt")
        if not (root / "checkpoint.pt").is_file():
            raise FileNotFoundError("Previous best checkpoint.pt is missing")
    keys = ["update", "tokens", "best_step", "best_loss", "history", "metrics"]
    if budget:
        keys.append("flops")
    return {k: data[k] for k in keys}


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def train(cfg, ctx, streams, device, schedule, resume=None, stop_after=None, benchmark=False):
    """One scale loop for all arms.

    ``compute_budget`` enables the exploratory iso-FLOPs ablation.  The ordinary
    token schedule remains the hard data ceiling; the loop stops after the
    first committed update whose realised dense-matmul training-FLOP proxy
    reaches the common target.  The final update is deliberately not split,
    so the recorded overshoot is an honest consequence of optimizer-update
    granularity rather than an invented fractional update.
    """
    t = cfg["training"]
    arm = cfg["architecture"]
    budget = cfg.get("compute_budget")
    if budget != schedule.get("compute_budget") or (budget and benchmark):
        raise ValueError("Compute budget must match the training plan")
    history_key = "compute_history" if budget else "epoch_history"
    total = schedule["optimizer_updates"]
    per_epoch = schedule["tokens_per_epoch"]
    target = schedule["target_tokens"]
    root = Path(ctx.dir)
    apply_seeding(cfg)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.device(device):
        net = ScaleLM(cfg)
    if sum(p.numel() for p in net.parameters()) != schedule["parameters"]:
        raise RuntimeError("Model and token plan disagree")
    decay, no_decay = [], []
    for p in net.parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0.}],
                            lr=t["lr"], betas=(.9, .95), weight_decay=t["weight_decay"],
                            fused=device.type == "cuda")
    progress = (restore(resume, net, opt, cfg, schedule, root) if resume else
                dict(update=0, tokens=0, best_step=0, best_loss=math.inf, history=[], flops=0))
    used_flops = progress["flops"] if budget else 0
    step, seen = progress["update"], progress["tokens"]
    # A crash after the last save can leave a completed arm marked running.
    # Recovering its metadata consumes zero updates in this invocation.
    cfg["provenance"]["resumed_at_update"] = step
    if step == total or (budget and used_flops >= budget["target"]):
        save_json(root / "metrics.json", progress["metrics"])
        return progress["metrics"]
    start = step
    end = min(total, step + stop_after) if stop_after else total
    cfg["provenance"].update(total_params=schedule["parameters"], resumed_at_token=seen,
                             resumed_from=resume.parent.name if resume else None,
                             torch_version=str(torch.__version__), device=str(device),
                             gpu_name=torch.cuda.get_device_name() if device.type == "cuda" else None)
    save_json(root / "resolved_config.json", cfg)
    goal = f"{budget['target']:,} matrix FLOPs" if budget else f"{target:,} targets"
    print(f"Run {ctx.dir} | {arm} | updates {step+1}..{end} | {goal}", flush=True)
    elapsed = timed_targets = 0
    table = root / "results.tsv"
    if not resume and table.exists():
        table.rename(root / f"uncommitted-{time.time_ns()}.tsv")
    writer = None
    if resume:
        with table.open(encoding="utf8", newline="") as prev:
            columns = next(csv.reader(prev, delimiter="\t"))
    with table.open("a", encoding="utf8", newline="") as f:
        if resume:
            writer = csv.DictWriter(f, columns, delimiter="\t", restval="N/A")
        while step < end and (not budget or used_flops < budget["target"]):
            step += 1
            epoch, offset = divmod(seen, per_epoch)
            epoch += 1
            n = tokens_at(schedule, step) - seen
            epoch_end = offset + n == per_epoch
            weights = cfg["loss_weights"]
            # Ponder is part of the forward loss, so it uses the fraction
            # already spent. The optimizer can use this update's exact cost.
            phase = used_flops / budget["target"] if budget else step / total
            halt = weights["halting"] * min(1., phase / weights["halting_warmup_fraction"])
            synchronize(device)
            before = time.perf_counter()
            net.train()
            opt.zero_grad(set_to_none=True)
            values = window(net, cfg, streams["train"], device, offset, n, halt)
            schedule_step = step
            milestone = None
            if budget:
                costs = forward_breakdown(values, cfg, n)
                if costs["training_flops"] > budget["max_update"]:
                    raise ArithmeticError("Update exceeds the compute bound")
                used_flops += costs["training_flops"]
                if epoch_end and used_flops < budget["target"]:
                    raise ArithmeticError("Exhausted the corpus below the FLOP target")
                schedule_step = min(total, total * used_flops / budget["target"])
                crossed = used_flops * budget["intervals"] // budget["target"]
                if crossed > len(progress["history"]):
                    milestone = crossed
            rate = lr_at(t, schedule_step, total)
            for group in opt.param_groups:
                group["lr"] = rate
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), t["grad_clip"],
                                                   error_if_nonfinite=True)
            opt.step()
            synchronize(device)
            secs = time.perf_counter() - before
            seen += n
            if step > start + 1:
                timed_targets += n
                elapsed += secs
            data = dict(epoch=epoch, epoch_tokens=offset+n, step=step, update_tokens=n,
                        tokens=seen, target_tokens=target, lr=rate, grad_norm=float(norm),
                        halting_weight=halt, **report(values, "train", arm))
            if budget:
                data.update({f"compute/{k}": v for k, v in costs.items()})
                data.update({"compute/flops_per_token": costs["training_flops"] / n,
                             "compute/avg_flops_per_token": used_flops / seen,
                             "compute/flops_used": used_flops,
                             "compute/flop_target": budget["target"],
                             "compute/fraction": used_flops / budget["target"],
                             "compute/flop_overshoot": max(0, used_flops - budget["target"]),
                             "compute/target_reached": used_flops >= budget["target"],
                             "compute/milestone": milestone or "N/A"})
                if milestone:
                    check_crossing(data, budget, len(progress["history"]) + 1)
            data["perf/throughput_tokens_sec"] = n / secs
            if device.type == "cuda":
                data["perf/gpu_peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
                data["perf/gpu_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
            if elapsed:
                data["perf/post_warmup_tokens_sec"] = timed_targets / elapsed
                if not budget:
                    data["perf/projected_training_days"] = target * elapsed / timed_targets / 86400
            evaluate = milestone is not None if budget else (
                not benchmark and (step % t["eval_every"] == 0 or epoch_end))
            if evaluate:
                net.eval()
                with torch.no_grad():
                    val = window(net, cfg, streams["val"], device, 0,
                                 cfg["data"]["validation_tokens"], halt)
                data.update(report(val, "val", arm))
                if val["task_loss"] < progress["best_loss"]:
                    progress.update(best_loss=val["task_loss"], best_step=step)
                data["best_val_loss"] = progress["best_loss"]
                data["best_step"] = progress["best_step"]
                if milestone or epoch_end:
                    progress["history"].append(dict(data))
                    data[history_key] = progress["history"]
            if writer is None:
                names = [k for k in data if k != history_key]
                names.extend(k for k in ("perf/post_warmup_tokens_sec", "perf/projected_training_days",
                             "best_val_loss", "best_step", *report(values, "val", arm)) if k not in data)
                writer = csv.DictWriter(f, names, delimiter="\t", restval="N/A")
                writer.writeheader()
            writer.writerow({k: v for k, v in data.items() if k != history_key})
            f.flush()
            if not benchmark and (evaluate or step % t["save_every"] == 0 or step == end):
                progress.update(update=step, tokens=seen, metrics=data, table_bytes=f.tell(),
                                flops=used_flops)
                save_state(root / "latest.pt", net, opt, cfg, progress)
                if progress["best_step"] == step:
                    atomic_save(root / "checkpoint.pt", net.state_dict())
            if evaluate or step == end or step == start + 1 or step % t["log_every"] == 0:
                print(json.dumps({k: v for k, v in data.items() if k != history_key},
                                 allow_nan=False), flush=True)
                save_json(root / "metrics.json", data)
    return data


def stamp(cfg, schedule, seed, version, source, group):
    cfg["logging"] = dict(experiment_group=group, run_name=f"{group}_{cfg['architecture']}")
    cfg["data"].update(dataset_version=version, train_split_version=version, source=source)
    cfg["provenance"] = dict(seed=seed)
    for key in ("target_tokens", "optimizer_updates", "tokens_per_epoch", "updates_per_epoch"):
        cfg["training"][key] = schedule[key]


def check_device(cfg, schedule, device):
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not found")
        if cfg["training"]["precision"] == "bf16" and not torch.cuda.is_bf16_supported(
                including_emulation=False):
            raise RuntimeError("This CUDA device lacks native bf16 support")
        if torch.cuda.get_device_properties(0).total_memory < schedule["parameters"] * 16:
            raise RuntimeError("Device is smaller than the fp32 AdamW and gradient state alone")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "prepare", "benchmark", "train"))
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--architecture", choices=["moe", "mor", "more"])
    p.add_argument("--data-dir", type=Path, default=Path("data/scale/fineweb-edu"))
    p.add_argument("--runs-root", type=Path, default=Path(RUNS_ROOT))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--updates", type=int, help="Stop after this many additional updates")
    p.add_argument("--resume", type=Path, help="Path to latest.pt from an interrupted run")
    args = p.parse_args(argv)
    if args.updates is not None and args.updates < 1:
        p.error("--updates must be positive")
    if args.resume and args.action != "train":
        p.error("Only real training can resume")
    if args.updates and args.action not in ("train", "benchmark"):
        p.error("--updates only applies to training and benchmarking")
    raw = json.loads(args.config.read_text(encoding="utf-8-sig"))
    cfg = resolve(raw, args.architecture)
    schedule = plan(cfg)
    print(json.dumps(schedule, indent=2))
    if args.action == "plan":
        return 0
    target = schedule["tokens_per_epoch"]
    if args.action == "prepare":
        prepare(args.data_dir, target, cfg["data"]["validation_tokens"])
        return 0
    device = torch.device(args.device)
    check_device(cfg, schedule, device)
    benchmark = args.action == "benchmark"
    if benchmark:
        updates = args.updates or 3
        if updates < 2:
            p.error("Benchmark needs a warm-up and at least one measured update")
        n = min(target, schedule["tokens_per_update"] * updates)
        streams = {"train": np.random.default_rng(args.seed).integers(
            0, cfg["data"]["vocab_size"], size=n+1, dtype=np.uint16)}
        version = "synthetic-uniform"
    else:
        updates = args.updates
        streams, version = open_streams(args.data_dir, target, cfg["data"]["validation_tokens"])
    group = "scale_synthetic_benchmark" if benchmark else "scale_language_exploratory"
    stamp(cfg, schedule, args.seed, version, SOURCE if not benchmark else version, group)
    if args.resume and args.resume.is_file():
        # The multi-arm launcher resumes in place. This one-arm convenience
        # command creates a fresh context and copies the committed history.
        old = torch.load(args.resume, map_location="meta", weights_only=True, mmap=True)
        if old["update"] >= schedule["optimizer_updates"]:
            p.error("This checkpoint has already completed training")
        del old
    with RunContext.create(raw, cfg, runs_root=str(args.runs_root)) as ctx:
        train(cfg, ctx, streams, device, schedule, args.resume, updates, benchmark)
    return 0
