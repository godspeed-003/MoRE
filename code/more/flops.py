"""Matrix FLOP estimates for top-1 ScaleLM training.

Use two FLOPs per multiply-add and dense attention scores, including the
masked triangle. Count actual attention passes and sparse expert rows.
Exclude softmax, normalization, elementwise ops, optimizer and validation.
Python integers keep the one-pass budget exact even above 2**63.
"""
from __future__ import annotations

ACCOUNTING_VERSION = "scale-matmul-v1"


def forward_breakdown(stats, cfg, input_tokens):
    """Price the actual shapes in a window, including its short sequences."""
    m = cfg["model"]
    d, experts = m["d_model"], m["num_experts"]
    slots, pairs, active, evaluations = (
        int(stats[key]) for key in ("attn_query_slots", "attention_pairs",
                                    "dispatched", "expert_evaluations"))
    first = input_tokens * m["num_blocks"]
    if not (0 < first <= active == evaluations <= slots <= first * m["max_depth"]
            and slots <= pairs <= slots * cfg["data"]["seq_len"]
            and m["routing_mode"] == "top1_sparse"):
        raise ValueError("Expected full attention and one sparse evaluation per active token")
    # QKV + output, then attention scores and weighted values. A halted
    # position still participates in each full attention pass of its block.
    attention = 8 * d * d * slots + 4 * d * pairs
    ffn = 4 * d * d * m["ffn_mult"] * evaluations
    decisions = first if m["routing_persistence"] == "per_token" else active
    router = 2 * d * experts * decisions if experts > 1 else 0
    halt = 2 * d * active if cfg["architecture"] != "moe" else 0
    readout = 2 * d * cfg["data"]["vocab_size"] * input_tokens
    blocks = attention + ffn + router + halt
    forward = blocks + readout
    # The input and weight gradients each cost one forward matmul. Only
    # checkpointed blocks are re-run in backward, never the tied readout.
    replay = blocks if cfg["training"]["checkpoint_blocks"] else 0
    return dict(attention=attention, ffn=ffn, router=router, halt=halt,
                readout=readout, forward_flops=forward, replay_flops=replay,
                training_flops=3 * forward + replay)


def fixed_depth_cost(cfg, tokens, depth):
    """Static reference for a packed pass at uniform depth, including its tail."""
    length = cfg["data"]["seq_len"]
    full, tail = divmod(tokens, length)
    passes = cfg["model"]["num_blocks"] * depth
    slots = tokens * passes
    return forward_breakdown(dict(attn_query_slots=slots, dispatched=slots,
                                  expert_evaluations=slots,
                                  attention_pairs=passes * (full * length**2 + tail**2)),
                             cfg, tokens)["training_flops"]


def set_budgets(configs, plans, intervals):
    """Freeze the MoE one-pass target and audit the one-update error bound."""
    tokens = plans["moe"]["target_tokens"]
    target = fixed_depth_cost(configs["moe"], tokens, 1)
    for arm, cfg in configs.items():
        plan = plans[arm]
        if (plan["epochs"] != 1 or plan["target_tokens"] != tokens
                or fixed_depth_cost(cfg, tokens, 1) < target):
            raise ValueError("One pass must suffice even with immediate exits")
        maximum = fixed_depth_cost(cfg, plan["tokens_per_update"], cfg["model"]["max_depth"])
        if intervals < 1 or maximum * intervals >= target:
            raise ValueError("Each budget interval must exceed the largest update")
        # Included in config_hash. A budget or estimator change invalidates resume.
        budget = dict(accounting=ACCOUNTING_VERSION, anchor="moe_one_pass",
                      target=target, intervals=intervals, max_update=maximum)
        cfg["compute_budget"] = plan["compute_budget"] = budget
        plan["max_overshoot_pct"] = 100 * maximum / target
        plan["full_depth_flops_per_token"] = maximum / plan["tokens_per_update"]
        # Token counts and step counts are ceilings when spending a compute budget.
        plan.pop("days_by_tokens_per_second", None)


def check_crossing(row, budget, index):
    """Require the first whole update crossing a given compute fraction."""
    used = row["compute/flops_used"]
    increment = row["compute/training_flops"]
    target, intervals = budget["target"], budget["intervals"]
    if not (row["compute/flop_target"] == target and 1 <= index <= intervals
            and row["compute/milestone"] == index
            and 0 < increment <= budget["max_update"]
            and (used - increment) * intervals < index * target <= used * intervals):
        raise ValueError("Invalid compute milestone or excess FLOP overshoot")


def validate_progress(metrics, history, budget):
    """Validate committed milestones both on restart and before reporting."""
    used = metrics["compute/flops_used"]
    target, intervals = budget["target"], budget["intervals"]
    increment = metrics["compute/training_flops"]
    if not (type(used) is int and 0 < increment <= budget["max_update"]
            and increment <= used <= metrics["step"] * budget["max_update"]
            and used - increment < target
            and metrics["compute/flop_target"] == target
            and metrics["compute/target_reached"] == (used >= target)
            and len(history) == used * intervals // target):
        raise ValueError("Invalid cumulative compute or missing milestone")
    last_step = 0
    for index, row in enumerate(history, 1):
        check_crossing(row, budget, index)
        if not (last_step < row["step"] <= metrics["step"]
                and row["compute/flops_used"] <= used):
            raise ValueError("Inconsistent compute history")
        last_step = row["step"]
    if history and history[-1]["step"] == metrics["step"]:
        if any(metrics.get(k) != value for k, value in history[-1].items()):
            raise ValueError("Metrics disagree with the last compute milestone")
    elif used >= target:
        raise ValueError("Missing final compute evaluation")
