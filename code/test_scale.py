"""Scale protocol tests. No full training allocation or dataset download."""
import copy
import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from more import scale as s
from more import scale_data as sd
from more import scale_matrix as matrix
from more import flops


def small(arm="more", precision="fp32"):
    raw = json.loads(s.DEFAULT.read_text())
    # Keep the tiny direct train/resume fixtures at five short epochs even
    # though the full-scale protocol is one pass over the 30B-token corpus.
    raw["training"]["epochs"] = 5
    raw["model"].update(d_model=16, n_heads=2, num_blocks=2, max_depth=3)
    raw["data"].update(seq_len=8, validation_tokens=17)
    raw["training"].update(accumulation=2, precision=precision, warmup_updates=2)
    cfg = s.resolve(raw, arm)
    cfg["data"]["vocab_size"] = 61  # small synthetic test vocabulary only
    cfg["provenance"] = dict(seed=42)
    cfg["logging"] = dict(experiment_group="scale_unit_test")
    return cfg


class ScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_publish_windows_lock(self):
        denied = PermissionError("Access is denied")
        denied.winerror = 5
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(sd.time, "sleep") as sleep:
            target = Path(temp) / "metrics.json"
            sd.save_json(target, {"step": 1})
            original = Path.replace
            attempts = []

            def locked(source, destination):
                attempts.append(destination)
                if len(attempts) <= 2:
                    self.assertEqual(json.loads(target.read_text()), {"step": 1})
                    raise denied
                return original(source, destination)

            with mock.patch.object(Path, "replace", locked):
                sd.save_json(target, {"step": 2})
            self.assertEqual(len(attempts), 3)
            self.assertEqual(sleep.call_count, 2)
            with mock.patch.object(Path, "replace", side_effect=denied) as replace:
                with self.assertRaises(PermissionError):
                    sd.save_json(target, {"step": 3})
                self.assertEqual(replace.call_count, 7)
            self.assertEqual(json.loads(target.read_text()), {"step": 2})
            with mock.patch.object(Path, "replace", side_effect=PermissionError()) as replace:
                with self.assertRaises(PermissionError):
                    sd.save_json(target, {"step": 4})
                replace.assert_called_once()

    def test_budget(self):
        raw = json.loads(s.DEFAULT.read_text())
        plan = s.plan(s.resolve(raw))
        self.assertEqual(plan["parameters"], 1_501_274_910)
        self.assertEqual(plan["target_tokens"], 30_025_498_200)
        self.assertEqual(plan["optimizer_updates"], 229077)
        self.assertEqual(plan["final_update_tokens"], 48728)
        self.assertEqual(plan["tokens_per_epoch"], 30_025_498_200)
        for a, count in zip(s.ARMS, (1_501_205_760, 1_501_090_565, 1_501_274_910)):
            arm = s.plan(s.resolve(raw, a))
            self.assertEqual(arm["parameters"], count)
            for field in ["parameters", "non_embedding"]:
                self.assertLess(abs(arm[field] / plan[field] - 1), .001)
            for field in ["target_tokens", "optimizer_updates", "final_update_tokens",
                          "tokens_per_epoch", "tokens_per_update", "updates_per_epoch"]:
                self.assertEqual(arm[field], plan[field])
            step = 229077
            self.assertEqual(s.tokens_at(arm, step), 30_025_498_200)
            self.assertEqual(s.tokens_at(arm, step) - s.tokens_at(arm, step-1), 48728)
        raw["training"]["precision"] = "fp16"
        with self.assertRaises(ValueError):
            s.resolve(raw)

    def test_iso_flops_full_scale_plan(self):
        """Check the 1.5B protocol on meta, including its short last context."""
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            with mock.patch.object(matrix, "corpus", side_effect=AssertionError("download")), \
                 mock.patch.object(s, "train", side_effect=AssertionError("training")):
                plans = matrix.run_study(tmp, plan_only=True, iso_flops=True)
            self.assertFalse(list(Path(tmp).iterdir()))
        _, cfgs, standard = matrix.design(False, False)
        # Independent count for the one-pass MoE: 4 projections, two 4d
        # FFN matrices, one 6-way router, two attention products per block.
        n, d, length = 30_025_498_200, 2304, 2048
        contexts, tail = divmod(n, length)
        pairs = contexts * length**2 + tail**2
        blocks = 5 * (2*n*(12*d*d + 6*d) + 4*d*pairs)
        expected = 4*blocks + 6*n*d*50257
        self.assertGreater(expected, 2**63)
        self.assertEqual(expected, 108_717_307_631_166_689_280)
        for arm, plan in plans.items():
            budget = plan["compute_budget"]
            self.assertEqual(budget["target"], expected)
            self.assertEqual(budget["intervals"], 4)
            self.assertLess(budget["max_update"] * 10_000, expected)
            self.assertEqual(plan["parameters"], standard[arm]["parameters"])
            self.assertEqual(plan["target_tokens"], n)
            self.assertNotIn("compute_budget", standard[arm])
            cfg = copy.deepcopy(cfgs[arm])
            cfg["compute_budget"] = budget
            self.assertNotEqual(s.config_hash(cfgs[arm]), s.config_hash(cfg))
            self.assertGreaterEqual(flops.fixed_depth_cost(cfg, n, 1), expected)
        last_cost = flops.fixed_depth_cost(cfgs["moe"], plans["moe"]["final_update_tokens"], 1)
        self.assertEqual(expected, 229_076 * plans["moe"]["compute_budget"]["max_update"] + last_cost)
        # The last possible integer on either side of the boundary should
        # be distinguishable even when both round to the same float.
        row = {"compute/flops_used": expected, "compute/training_flops": last_cost,
               "compute/flop_target": expected, "compute/milestone": 4}
        flops.check_crossing(row, plans["moe"]["compute_budget"], 4)
        for invalid in (expected - 1, expected + last_cost):
            row["compute/flops_used"] = invalid
            with self.assertRaises(ValueError):
                flops.check_crossing(row, plans["moe"]["compute_budget"], 4)

    def test_flops_against_pytorch(self):
        """Trace the matmuls, including a short sequence and checkpoint replay."""
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torch.utils.flop_counter import FlopCounterMode

        for arm in s.ARMS:
            for remat in (False, True):
                with self.subTest(arm=arm, remat=remat):
                    torch.manual_seed(42)
                    cfg = small(arm)
                    cfg["training"].update(checkpoint_blocks=remat, micro_batch=2)
                    model = s.ScaleLM(cfg)
                    stream = np.arange(22, dtype=np.uint16)
                    # The fused CPU SDPA kernel hides both attention products
                    # from FlopCounterMode. Expose them as explicit matmuls.
                    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
                        values = s.window(model, cfg, stream, torch.device("cpu"), 0, 21, .001)
                    cost = flops.forward_breakdown(values, cfg, 21)
                    self.assertEqual(cost["training_flops"], counter.get_total_flops())
                    if arm == "moe":
                        self.assertEqual(cost["training_flops"], flops.fixed_depth_cost(cfg, 21, 1))
                    if arm == "more":
                        self.assertGreater(values["attn_query_slots"], values["expert_evaluations"])
                        self.assertEqual(cost["router"], 2 * 16 * 6 * 21 * 2)
                    self.assertEqual(cost["replay_flops"],
                                     cost["forward_flops"] - cost["readout"] if remat else 0)

    def test_flops_smoke_resume(self):
        """Pause inside MoR. Verify all three endpoints against a fresh CPU run."""
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            work, fresh = Path(temp) / "paused", Path(temp) / "fresh"
            _, cfgs, plans = matrix.design(True, False, True)
            limit = plans["moe"]["optimizer_updates"] + 27
            partial = matrix.run(work, smoke=True, iso_flops=True, max_updates=limit)
            self.assertFalse(partial["complete"])
            self.assertEqual(list(partial["final_budget"]), ["moe"])
            folder = "smoke-cpu-iso-flops-seed42"
            state = json.loads((work / folder / "matrix.json").read_text())
            self.assertEqual(state["runs"]["mor"]["step"], 27)
            resumed = matrix.run(work, smoke=True, iso_flops=True)
            baseline = matrix.run(fresh, smoke=True, iso_flops=True)
            self.assertTrue(resumed["complete"] and baseline["complete"])
            self.assertEqual(len(resumed["milestones"]), 12)
            self.assertFalse((work / "smoke-cpu-seed42").exists())
            for arm in s.ARMS:
                budget = cfgs[arm]["compute_budget"]
                def read_run(directory, report):
                    root = directory / folder / "runs" / report["final_budget"][arm]["run"]
                    state = torch.load(root / "latest.pt", map_location="cpu", weights_only=True)
                    with (root / "results.tsv").open(encoding="utf8", newline="") as f:
                        rows = list(csv.DictReader(f, delimiter="\t"))
                    used = crossings = 0
                    for step, row in enumerate(rows, 1):
                        self.assertEqual(step, int(row["step"]))
                        self.assertEqual(s.tokens_at(plans[arm], step), int(row["tokens"]))
                        previous = used
                        used += int(row["compute/training_flops"])
                        self.assertEqual(used, int(row["compute/flops_used"]))
                        if row["compute/milestone"] != "N/A":
                            crossings += 1
                            self.assertEqual(int(row["compute/milestone"]), crossings)
                            self.assertLess(4 * previous, crossings * budget["target"])
                            self.assertGreaterEqual(4 * used, crossings * budget["target"])
                            point = state["history"][crossings - 1]
                            self.assertEqual(point["compute/flops_used"], used)
                            self.assertEqual(point["val/task_loss"], float(row["val/task_loss"]))
                    self.assertEqual(crossings, 4)
                    self.assertEqual(used, state["flops"])
                    self.assertEqual(used - budget["target"], state["metrics"]["compute/flop_overshoot"])
                    self.assertLess(used - budget["target"], budget["max_update"])
                    return state, [{k: v for k, v in r.items() if not k.startswith("perf/")} for r in rows]

                a, log_a = read_run(work, resumed)
                b, log_b = read_run(fresh, baseline)
                self.assertEqual(log_a, log_b)
                for k, v in a["model"].items():
                    self.assertTrue(torch.equal(v, b["model"][k]), (arm, k))
                with self.assertRaises(ValueError):
                    flops.validate_progress(a["metrics"], a["history"][1:], budget)
                with self.assertRaises(ValueError):
                    flops.validate_progress(a["metrics"], a["history"], dict(budget, target=budget["target"]+1))

    def test_stream_offsets(self):
        source = np.arange(50, dtype=np.uint16)
        bt = list(sd.batches(source, 4, 37, 2, 8, "cpu"))
        self.assertEqual([len(x.flatten()) for x, _ in bt], [16, 16, 5])
        self.assertEqual(torch.cat([y.flatten() for _, y in bt]).tolist(), list(range(5, 42)))
        for x, y in bt:
            self.assertTrue(torch.equal(x + 1, y))

    def test_arms_and_causality(self):
        torch.manual_seed(42)
        x = torch.randint(0, 61, (2, 8))
        for a in ["moe", "mor", "more"]:
            net = s.ScaleLM(small(a)).eval()
            self.assertIs(net.lm_head.weight, net.tok_embed.weight)
            with torch.no_grad():
                y, _, _, stats = net(x)
                z = x.clone()
                z[:, 5:] = (x[:, 5:] + 14) % 61
                # Same bound as TLC.4. Sparse routing and ACT can change
                # matrix row counts when suffixes change.
                tol = 8 * torch.finfo(torch.float32).eps
                torch.testing.assert_close(y[:, :5], net(z)[0][:, :5], rtol=0, atol=tol)
            # A causal graph has exactly zero derivative w.r.t. future
            # embeddings. A missing mask must fail on the same weights.
            for masked in (True, False):
                if not masked:
                    for b in net.blocks:
                        b.causal_mask = lambda length, device: None
                saved = []
                hook = net.tok_embed.register_forward_hook(
                    lambda module, inputs, output: saved.append(output))
                logits = net(x)[0]
                hook.remove()
                grad = torch.autograd.grad(logits[:, :5].square().sum(), saved[0])[0]
                self.assertEqual(bool(grad[:, 5:].count_nonzero()), not masked)
                if not masked:
                    self.assertGreater(float((net(z)[0][:, :5] - logits[:, :5]).detach().abs().max()), .001)
            self.assertEqual(stats["mean_halt_mass"], 1.)
            self.assertEqual(stats["expert_evaluations"], stats["dispatched"])
            if a == "more":
                self.assertEqual(stats["router_calls"], 2)
                self.assertGreater(stats["dispatch_steps"], 2)
            if a == "moe":
                self.assertEqual(stats["exit_N"], 1)

    def test_rematerialization(self):
        torch.manual_seed(43)
        cfg = small()
        x = torch.randint(0, 61, (2, 8))
        net = s.ScaleLM(cfg)
        grads = []
        for flag in [False, True]:
            net.zero_grad(set_to_none=True)
            net.remat = flag
            loss, _ = s.calculate(net, cfg, x, x.roll(-1), .001)
            loss.backward()
            grads.append({n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None})
        self.assertEqual(grads[0].keys(), grads[1].keys())
        self.assertTrue(all(torch.equal(v, grads[1][k]) for k, v in grads[0].items()))

    def test_prepare_restart_and_validation(self):
        import tiktoken
        doc = next(str(j) for j in range(100000) if sd.split(str(j)) == "val")
        tr = next(str(j) for j in range(100000) if sd.split(str(j)) == "train")
        class Encoder:
            n_vocab = 50257
            eot_token = 50256
            def encode_ordinary_batch(self, texts):
                return [[11] if x == tr else [22] for x in texts]

        def interrupted(part, root):
            yield [doc, tr]
            if part["path"] == 2:
                raise OSError("interrupted")

        with tempfile.TemporaryDirectory() as name, mock.patch.object(
                sd, "index", return_value=[{"path": 1}, {"path": 2}]), mock.patch.object(
                tiktoken, "get_encoding", return_value=Encoder()):
            root = Path(name)
            with mock.patch.object(sd, "texts", interrupted), self.assertRaises(OSError):
                sd.prepare(root, 5, 4)
            self.assertEqual(json.loads((root / "progress.json").read_text())["shards"], [{"path": 1}])
            def restart(part, root):
                self.assertEqual(part["path"], 2)
                yield [tr, doc, tr, doc]
            with mock.patch.object(sd, "texts", restart):
                sd.prepare(root, 5, 4)
            data, _ = sd.open_streams(root, 5, 4)
            self.assertEqual(data["train"].tolist(), [11, 50256]*3)
            self.assertEqual(data["val"].tolist(), [22, 50256, 22, 50256, 22])
            del data
            with self.assertRaises(ValueError):
                sd.open_streams(root, 6, 4)
            (root / "val.bin").write_bytes(b"x"*10)
            with self.assertRaises(ValueError):
                sd.open_streams(root, 5, 4)

    def test_resume_exact(self):
        rng = np.random.default_rng(4)
        streams = {k: rng.integers(0, 61, 80, dtype=np.uint16) for k in ["train", "val"]}
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            def run(stop=None, load=None, seed=42):
                cfg = small()
                cfg["model"]["dropout"] = .1
                cfg["provenance"]["seed"] = seed
                schedule = s.plan(cfg, smoke_epoch_tokens=37)
                cfg["training"].update(target_tokens=185, optimizer_updates=15)
                with s.RunContext.create({}, cfg, runs_root=root) as ctx:
                    s.train(cfg, ctx, streams, torch.device("cpu"), schedule, load, stop)
                    return Path(ctx.dir)
            whole = run()
            checkpoint = run(stop=5) / "latest.pt"
            with self.assertRaises(ValueError):
                run(load=checkpoint, seed=43)
            tail = run(load=checkpoint)
            saved = [torch.load(q / "latest.pt", weights_only=True) for q in [whole, tail]]
            self.assertEqual(saved[1]["tokens"], 185)
            self.assertEqual(saved[1]["update"], 15)
            self.assertEqual(saved[1]["best_loss"], saved[0]["best_loss"])
            self.assertEqual(len(saved[1]["history"]), 5)
            self.assertEqual([h["val/task_loss"] for h in saved[0]["history"]],
                             [h["val/task_loss"] for h in saved[1]["history"]])
            for k, v in saved[0]["model"].items():
                self.assertTrue(torch.equal(v, saved[1]["model"][k]), k)
            net = s.ScaleLM(small())
            net.load_state_dict(torch.load(tail / "checkpoint.pt", weights_only=True))
            self.assertIn("val/task_loss", json.loads((tail / "metrics.json").read_text()))

    def test_matrix_recovery_after_final_save(self):
        """Lose the last report, then recover the arm without charging its old steps."""
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            work = Path(temp)
            directory = work / "smoke-cpu-seed42"
            state = directory / "matrix.json"
            save = sd.save_json

            def interrupt(path, obj):
                if path.name == "metrics.json" and obj["step"] == 10:
                    raise OSError("simulated interruption after latest.pt")
                return save(path, obj)

            with mock.patch.object(s, "save_json", interrupt), self.assertRaisesRegex(
                    OSError, "simulated interruption"):
                matrix.run(work, smoke=True)
            first = json.loads(state.read_text())["runs"]["moe"]
            self.assertEqual(first["status"], "running")
            root = directory / "runs" / first["id"]
            with (root / "results.tsv").open("ab") as f:
                f.write(b"uncommitted row\n")
            used = [0]
            report = matrix.run(work, smoke=True, max_updates=1, update_counter=used)
            self.assertEqual(used[0], 1)
            self.assertEqual(list(report["final_epoch"]), ["moe"])
            self.assertFalse(report["complete"])
            self.assertEqual(json.loads(state.read_text())["runs"]["mor"]["step"], 1)
            self.assertEqual(next(root.glob("uncommitted-*.tsv")).read_bytes(), b"uncommitted row\n")
            with (root / "results.tsv").open(encoding="utf8", newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual([int(r["update_tokens"]) for r in rows], [64, 13] * 5)
            self.assertEqual([int(r["step"]) for r in rows], list(range(1, 11)))
            report = matrix.run(work, smoke=True)
            self.assertTrue(report["complete"])
            self.assertEqual(list(report["final_epoch"]), list(s.ARMS))
            with (directory / "epochs.tsv").open(encoding="utf8", newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual([int(r["tokens"]) for r in rows], [77, 154, 231, 308, 385] * 3)
            with mock.patch.object(s, "train", side_effect=AssertionError("repeated arm")):
                self.assertEqual(matrix.run(work, smoke=True), report)
            with mock.patch.object(matrix, "engine_digest", return_value="changed"):
                with self.assertRaisesRegex(ValueError, "Changed code"):
                    matrix.run(work, smoke=True)

    def test_five_seed_study_summary(self):
        """The study driver keeps one corpus and emits a five-seed summary."""
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            work = Path(temp)
            report = matrix.run_study(work, seeds=matrix.DEFAULT_SEEDS, smoke=True)
            self.assertTrue(report["complete"])
            self.assertEqual(report["completed_seeds"], list(matrix.DEFAULT_SEEDS))
            self.assertTrue(report["summary_written"])
            seed_table = work / "smoke-cpu-seeds.tsv"
            summary = work / "smoke-cpu-summary.tsv"
            sensitivity = work / "smoke-cpu-seed-sensitivity.tsv"
            study = work / "smoke-cpu-study.json"
            self.assertTrue(seed_table.is_file())
            self.assertTrue(summary.is_file())
            self.assertTrue(sensitivity.is_file())
            self.assertTrue(study.is_file())
            with seed_table.open(encoding="utf8", newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual(len(rows), 15)
            self.assertEqual(sorted({int(row["seed"]) for row in rows}), list(matrix.DEFAULT_SEEDS))
            with summary.open(encoding="utf8", newline="") as f:
                aggregate = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual([row["architecture"] for row in aggregate], list(s.ARMS))
            self.assertTrue(all(int(row["seeds"]) == 5 for row in aggregate))
            with sensitivity.open(encoding="utf8", newline="") as f:
                loo = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual(len(loo), 18)  # three pairs with all seeds, then five leave-one-out sets
            metrics = json.loads(study.read_text(encoding="utf8"))["seed_sensitivity"]
            self.assertIsInstance(metrics["best_architecture_stable"], bool)
            self.assertIsInstance(metrics["all_pairwise_directions_stable"], bool)

    def test_study_update_budget_tracks_new_work_only(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            seen = []

            def fake_run(work, *, seed, smoke, cuda, max_updates, update_counter, iso_flops=False):
                seen.append(seed)
                update_counter[0] += 2
                return {"complete": True, "dataset": "fixture", "final_epoch": {}}

            with mock.patch.object(matrix, "run", side_effect=fake_run):
                report = matrix.run_study(temp, smoke=True, max_updates=2)
            self.assertEqual(seen, [42])
            self.assertEqual(report["remaining_updates"], 0)

    def test_two_gpu_worker_dispatch(self):
        """The VM launcher assigns disjoint canonical seed groups to GPUs."""
        for iso_flops in (False, True):
            with self.subTest(iso_flops=iso_flops):
                self._check_dispatch(iso_flops)

    def _check_dispatch(self, iso_flops):
        project = Path(__file__).resolve().parents[1]
        if str(project) not in sys.path:
            sys.path.insert(0, str(project))
        import run_scale

        children = [mock.Mock(), mock.Mock()]
        for child in children:
            child.wait.return_value = 0
        argv = ["run_scale.py", "--vm", "--current-env", "--workers", "2",
                "--devices", "0", "1", "--work-dir", "scale-worker-test"]
        if iso_flops:
            argv.append("--iso-flops")
        with (mock.patch.object(sys, "argv", argv),
              mock.patch.object(run_scale.subprocess, "Popen", side_effect=children) as popen,
              mock.patch.object(matrix, "run_study", return_value={"complete": True}) as study):
            run_scale.main()

        calls = popen.call_args_list
        self.assertEqual(len(calls), 2)
        commands = [call.args[0] for call in calls]
        envs = [call.kwargs["env"] for call in calls]
        self.assertEqual([env["CUDA_VISIBLE_DEVICES"] for env in envs], ["0", "1"])
        self.assertIn(["--seeds", "42", "44", "46"],
                      [command[i:i+4] for command in commands
                       for i, value in enumerate(command[:-3]) if value == "--seeds"])
        self.assertIn(["--seeds", "43", "45"],
                      [command[i:i+3] for command in commands
                       for i, value in enumerate(command[:-2]) if value == "--seeds"])
        self.assertTrue(all("--worker" in command and "--vm" in command
                            for command in commands))
        study.assert_called_once()
        self.assertEqual(study.call_args.kwargs["seeds"], [42, 43, 44, 45, 46])
        self.assertTrue(study.call_args.kwargs["cuda"])
        self.assertEqual(study.call_args.kwargs["iso_flops"], iso_flops)
        for command in commands:
            self.assertEqual("--iso-flops" in command, iso_flops)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "CUDA bf16 unavailable")
    def test_bf16(self):
        torch.manual_seed(42)
        cfg = small(precision="bf16")
        net = s.ScaleLM(cfg).cuda()
        x = torch.randint(0, 61, (2, 8), device="cuda")
        with torch.no_grad():
            ref = net(x)[0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mixed = net(x)[0]
                self.assertEqual(mixed.dtype, torch.bfloat16)
                torch.testing.assert_close(mixed.float(), ref, atol=.02, rtol=.02)
        loss, stats = s.calculate(net, cfg, x, x.roll(-1), .001)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(stats["router_calls"], 2)
        for name in ["router", "expert_halt_heads", "experts"]:
            g = sum(p.grad.abs().sum() for k, p in net.named_parameters()
                    if name in k and p.grad is not None)
            self.assertTrue(torch.isfinite(g) and g > 0, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
