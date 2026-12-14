"""One command for the three-arm VM study, a metadata plan, or a tiny offline smoke."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent


def bootstrap():
    """Build an isolated CUDA environment once on the VM. No global pip changes."""
    directory = ROOT / ".venv-scale"
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    requirements = ROOT / "requirements-scale.txt"
    stamp = directory / "installed.sha256"
    expected = hashlib.sha256(requirements.read_bytes()).hexdigest()
    if not python.exists() or not stamp.exists() or stamp.read_text() != expected:
        if sys.version_info[:2] not in ((3, 11), (3, 12)):
            raise SystemExit("Use Python 3.11 or 3.12 with venv for the pinned VM environment.")
        venv.create(directory, with_pip=True)
        subprocess.run([str(python), "-m", "pip", "install", "--no-cache-dir",
                        "-r", str(requirements)], check=True)
        subprocess.run([str(python), "-m", "pip", "check"], check=True)
        stamp.write_text(expected)
    os.execv(str(python), [str(python), str(Path(__file__).resolve()),
                           *sys.argv[1:], "--current-env"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--vm", action="store_true", help="Install dependencies, pack FineWeb-Edu and train")
    mode.add_argument("--plan", action="store_true", help="Count all 1.5B shapes without allocating weights")
    mode.add_argument("--smoke", action="store_true", help="Tiny offline five-seed matrix on CPU")
    parser.add_argument("--iso-flops", action="store_true",
                        help="Match estimated training matrix FLOPs to one MoE pass")
    parser.add_argument("--cuda", action="store_true", help="Use BF16 CUDA for --smoke only")
    parser.add_argument("--current-env", action="store_true", help="Use existing VM environment and skip installation")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "scale-work",
                        help="Persistent directory for data, runs and resumable state")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46],
                        help="Independent seeds (default: canonical 42 43 44 45 46)")
    # Keep the old spelling as a local smoke/diagnostic convenience, but never
    # let it silently turn a real VM study into a one-seed comparison.
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--max-updates", type=int,
                        help="Stop after this many additional updates across the study")
    parser.add_argument("--workers", type=int, default=1,
                        help="Run seed groups concurrently (one visible GPU per worker)")
    parser.add_argument("--devices", type=int, nargs="+",
                        help="Distinct physical GPU IDs; required when --workers > 1")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cuda and not args.smoke and not args.worker:
        parser.error("--cuda applies to --smoke only. --vm always uses CUDA.")
    if args.max_updates is not None and (args.max_updates <= 0 or args.plan):
        parser.error("--max-updates requires training and a positive count")
    if args.seed is not None:
        if args.vm:
            parser.error("--vm requires all five canonical seeds; use --seeds 42 43 44 45 46")
        args.seeds = [args.seed]
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be non-empty and unique")
    if any(seed not in (42, 43, 44, 45, 46) for seed in args.seeds):
        parser.error("Study seeds must be drawn from the canonical set 42 43 44 45 46")
    if args.vm and tuple(args.seeds) != (42, 43, 44, 45, 46) and not args.worker:
        parser.error("--vm requires the canonical five seeds: 42 43 44 45 46")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.workers > 1:
        if not (args.vm or (args.smoke and args.cuda)):
            parser.error("Concurrent seed workers require --vm or --smoke --cuda")
        if args.devices is None or len(args.devices) != args.workers:
            parser.error("Provide one --devices ID per worker")
        if len(set(args.devices)) != len(args.devices) or any(i < 0 for i in args.devices):
            parser.error("GPU IDs must be distinct non-negative integers")
        if args.workers > len(args.seeds):
            parser.error("Cannot run more workers than seeds")
        if args.max_updates is not None:
            parser.error("--max-updates cannot be combined with parallel workers")
    if args.vm and not args.current_env:
        bootstrap()
    if args.workers > 1 and not args.worker:
        # Each child sees exactly one GPU (as logical cuda:0), and owns a
        # disjoint seed set. The same work directory shares one packed corpus;
        # per-seed and corpus file locks protect restart and preparation.
        groups = [args.seeds[i::args.workers] for i in range(args.workers)]
        children = []
        for device, seeds in zip(args.devices, groups):
            command = [sys.executable, str(Path(__file__).resolve()),
                       "--current-env", "--worker", "--work-dir",
                       str(args.work_dir.expanduser().resolve()), "--seeds",
                       *map(str, seeds)]
            if args.vm:
                command.append("--vm")
            else:
                command.extend(["--smoke", "--cuda"])
            if args.iso_flops:
                command.append("--iso-flops")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(device)
            env["PYTHONUNBUFFERED"] = "1"
            children.append(subprocess.Popen(command, env=env))
        statuses = [child.wait() for child in children]
        if any(statuses):
            raise SystemExit(f"Seed worker failure: exit codes {statuses}; rerun to resume checkpoints")
        sys.path.insert(0, str(ROOT / "code"))
        from more.scale_matrix import run_study
        report = run_study(args.work_dir.expanduser().resolve(), seeds=args.seeds,
                           smoke=args.smoke, cuda=True, iso_flops=args.iso_flops)
        if not report.get("complete"):
            raise SystemExit("Workers finished but the five-seed comparison is incomplete")
        return
    if args.plan or (args.smoke and not args.cuda):
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, str(ROOT / "code"))
    from more.scale_matrix import run_study
    run_study(args.work_dir.expanduser().resolve(), seeds=args.seeds, smoke=args.smoke,
              cuda=args.cuda or args.vm, plan_only=args.plan, max_updates=args.max_updates,
              allow_subset=args.worker, iso_flops=args.iso_flops)


if __name__ == "__main__":
    main()
