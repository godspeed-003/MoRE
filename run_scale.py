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
    mode.add_argument("--smoke", action="store_true", help="Tiny offline five-epoch matrix on CPU")
    parser.add_argument("--cuda", action="store_true", help="Use BF16 CUDA for --smoke only")
    parser.add_argument("--current-env", action="store_true", help="Use existing VM environment and skip installation")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "scale-work",
                        help="Persistent directory for data, runs and resumable state")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-updates", type=int, help="Stop after this many additional updates across all arms")
    args = parser.parse_args()
    if args.cuda and not args.smoke:
        parser.error("--cuda applies to --smoke only. --vm always uses CUDA.")
    if args.max_updates is not None and (args.max_updates <= 0 or args.plan):
        parser.error("--max-updates requires training and a positive count")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed outside the NumPy range")
    if args.vm and not args.current_env:
        bootstrap()
    if args.plan or (args.smoke and not args.cuda):
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, str(ROOT / "code"))
    from more.scale_matrix import run
    run(args.work_dir.expanduser().resolve(), seed=args.seed, smoke=args.smoke,
        cuda=args.cuda or args.vm, plan_only=args.plan, max_updates=args.max_updates)


if __name__ == "__main__":
    main()
