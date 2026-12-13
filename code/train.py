"""
train.py -- generic entry point. Runs any architecture from the one pipeline.

    python train.py --architecture more --config config.json

The implementation lives in the `more/` package, split into readable modules
(config, families, data, model, metrics, engine, run_context). This file is
deliberately thin: plan.md 9 mandates ONE training system, and a 1.6k-line
monolith was neither reviewable nor cheap to edit.

Architecture-specific shorthands: train_moe.py / train_mor.py / train_more.py.
"""

import sys

def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["scale"]:
        from more.scale import main as scale_main
        return scale_main(args[1:])
    from more.cli import main as original_main
    return original_main(args)


if __name__ == "__main__":
    sys.exit(main())
