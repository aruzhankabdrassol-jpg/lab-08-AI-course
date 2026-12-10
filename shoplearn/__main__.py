"""Command line: python -m shoplearn {train,evaluate,compare} ..."""
import argparse
import sys

from .checkpoint import UserError


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="shoplearn", allow_abbrev=False,
                                description="Q-learning shop manager with checkpoints.")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", allow_abbrev=False, help="learn and save a checkpoint")
    t.add_argument("--fee", type=int, required=True, help="delivery fee, integer >= 0")
    t.add_argument("--days", type=int, required=True, help="days to train in this run, integer >= 1")
    t.add_argument("--seed", type=int, required=True, help="seed, integer >= 0")
    t.add_argument("--out", required=True, help="checkpoint file to write")
    t.add_argument("--resume", help="checkpoint file to continue from")
    t.add_argument("--alpha", type=float, help="first step size in (0, 1], default 0.5")
    t.add_argument("--half-life", type=float, dest="half_life", help="step-size half-life > 0 or inf, default 50")
    t.add_argument("--epsilon", type=float, help="exploration in [0, 1], default 0.2")

    e = sub.add_parser("evaluate", allow_abbrev=False, help="score a checkpoint")
    e.add_argument("file")

    c = sub.add_parser("compare", allow_abbrev=False, help="run the three routes of Lab 07")
    c.add_argument("--fee", type=int, required=True)
    c.add_argument("--days", type=int, required=True)
    c.add_argument("--n-seeds", type=int, required=True, dest="n_seeds")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from . import train  # imported late so that argument errors are fast
    handlers = {"train": train.cmd_train, "evaluate": train.cmd_evaluate, "compare": train.cmd_compare}
    try:
        handlers[args.cmd](args)
    except UserError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # last resort: still a short message, never a traceback
        print(f"error: unexpected failure ({type(exc).__name__}: {exc})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
