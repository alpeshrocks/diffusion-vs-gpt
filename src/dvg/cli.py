"""Command line: train, evaluate, report and replay the demo.

Exit code 3 from `train` or `eval` means "stopped at the time limit; run the same
command again to resume". Every long job is split this way so that it fits the
machine's shared job queue.
"""

import argparse
import logging
import sys
from pathlib import Path

INCOMPLETE = 3


def _train(args: argparse.Namespace) -> int:
    from dvg.work import Item, run_item

    item = Item(args.stage, args.kind, args.seed)
    seconds = args.max_seconds if args.max_seconds is not None else float("inf")
    done = run_item(item, Path(args.runs), Path(args.results), args.device, seconds)
    print(f"{args.stage} {args.kind} seed {args.seed}: {'finished' if done else 'paused'}")
    return 0 if done else INCOMPLETE


def _work(args: argparse.Namespace) -> int:
    from dvg.work import work

    done = work(Path(args.runs), Path(args.results), args.device, args.budget)
    print("all work finished" if done else "paused; run again to continue")
    return 0 if done else INCOMPLETE


def _freeze(args: argparse.Namespace) -> int:
    from dvg.evaluate import freeze_eval_set

    path = freeze_eval_set(Path(args.results))
    print(f"wrote {path}")
    return 0


def _toy(args: argparse.Namespace) -> int:
    from dvg.toy import run_toy

    print(f"wrote {run_toy(Path(args.results), args.seed)}")
    return 0


def _report(args: argparse.Namespace) -> int:
    from dvg.report import build_report

    written = build_report(Path(args.results), Path(args.readme))
    for path in written:
        print(f"wrote {path}")
    return 0


def _demo(args: argparse.Namespace) -> int:
    from dvg.demo import run_demo

    print(run_demo(Path(args.results), Path(args.docs), write=not args.no_write), end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dvg", description=__doc__)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--results", default="results")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train or resume one run")
    train.add_argument("--stage", choices=("pretrain", "finetune", "eval"), default="pretrain")
    train.add_argument("--kind", choices=("gpt", "diffusion"), required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--device", default="mps")
    train.add_argument("--max-seconds", type=float, default=None)
    train.set_defaults(func=_train)

    work = sub.add_parser("work", help="do pending training and evaluation within a budget")
    work.add_argument("--device", default="mps")
    work.add_argument("--budget", type=float, default=390.0, help="seconds")
    work.set_defaults(func=_work)

    freeze = sub.add_parser("freeze", help="write the frozen evaluation windows")
    freeze.set_defaults(func=_freeze)

    toy = sub.add_parser("toy", help="CPU check of the 1/t weight on a toy stream")
    toy.add_argument("--seed", type=int, default=0)
    toy.set_defaults(func=_toy)

    report = sub.add_parser("report", help="aggregate raw rows into tables")
    report.add_argument("--readme", default="README.md")
    report.set_defaults(func=_report)

    demo = sub.add_parser("demo", help="replay saved samples as text and HTML")
    demo.add_argument("--docs", default="docs")
    demo.add_argument("--no-write", action="store_true")
    demo.set_defaults(func=_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
