"""Prepare, train, or evaluate independently from the same experiment configuration."""

import argparse
from pathlib import Path

from rloops_llm_research.finetuning import experiment
from rloops_llm_research.finetuning.provenance import DEFAULT_CONFIG


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for name in ("prepare", "train", "evaluate"):
        stage = commands.add_parser(name)
        stage.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        if name != "prepare":
            stage.add_argument("--fold", required=True, type=int, help="Held-out test fold (one-based)")
    args = parser.parse_args()
    if args.stage == "prepare":
        experiment.prepare(args.config)
    elif args.stage == "train":
        experiment.train(args.config, args.fold)
    else:
        experiment.evaluate(args.config, args.fold)


if __name__ == "__main__":
    main()
