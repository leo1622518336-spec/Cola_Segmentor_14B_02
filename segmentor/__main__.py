"""Command line for model inference, evaluation and retraining."""

import argparse
import csv
from pathlib import Path
from statistics import mean
import sys

from .files import ROOT, check_archive, read


def check(include_local):
    check_archive(include_local=include_local)
    with (ROOT / "results/by_work.tsv").open(encoding="utf8", newline="") as stream:
        works = [row for row in csv.DictReader(stream, delimiter="\t") if row["scope"] == "clean"]
    metrics = read(ROOT / "results/archived_scores.json")["clean"]
    totals = {key: sum(int(row[key]) for row in works) for key in (
        "hit", "predicted", "reference", "complete", "cut_tp", "cut_fp", "cut_fn"
    )}
    macro = mean(2 * int(row["hit"]) / (int(row["predicted"]) + int(row["reference"])) for row in works)
    micro = 2 * totals["hit"] / (totals["predicted"] + totals["reference"])
    tp = totals["cut_tp"]
    boundary = 2 * tp / (2 * tp + totals["cut_fp"] + totals["cut_fn"])
    if len(works) != metrics["works"] or any(totals[k] != metrics[k] for k in totals):
        raise ValueError("Archived per-work counts disagree with the summary")
    for name, value in (("macro_span_f1", macro), ("micro_span_f1", micro), ("cut_f1", boundary)):
        if abs(metrics[name] - value) > 1e-12:
            raise ValueError(f"Archived per-work counts disagree on {name}")
    return metrics


def show(scores):
    print(f"{scores['works']} works, {scores['complete']} fully annotated sentences, {scores['reference']} reference cola")
    print(f"Exact-span F1 {scores['macro_span_f1']:.2%} by work, {scores['micro_span_f1']:.2%} pooled")
    print(f"Sentence-internal boundary F1 {scores['cut_f1']:.2%}")


def main():
    parser = argparse.ArgumentParser(prog="python -m segmentor", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("check", help="verify release files and the archived metric arithmetic")
    audit.add_argument("--local", action="store_true", help="also verify the original local training data and scores")
    replay = commands.add_parser("replay", help="rerun the four held-out decodes from component scores on CPU")
    replay.add_argument("--refit", action="store_true", help="refit the fold calibrators and reselect the decode rules")
    assets = commands.add_parser("assets", help="stage or verify pinned external weights and language resources")
    assets.add_argument("--profile", choices=("all", "qwen", "mt5", "discut", "parent"), default="all")
    assets.add_argument("--verify-only", action="store_true")
    assets.add_argument("--from-workbench", type=Path, metavar="COLA_DIVIDER")
    infer = commands.add_parser("predict", help="segment new UTF-8 Latin using a released fold")
    infer.add_argument("input", type=Path)
    infer.add_argument("output", type=Path)
    infer.add_argument("--fold", type=int, required=True, choices=range(4))
    infer.add_argument("--roman-ordinals", action="store_true")
    train = commands.add_parser("train", help="fit a reader using the archived corpus, in runs/")
    train.add_argument("reader", choices=("qwen", "mt5", "discut"))
    train.add_argument("groups", help="concatenated work-group IDs, for example 12 or 123")
    args = parser.parse_args()
    try:
        if args.command == "check":
            show(check(args.local))
        elif args.command == "replay":
            from .replay import run

            show(run(args.refit))
        elif args.command == "assets":
            from .assets import PROFILES, prepare, verify

            profiles = PROFILES if args.profile == "all" else (args.profile,)
            if args.verify_only:
                verify(profiles)
            else:
                prepare(profiles, args.from_workbench)
            print("Verified resources for " + ", ".join(profiles))
        elif args.command == "predict":
            from .raw import predict_file

            predict_file(args.input, args.output, args.fold, args.roman_ordinals)
        else:
            from .training import train_reader

            train_reader(args.reader, args.groups)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
