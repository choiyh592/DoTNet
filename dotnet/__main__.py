"""Command-line entry point.

    python -m dotnet extract          # PSG reports -> images, CSV, ColQwen2 embeddings
    python -m dotnet train            # image-only pooler + mm_fcn multimodal model
    python -m dotnet infer            # predictions, metrics, stats, tables, figures
    python -m dotnet explain          # SHAP, interaction indices, document saliency

Every stage reads config.yaml. Override any leaf without editing the file:

    python -m dotnet infer --set eval.horizons='["5yr"]' --set eval.n_bootstrap=200
"""

from __future__ import annotations

import argparse
import sys

from . import config as cfgmod


def _parser() -> argparse.ArgumentParser:
    # -c / --set live on the subcommands (`dotnet infer -c other.yaml`), not before
    # them, so there is only one accepted position for them.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-c", "--config", default=cfgmod.DEFAULT_CONFIG,
                        help="path to config.yaml (default: %(default)s)")
    common.add_argument("--set", dest="overrides", action="append", metavar="KEY=VALUE",
                        default=[],
                        help="override one config leaf, e.g. --set eval.n_bootstrap=200. "
                             "Repeatable. VALUE is parsed as YAML.")

    p = argparse.ArgumentParser(prog="dotnet", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)

    sub.add_parser("extract", parents=[common],
                   help="PSG reports -> images, parsed CSV, ColQwen2 embeddings")
    sub.add_parser("train", parents=[common],
                   help="train the image-only pooler and the mm_fcn model")

    inf = sub.add_parser("infer", parents=[common],
                         help="run inference and build the full report")
    inf.add_argument("--self-test", action="store_true",
                     help="exercise every non-inference code path on synthetic predictions")
    inf.add_argument("--from-cache", metavar="DIR",
                     help="rebuild everything from an existing predictions/ dir (no model loading)")

    exp = sub.add_parser("explain", parents=[common],
                         help="SHAP values, interaction indices, document saliency")
    exp.add_argument("--self-test", action="store_true",
                     help="check the Shapley/interaction estimators against an analytic game")
    exp.add_argument("--dry-run", action="store_true",
                     help="print the evaluation budget and exit without computing")
    return p


def main(argv=None) -> None:
    args = _parser().parse_args(argv if argv is not None else sys.argv[1:])

    # Flags that are just sugar for a config override, applied before loading so
    # they go through the same validation as anything written in the YAML.
    overrides = list(args.overrides)
    if getattr(args, "from_cache", None):
        overrides.append(f"eval.from_cache={args.from_cache}")
    if getattr(args, "dry_run", False):
        overrides.append("explain.dry_run=true")

    cfg = cfgmod.load(args.config, overrides)

    if args.stage == "extract":
        from . import extract
        extract.run(cfg)
    elif args.stage == "train":
        from . import train
        train.run(cfg)
    elif args.stage == "infer":
        from . import inference
        inference.run(cfg, self_test=args.self_test)
    elif args.stage == "explain":
        from . import explain
        explain.run(cfg, self_test=args.self_test)


if __name__ == "__main__":
    main()
