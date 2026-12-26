"""python -m common {run,report} -- run from the repo root."""
import argparse

from . import report, runner
from .config import DEFAULT_CONFIG, ROOT, SUITES, load_models


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=DEFAULT_CONFIG, help="TOML file with the models (default: models.toml)")
    common.add_argument("--model", nargs="+", metavar="NAME", help="model names from the config (default: all)")
    common.add_argument("--samples", type=int, default=runner.SAMPLES, help="rows per dataset, -1 for all (default: %(default)s)")
    common.add_argument("--results", default=runner.RESULTS, help="folder with the raw results")
    parser = argparse.ArgumentParser(prog="python -m common", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", parents=[common], help="send requests; continues where the last run stopped")
    run.add_argument("--suite", nargs="+", choices=SUITES, default=SUITES)
    run.add_argument("--dataset", nargs="+", choices=runner.DATASETS, default=runner.DATASETS)
    rep = sub.add_parser("report", parents=[common], help="write the Markdown report and one log per model")
    rep.add_argument("--out", default=ROOT / "docs" / "structured-output.md")
    rep.add_argument("--logs", default=ROOT / "logs", help="folder for the logs")
    args = parser.parse_args()

    models = load_models(args.config, args.model)
    if args.command == "report":
        return report.write(models, args.samples, args.out, args.logs, args.results)
    for m in models:
        if "schema" in args.suite:
            runner.run_schema(m, args.results)
        if "datasets" in args.suite:
            runner.run_datasets(m, args.samples, args.dataset, args.results)


if __name__ == "__main__":
    main()
