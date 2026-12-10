"""Run or resume a baseline evaluation (needs a GPU and the ``model`` extra).

Prints the environment (GPU, library versions) and the effective config first, and a summary
(accuracy, error types, timing, peak memory, output sanity, sample predictions) at the end.

Example:
    python scripts/run_eval.py --config configs/eval_qwen15b_instruct.yaml --set data.limit=20 \
        --set run_name=smoke_qwen15b_instruct
    # On Kaggle, locate the attached Spider dataset automatically:
    python scripts/run_eval.py --config configs/eval_qwen15b_instruct.yaml --find-spider-in /kaggle/input
"""

from __future__ import annotations

import argparse
import json
import logging

import yaml

from joinery.config import config_to_dict, load_eval_config
from joinery.eval import PREDICTIONS_FILE, read_records, run_eval
from joinery.hf_generator import HFGenerator, set_seed
from joinery.kaggle import find_spider_root
from joinery.report import format_run_summary
from joinery.runinfo import environment_report
from joinery.runstats import RUN_STATS_FILE, load_run_stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="eval YAML config")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="override, e.g. data.limit=20")
    parser.add_argument("--find-spider-in", help="search this folder for the Spider root and use it as data.spider_dir")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    print("=== environment ===")
    print(json.dumps(environment_report(), indent=2))
    overrides = list(args.overrides)
    if args.find_spider_in:
        root = find_spider_root(args.find_spider_in)
        print(f"Spider root found: {root}")
        overrides.append(f"data.spider_dir={root}")
    config = load_eval_config(args.config, overrides)
    print("=== effective config ===")
    print(yaml.safe_dump(config_to_dict(config), sort_keys=False))

    set_seed(config.seed)
    metrics = run_eval(config, lambda: HFGenerator(config.model, config.generation))
    run_dir = config.run_dir()
    records = read_records(run_dir / PREDICTIONS_FILE)
    print(format_run_summary(metrics, load_run_stats(run_dir / RUN_STATS_FILE), records))
    print(f"Outputs in {run_dir}")


if __name__ == "__main__":
    main()
