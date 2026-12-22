import argparse
import csv
import traceback
from datetime import datetime
from pathlib import Path

from data import DATASETS
from train import ROOT, add_options, load_config, run


def main():
    parser = argparse.ArgumentParser(description="Run STC-CPR on the selected datasets.")
    add_options(parser)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument(
        "--ratios", "--ratio", type=int, nargs="+", choices=(30, 50), default=(50, 30)
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jobs = []
    for ratio in dict.fromkeys(args.ratios):
        for dataset in dict.fromkeys(args.datasets):
            config = load_config(ROOT / "configs" / f"{dataset}_{ratio}.json", args)
            if (config["dataset"], config["unknown_ratio"]) != (dataset, ratio):
                parser.error(f"Configuration mismatch for {dataset}_{ratio}")
            jobs.append(config)

    if args.dry_run or args.inspect_only:
        for config in jobs:
            if args.dry_run:
                print(config["dataset"], config["unknown_ratio"], args.split_id, config["seed"])
            else:
                run(config, args, args.output_root)
        return 0

    folder = args.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print(f"Results: {folder}")
    failures = 0
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "dataset",
                "unknown_ratio",
                "split_id",
                "seed",
                "status",
                "best_epoch",
                "val_mae",
                "test_mae",
                "test_rmse",
                "test_mre",
            ]
        )
        for index, config in enumerate(jobs, 1):
            print(f"[{index}/{len(jobs)}]", end=" ", flush=True)
            row = [config["dataset"], config["unknown_ratio"], args.split_id, config["seed"]]
            try:
                result = run(config, args, folder)
                metrics = result["clean_test_metrics"]
                row.extend(
                    [
                        "ok",
                        result["best_epoch"],
                        result["best_validation_metrics"]["mae"],
                        metrics["mae"],
                        metrics["rmse"],
                        metrics["mre"],
                    ]
                )
            except Exception:
                traceback.print_exc()
                failures += 1
                row.extend(["failed", "", "", "", "", ""])
            writer.writerow(row)
            stream.flush()
    print(f"Completed {len(jobs) - failures}/{len(jobs)} runs.")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
