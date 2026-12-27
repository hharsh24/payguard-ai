"""Build or load the data, train the models and save the results for the dashboard.

    python run_pipeline.py                          simulate 100,000 transactions
    python run_pipeline.py --rows 50000             simulate fewer
    python run_pipeline.py --csv data/paysim.csv    use a PaySim CSV instead
"""

import argparse
import sys
import time
from pathlib import Path

from payguard.config import ARTIFACTS_DIR, FEW_TEST_FRAUDS, RANDOM_SEED, SYNTHETIC_DATA_NOTICE
from payguard.data import generate_transactions, load_csv
from payguard.training import train_and_save


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PayGuard AI.")
    parser.add_argument("--rows", type=int, default=100_000, help="rows to simulate")
    parser.add_argument("--csv", type=Path, help="PaySim-format CSV to use instead")
    parser.add_argument("--max-rows", type=int, default=500_000,
                        help="keep at most this many CSV rows (random sample)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    started = time.perf_counter()
    try:
        if args.csv:
            if not args.csv.exists():
                print(f"File not found: {args.csv.resolve()}")
                return 1
            print(f"Reading {args.csv} ...")
            df, report = load_csv(args.csv, max_rows=args.max_rows, seed=args.seed)
            for note in report.notes:
                print("  " + note)
            source = {"kind": "csv", "name": args.csv.name, "rows": len(df),
                      "notes": report.notes}
        else:
            print(f"Simulating {args.rows:,} transactions ...")
            df = generate_transactions(args.rows, seed=args.seed)
            source = {"kind": "simulated", "name": "Built-in PaySim-style generator",
                      "rows": len(df), "notes": []}
        result = train_and_save(
            df, source, seed=args.seed,
            progress=lambda fraction, text: print(f"  {fraction:4.0%}  {text}"),
        )
    except ValueError as error:
        print(f"Stopped: {error}")
        return 1

    test = result["splits"]["test"]
    print(f"\nTest period: {test['rows']:,} transactions, {test['frauds']:,} fraud "
          f"({test['frauds'] / test['rows']:.2%})")
    print(f"{'Model':<22}{'PR-AUC':>8}{'ROC-AUC':>9}{'Precision':>11}{'Recall':>8}{'F1':>7}")
    for name, m in result["metrics"].items():
        print(f"{name:<22}{m['pr_auc']:>8.3f}{m['roc_auc']:>9.3f}"
              f"{m['precision']:>11.3f}{m['recall']:>8.3f}{m['f1']:>7.3f}")
    if test["frauds"] < FEW_TEST_FRAUDS:
        print("\nWarning: few frauds in the test period, so these numbers could change a lot "
              "by chance. Use more data.")
    print(f"\n{SYNTHETIC_DATA_NOTICE}")
    print(f"\nSaved to {ARTIFACTS_DIR} in {time.perf_counter() - started:.0f}s")
    print("Next: streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
