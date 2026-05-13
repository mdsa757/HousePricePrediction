"""
CLI entry point for V2 training.

Usage:
    python run_training.py              # train only
    python run_training.py --tune       # run Optuna first, then train
    python run_training.py --tune --trials 100
"""
import argparse
from pipeline.runner import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="House Price V2 Training")
    parser.add_argument("--tune", action="store_true", help="Run Optuna tuning before training")
    parser.add_argument("--trials", type=int, default=50, help="Number of Optuna trials (default: 50)")
    parser.add_argument("--csv", type=str, default="data/raw/housing.csv", help="Path to housing CSV")
    args = parser.parse_args()

    if args.tune:
        from tuning.tune import run_tuning
        print("Running hyperparameter tuning first...")
        run_tuning(n_trials=args.trials, csv_path=args.csv)

    run_pipeline(csv_path=args.csv)


if __name__ == "__main__":
    main()
