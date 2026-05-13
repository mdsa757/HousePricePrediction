from pipeline.ingest import load_data
from pipeline.preprocess import preprocess
from pipeline.train import train_models
from pipeline.evaluate import evaluate, plot_feature_importance, plot_actual_vs_predicted


def run_pipeline(csv_path: str = "data/raw/housing.csv") -> dict:
    """
    Full training pipeline: load → preprocess → train → evaluate → save plots.
    Returns metrics dict.
    """
    print("\n=== House Price Prediction — V2 Training Pipeline ===\n")

    print("[1/4] Loading data...")
    df = load_data(csv_path)

    print("[2/4] Preprocessing...")
    data = preprocess(df)

    print("[3/4] Training models (primary + quantile bounds)...")
    models = train_models(data)

    print("[4/4] Evaluating...")
    metrics = evaluate(models["primary"], data)
    plot_feature_importance(models["primary"], data["feature_names"])
    plot_actual_vs_predicted(models["primary"], data)

    print("\n=== Pipeline Complete ===")
    print(f"  Test RMSE : {metrics['test_rmse']}")
    print(f"  Test R²   : {metrics['test_r2']}")
    return metrics
