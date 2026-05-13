import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score

os.makedirs("outputs", exist_ok=True)


def evaluate(model, data: dict) -> dict:
    """
    Evaluate primary model on test set.
    Returns dict: test_rmse, test_r2, cv_rmse, cv_std
    """
    X_test, y_test = data["X_test"], data["y_test"]
    y_pred = model.predict(X_test)

    test_rmse = root_mean_squared_error(y_test, y_pred)
    test_r2 = r2_score(y_test, y_pred)

    # Cross-val on training data
    cv_scores = cross_val_score(
        model, data["X_train"], data["y_train"],
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    cv_rmse = float(-cv_scores.mean())
    cv_std = float(cv_scores.std())

    print(f"  Test RMSE : {test_rmse:.5f}")
    print(f"  Test R²   : {test_r2:.4f}")
    print(f"  CV RMSE   : {cv_rmse:.5f} ± {cv_std:.5f}")

    # Success criteria check
    if test_rmse < 0.15 and test_r2 > 0.85:
        print("  ✓ V2 success metrics achieved")
    else:
        print("  ⚠ Success metrics not met — consider running tuning/tune.py")

    return {
        "test_rmse": round(test_rmse, 5),
        "test_r2": round(test_r2, 4),
        "cv_rmse": round(cv_rmse, 5),
        "cv_std": round(cv_std, 5),
    }


def plot_feature_importance(model, feature_names: list[str], top_n: int = 15):
    importance = model.feature_importances_
    indices = np.argsort(importance)[-top_n:]
    plt.figure(figsize=(10, 6))
    plt.barh([feature_names[i] for i in indices], importance[indices])
    plt.xlabel("Feature Importance (gain)")
    plt.title("XGBoost — Top Feature Importances")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=150)
    plt.close()
    print("✓ Saved outputs/feature_importance.png")


def plot_actual_vs_predicted(model, data: dict):
    y_pred = model.predict(data["X_test"])
    plt.figure(figsize=(7, 7))
    plt.scatter(data["y_test"], y_pred, alpha=0.3, s=10, color="steelblue")
    lim = [min(data["y_test"].min(), y_pred.min()),
           max(data["y_test"].max(), y_pred.max())]
    plt.plot(lim, lim, "r--", linewidth=1)
    plt.xlabel("Actual log(SalePrice)")
    plt.ylabel("Predicted log(SalePrice)")
    plt.title("Actual vs Predicted (Test Set)")
    plt.tight_layout()
    plt.savefig("outputs/actual_vs_predicted.png", dpi=150)
    plt.close()
    print("✓ Saved outputs/actual_vs_predicted.png")
