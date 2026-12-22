from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def run_classification():
    wine = load_wine(as_frame=True)
    X, y = wine.data, wine.target
    # Test set is held aside until after model selection.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev
    )
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    }
    rows = []
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        score = accuracy_score(y_val, pred)
        rows.append({"model": name, "validation_accuracy": score})
        fitted[name] = model

    scores = pd.DataFrame(rows).sort_values(
        ["validation_accuracy", "model"], ascending=[False, True]
    )
    chosen_name = scores.iloc[0]["model"]
    # Refit the selected pipeline on all development data, then evaluate once on test.
    chosen = models[chosen_name]
    chosen.fit(X_dev, y_dev)
    test_pred = chosen.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_pred)

    scores.to_csv(OUT / "classification_validation.csv", index=False)
    report = classification_report(y_test, test_pred, target_names=wine.target_names, zero_division=0)
    (OUT / "classification_report.txt").write_text(
        f"Selected model: {chosen_name}\nHeld-out test accuracy: {test_accuracy:.4f}\n\n{report}",
        encoding="utf-8"
    )
    ax = scores.plot(x="model", y="validation_accuracy", kind="bar", legend=False,
                     ylim=(0, 1.05), ylabel="Validation accuracy", xlabel="Model",
                     title="Wine classification: validation comparison")
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(OUT / "classification_comparison.png", dpi=150)
    plt.close()
    return {"selected_model": chosen_name, "test_accuracy": float(test_accuracy)}

def run_regression():
    # Fictional deterministic nonlinear data; target is a continuous numerical value.
    rng = np.random.default_rng(17)
    X = np.linspace(0, 10, 120).reshape(-1, 1)
    y = 3.0 + 2.2 * X[:, 0] + 0.7 * (X[:, 0] ** 2) + rng.normal(0, 2.0, size=len(X))
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=42
    )
    models = {
        "Dummy Regressor": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Polynomial Regression (degree=2)": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False), LinearRegression()
        ),
    }
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        rows.append({
            "model": name,
            "validation_rmse": float(np.sqrt(mean_squared_error(y_val, pred))),
            "validation_r2": float(r2_score(y_val, pred)),
        })
    scores = pd.DataFrame(rows).sort_values(["validation_rmse", "model"])
    chosen_name = scores.iloc[0]["model"]
    chosen = models[chosen_name]
    chosen.fit(X_dev, y_dev)
    test_pred = chosen.predict(X_test)
    test_rmse = float(np.sqrt(mean_squared_error(y_test, test_pred)))
    test_r2 = float(r2_score(y_test, test_pred))
    scores.to_csv(OUT / "regression_validation.csv", index=False)
    (OUT / "regression_report.txt").write_text(
        f"Selected model: {chosen_name}\nHeld-out test RMSE: {test_rmse:.4f}\n"
        f"Held-out test R2: {test_r2:.4f}\n\n"
        "Feature: one synthetic numeric input x.\nTarget: continuous synthetic value y.\n",
        encoding="utf-8"
    )
    plt.figure()
    plt.scatter(X_test[:, 0], y_test, label="Actual test values")
    order = np.argsort(X_test[:, 0])
    plt.plot(X_test[order, 0], test_pred[order], label="Selected model prediction")
    plt.xlabel("Synthetic feature x")
    plt.ylabel("Synthetic target y")
    plt.title("Regression: held-out test predictions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "regression_predictions.png", dpi=150)
    plt.close()
    ax = scores.plot(x="model", y="validation_rmse", kind="bar", legend=False,
                     ylabel="Validation RMSE (lower is better)",
                     xlabel="Model", title="Regression: validation comparison")
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(OUT / "regression_comparison.png", dpi=150)
    plt.close()
    return {"selected_model": chosen_name, "test_rmse": test_rmse, "test_r2": test_r2}

def main():
    results = {
        "classification": run_classification(),
        "regression": run_regression()
    }
    (OUT / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
