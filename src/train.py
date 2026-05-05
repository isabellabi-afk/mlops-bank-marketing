"""
Bank Marketing - MLflow Experiment Tracking
Objetivo: predecir si un cliente suscribirá un depósito a plazo (y = yes/no)
Dataset: bank-additional-full.csv (41.188 filas, 20 features + target)
"""

import argparse
import os
import warnings
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score, classification_report,
    confusion_matrix
)
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json

warnings.filterwarnings("ignore")

# ─── CONFIG ───────────────────────────────────────────────────────────────────

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "bank-additional-full.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "api", "model")
EXPERIMENT_NAME = "bank_marketing_subscription"
RANDOM_STATE = 42


# ─── DATA ─────────────────────────────────────────────────────────────────────

def load_and_preprocess(data_path: str = DATA_PATH):
    """Carga el CSV, codifica categorías y devuelve X, y."""
    df = pd.read_csv(data_path, sep=";")
    print(f"[INFO] Dataset cargado: {df.shape[0]} filas, {df.shape[1]} columnas")
    print(f"[INFO] Distribución target:\n{df['y'].value_counts(normalize=True).round(3)}")

    # Eliminar 'duration' (data leakage en producción real)
    df = df.drop(columns=["duration"])

    # Codificar target
    df["y"] = (df["y"] == "yes").astype(int)

    # Codificar variables categóricas con LabelEncoder
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    X = df.drop(columns=["y"])
    y = df["y"]

    print(f"[INFO] Features: {X.shape[1]} | Positivos (yes): {y.mean():.2%}")
    return X, y, encoders


def log_confusion_matrix(y_true, y_pred, run_id: str):
    """Guarda la matriz de confusión como artefacto."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — Run {run_id[:8]}")
    path = f"/tmp/confusion_matrix_{run_id[:8]}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(path, artifact_path="plots")


def log_feature_importance(model, feature_names, run_id: str):
    """Guarda importancia de features si el modelo la soporta."""
    if not hasattr(model, "feature_importances_"):
        return
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    importances.head(15).plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_title("Top-15 Feature Importances")
    ax.invert_yaxis()
    path = f"/tmp/feature_importance_{run_id[:8]}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(path, artifact_path="plots")


# ─── TRAIN ────────────────────────────────────────────────────────────────────

def train_and_log(
    model_name: str,
    model,
    X_train, X_test, y_train, y_test,
    params: dict,
    tags: dict = None,
    scale: bool = False,
):
    """Entrena el modelo, calcula métricas y loggea todo en MLflow."""
    with mlflow.start_run(run_name=model_name) as run:
        run_id = run.info.run_id

        # Tags
        mlflow.set_tag("model_type", model_name)
        mlflow.set_tag("dataset", "bank-additional-full")
        mlflow.set_tag("target", "term_deposit_subscription")
        if tags:
            for k, v in tags.items():
                mlflow.set_tag(k, v)

        # Pipeline opcional con escalado
        if scale:
            pipeline = Pipeline([("scaler", StandardScaler()), ("clf", model)])
        else:
            pipeline = Pipeline([("clf", model)])

        # Entrenamiento
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        # Métricas
        metrics = {
            "accuracy":  accuracy_score(y_test, y_pred),
            "f1":        f1_score(y_test, y_pred),
            "roc_auc":   roc_auc_score(y_test, y_prob),
            "precision": precision_score(y_test, y_pred),
            "recall":    recall_score(y_test, y_pred),
        }

        # CV en train para detectar overfitting
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5,
                                     scoring="roc_auc", n_jobs=-1)
        metrics["cv_roc_auc_mean"] = cv_scores.mean()
        metrics["cv_roc_auc_std"] = cv_scores.std()

        # Log params + metrics
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        # Log modelo
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            registered_model_name=f"bank_marketing_{model_name.lower().replace(' ', '_')}",
        )

        # Artefactos
        log_confusion_matrix(y_test, y_pred, run_id)
        clf = pipeline.named_steps["clf"]
        log_feature_importance(clf, X_train.columns.tolist(), run_id)

        # Classification report como artefacto texto
        report = classification_report(y_test, y_pred, target_names=["No", "Yes"])
        report_path = f"/tmp/clf_report_{run_id[:8]}.txt"
        with open(report_path, "w") as f:
            f.write(report)
        mlflow.log_artifact(report_path, artifact_path="reports")

        print(f"\n{'='*60}")
        print(f"  Run: {model_name} | ID: {run_id[:8]}")
        print(f"  AUC: {metrics['roc_auc']:.4f} | F1: {metrics['f1']:.4f} | ACC: {metrics['accuracy']:.4f}")
        print(f"  CV AUC: {metrics['cv_roc_auc_mean']:.4f} ± {metrics['cv_roc_auc_std']:.4f}")
        print(f"{'='*60}")

        return run_id, metrics, pipeline


# ─── EXPERIMENTS ──────────────────────────────────────────────────────────────

def run_all_experiments(X_train, X_test, y_train, y_test):
    """
    Lanza múltiples experimentos iterativos.
    Estrategia: Logistic Regression (baseline) → Random Forest → GradientBoosting
    con variaciones de hiperparámetros para mostrar el proceso MLflow.
    """
    results = []

    # ── 1. BASELINE: Logistic Regression ──────────────────────────────────
    for C in [0.01, 0.1, 1.0]:
        params = {"C": C, "max_iter": 1000, "solver": "lbfgs"}
        model = LogisticRegression(random_state=RANDOM_STATE, **params)
        run_id, metrics, _ = train_and_log(
            f"LogReg_C{C}", model,
            X_train, X_test, y_train, y_test,
            params=params,
            tags={"phase": "baseline", "algorithm": "logistic_regression"},
            scale=True,
        )
        results.append({"run": f"LogReg_C{C}", "run_id": run_id, **metrics})

    # ── 2. RANDOM FOREST ──────────────────────────────────────────────────
    for n_est, max_depth in [(100, None), (200, 10), (300, 15)]:
        params = {
            "n_estimators": n_est,
            "max_depth": max_depth if max_depth else "None",
            "min_samples_leaf": 5,
            "class_weight": "balanced",
        }
        model = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=max_depth,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        run_id, metrics, _ = train_and_log(
            f"RF_n{n_est}_d{max_depth}", model,
            X_train, X_test, y_train, y_test,
            params=params,
            tags={"phase": "tuning", "algorithm": "random_forest"},
        )
        results.append({"run": f"RF_n{n_est}_d{max_depth}", "run_id": run_id, **metrics})

    # ── 3. GRADIENT BOOSTING (iteración principal) ────────────────────────
    gb_configs = [
        {"n_estimators": 100, "learning_rate": 0.1,  "max_depth": 3, "subsample": 1.0},
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8},
        {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 5, "subsample": 0.8},
        {"n_estimators": 300, "learning_rate": 0.01, "max_depth": 5, "subsample": 0.7},
    ]
    for cfg in gb_configs:
        model = GradientBoostingClassifier(
            random_state=RANDOM_STATE,
            **cfg,
        )
        label = f"GB_n{cfg['n_estimators']}_lr{cfg['learning_rate']}_d{cfg['max_depth']}"
        run_id, metrics, pipeline = train_and_log(
            label, model,
            X_train, X_test, y_train, y_test,
            params=cfg,
            tags={"phase": "optimization", "algorithm": "gradient_boosting"},
        )
        results.append({"run": label, "run_id": run_id, **metrics, "_pipeline": pipeline})

    return results


# ─── SAVE BEST MODEL ──────────────────────────────────────────────────────────

def save_best_model(results, X_train, X_test, y_train, y_test):
    """Guarda el mejor pipeline (por AUC) en disco para FastAPI."""
    best = max(results, key=lambda r: r["roc_auc"])
    print(f"\n[BEST MODEL] {best['run']} | AUC={best['roc_auc']:.4f} | F1={best['f1']:.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Reutilizar el pipeline del mejor run
    pipeline = best.get("_pipeline")
    if pipeline is None:
        # Si no está en memoria (p.ej. runs anteriores), lo reconstruimos
        print("[WARN] Pipeline no encontrado en memoria, se guarda el placeholder.")
        return

    joblib.dump(pipeline, os.path.join(MODEL_DIR, "model.pkl"))

    # Guardar metadata
    meta = {
        "run": best["run"],
        "run_id": best["run_id"],
        "roc_auc": round(best["roc_auc"], 4),
        "f1": round(best["f1"], 4),
        "accuracy": round(best["accuracy"], 4),
        "features": X_train.columns.tolist(),
    }
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[INFO] Modelo guardado en {MODEL_DIR}/model.pkl")
    print(f"[INFO] Metadata guardada en {MODEL_DIR}/metadata.json")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Bank Marketing MLflow Training")
    parser.add_argument("--data", default=DATA_PATH, help="Path al CSV")
    parser.add_argument("--test-size", type=float, default=0.2, help="Proporción test")
    parser.add_argument("--tracking-uri", default="./mlruns", help="MLflow tracking URI")
    args = parser.parse_args()

    # Configurar MLflow
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    print(f"\n[MLflow] Experiment: '{EXPERIMENT_NAME}'")
    print(f"[MLflow] Tracking URI: {args.tracking_uri}\n")

    # Datos
    X, y, encoders = load_and_preprocess(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=RANDOM_STATE, stratify=y
    )
    print(f"[INFO] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # Experimentos
    results = run_all_experiments(X_train, X_test, y_train, y_test)

    # Guardar mejor modelo
    save_best_model(results, X_train, X_test, y_train, y_test)

    # Resumen final
    print("\n\n" + "="*65)
    print("  RESUMEN DE EXPERIMENTOS")
    print("="*65)
    summary = pd.DataFrame([
        {k: v for k, v in r.items() if k != "_pipeline"}
        for r in results
    ])
    print(summary[["run", "roc_auc", "f1", "accuracy", "cv_roc_auc_mean"]].to_string(index=False))
    print("="*65)
    print(f"\n✅ Lanza la UI con: mlflow ui --backend-store-uri {args.tracking_uri}")
    print("   Luego abre: http://localhost:5000\n")


if __name__ == "__main__":
    main()
