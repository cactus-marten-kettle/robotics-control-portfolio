"""
Robot PMSM permanent magnet temperature prediction system.

This program implements the complete workflow required by the course project:
data loading, exploratory analysis, feature engineering, model training,
evaluation, visualization, model saving, and single-sample prediction.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET_COLUMN = "pm"
PROFILE_COLUMN = "profile_id"

RAW_FEATURE_COLUMNS = [
    "u_q",
    "coolant",
    "stator_winding",
    "u_d",
    "stator_tooth",
    "motor_speed",
    "i_d",
    "i_q",
    "stator_yoke",
    "ambient",
    "torque",
    "profile_id",
]

ENGINEERED_FEATURE_COLUMNS = [
    "voltage_magnitude",
    "current_magnitude",
    "voltage_current_product",
    "stator_mean",
    "stator_max",
    "stator_min",
    "stator_range",
    "winding_to_coolant",
    "tooth_to_coolant",
    "yoke_to_coolant",
    "ambient_to_coolant",
    "abs_motor_speed",
    "abs_torque",
    "iq_abs",
    "id_abs",
]


@dataclass
class ProjectPaths:
    """All output paths used by the project."""

    base_dir: Path
    data_path: Path
    output_dir: Path
    figure_dir: Path
    model_dir: Path
    metrics_path: Path
    summary_path: Path
    prediction_sample_path: Path

    @classmethod
    def from_base(cls, base_dir: Path, data_filename: str = "data.csv") -> "ProjectPaths":
        output_dir = base_dir / "output"
        figure_dir = output_dir / "figures"
        model_dir = output_dir / "models"
        return cls(
            base_dir=base_dir,
            data_path=base_dir / data_filename,
            output_dir=output_dir,
            figure_dir=figure_dir,
            model_dir=model_dir,
            metrics_path=output_dir / "model_metrics.csv",
            summary_path=output_dir / "project_summary.json",
            prediction_sample_path=output_dir / "prediction_samples.csv",
        )

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(exist_ok=True)
        self.figure_dir.mkdir(exist_ok=True)
        self.model_dir.mkdir(exist_ok=True)


def set_reproducibility(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_dataset(data_path: Path, sample_size: int | None = 50_000) -> pd.DataFrame:
    """Load the motor dataset and optionally sample rows for faster training."""

    if not data_path.exists():
        raise FileNotFoundError(f"Cannot find dataset: {data_path}")

    usecols = RAW_FEATURE_COLUMNS + [TARGET_COLUMN]
    data = pd.read_csv(data_path, usecols=usecols)

    if sample_size is not None and sample_size > 0 and len(data) > sample_size:
        data = data.sample(n=sample_size, random_state=RANDOM_STATE).reset_index(drop=True)

    return data


def validate_dataset(data: pd.DataFrame) -> None:
    missing_columns = [
        col for col in RAW_FEATURE_COLUMNS + [TARGET_COLUMN] if col not in data.columns
    ]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    if data.empty:
        raise ValueError("Dataset is empty.")

    if data[TARGET_COLUMN].isna().all():
        raise ValueError("Target column pm contains only missing values.")


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create interpretable engineering features for PMSM temperature prediction."""

    df = data.copy()

    df["voltage_magnitude"] = np.sqrt(df["u_q"] ** 2 + df["u_d"] ** 2)
    df["current_magnitude"] = np.sqrt(df["i_q"] ** 2 + df["i_d"] ** 2)
    df["voltage_current_product"] = df["voltage_magnitude"] * df["current_magnitude"]

    stator_columns = ["stator_winding", "stator_tooth", "stator_yoke"]
    df["stator_mean"] = df[stator_columns].mean(axis=1)
    df["stator_max"] = df[stator_columns].max(axis=1)
    df["stator_min"] = df[stator_columns].min(axis=1)
    df["stator_range"] = df["stator_max"] - df["stator_min"]

    df["winding_to_coolant"] = df["stator_winding"] - df["coolant"]
    df["tooth_to_coolant"] = df["stator_tooth"] - df["coolant"]
    df["yoke_to_coolant"] = df["stator_yoke"] - df["coolant"]
    df["ambient_to_coolant"] = df["ambient"] - df["coolant"]

    df["abs_motor_speed"] = df["motor_speed"].abs()
    df["abs_torque"] = df["torque"].abs()
    df["iq_abs"] = df["i_q"].abs()
    df["id_abs"] = df["i_d"].abs()

    return df


def get_feature_columns() -> List[str]:
    return RAW_FEATURE_COLUMNS + ENGINEERED_FEATURE_COLUMNS


def build_preprocessor(feature_columns: Iterable[str]) -> ColumnTransformer:
    feature_columns = list(feature_columns)
    categorical_features = [PROFILE_COLUMN]
    numeric_features = [col for col in feature_columns if col not in categorical_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("profile", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def build_models(feature_columns: Iterable[str]) -> Dict[str, Pipeline]:
    """Create baseline and nonlinear regression models."""

    preprocessor = build_preprocessor(feature_columns)

    models: Dict[str, Pipeline] = {
        "LinearRegression": Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", LinearRegression()),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=45,
                        max_depth=16,
                        min_samples_leaf=3,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=260,
                        learning_rate=0.08,
                        max_leaf_nodes=31,
                        l2_regularization=0.01,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    return models


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    rmse = math.sqrt(mse)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": rmse,
        "R2": r2_score(y_true, y_pred),
    }


def train_and_evaluate(
    data: pd.DataFrame,
    feature_columns: List[str],
) -> Tuple[Dict[str, Pipeline], pd.DataFrame, pd.DataFrame, str]:
    """Train all models and return model objects, metrics, samples and best model name."""

    X = data[feature_columns]
    y = data[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    models = build_models(feature_columns)
    metrics_rows = []
    prediction_frames = []

    for model_name, model in models.items():
        print(f"Training {model_name} ...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metric_values = regression_metrics(y_test, y_pred)
        metric_values["model"] = model_name
        metrics_rows.append(metric_values)

        sample = pd.DataFrame(
            {
                "model": model_name,
                "actual_pm": y_test.to_numpy(),
                "predicted_pm": y_pred,
                "residual": y_test.to_numpy() - y_pred,
            }
        ).sample(n=min(3000, len(y_test)), random_state=RANDOM_STATE)
        prediction_frames.append(sample)

    metrics = pd.DataFrame(metrics_rows)[["model", "MAE", "RMSE", "R2"]]
    metrics = metrics.sort_values(["RMSE", "MAE"], ascending=[True, True]).reset_index(drop=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    best_model_name = metrics.iloc[0]["model"]

    return models, metrics, predictions, best_model_name


def save_models(models: Dict[str, Pipeline], model_dir: Path, best_model_name: str) -> None:
    for model_name, model in models.items():
        model_path = model_dir / f"{model_name}.pkl"
        with model_path.open("wb") as file:
            pickle.dump(model, file)

    best_path = model_dir / "best_model.pkl"
    with best_path.open("wb") as file:
        pickle.dump(models[best_model_name], file)


def configure_plot_style() -> None:
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.family"] = ["DejaVu Sans", "SimHei", "Microsoft YaHei"]
    plt.style.use("seaborn-v0_8-whitegrid")


def save_target_distribution(data: pd.DataFrame, figure_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    ax.hist(data[TARGET_COLUMN], bins=45, color="#3274a1", edgecolor="white")
    ax.set_title("Permanent Magnet Temperature Distribution")
    ax.set_xlabel("pm temperature")
    ax.set_ylabel("Sample count")
    fig.tight_layout()
    fig.savefig(figure_dir / "target_distribution.png")
    plt.close(fig)


def save_correlation_heatmap(data: pd.DataFrame, figure_dir: Path) -> None:
    corr_columns = [
        "pm",
        "coolant",
        "ambient",
        "stator_winding",
        "stator_tooth",
        "stator_yoke",
        "motor_speed",
        "torque",
        "current_magnitude",
        "voltage_magnitude",
    ]
    corr = data[corr_columns].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(9, 7), dpi=140)
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_columns)))
    ax.set_yticks(range(len(corr_columns)))
    ax.set_xticklabels(corr_columns, rotation=45, ha="right")
    ax.set_yticklabels(corr_columns)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for i in range(len(corr_columns)):
        for j in range(len(corr_columns)):
            value = corr.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7)

    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(figure_dir / "correlation_heatmap.png")
    plt.close(fig)


def save_metrics_bar(metrics: pd.DataFrame, figure_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=140)
    metric_names = ["MAE", "RMSE", "R2"]
    colors = ["#4c78a8", "#f58518", "#54a24b"]

    for ax, metric_name, color in zip(axes, metric_names, colors):
        ax.bar(metrics["model"], metrics[metric_name], color=color)
        ax.set_title(metric_name)
        ax.tick_params(axis="x", labelrotation=25)
        for index, value in enumerate(metrics[metric_name]):
            ax.text(index, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Model Evaluation Comparison")
    fig.tight_layout()
    fig.savefig(figure_dir / "model_metrics.png")
    plt.close(fig)


def save_prediction_scatter(
    predictions: pd.DataFrame, best_model_name: str, figure_dir: Path
) -> None:
    best_predictions = predictions[predictions["model"] == best_model_name]

    fig, ax = plt.subplots(figsize=(6, 6), dpi=140)
    ax.scatter(
        best_predictions["actual_pm"],
        best_predictions["predicted_pm"],
        s=9,
        alpha=0.45,
        color="#4c78a8",
    )
    min_value = min(best_predictions["actual_pm"].min(), best_predictions["predicted_pm"].min())
    max_value = max(best_predictions["actual_pm"].max(), best_predictions["predicted_pm"].max())
    ax.plot([min_value, max_value], [min_value, max_value], color="#d62728", linewidth=1.5)
    ax.set_title(f"Actual vs Predicted PM Temperature ({best_model_name})")
    ax.set_xlabel("Actual pm")
    ax.set_ylabel("Predicted pm")
    fig.tight_layout()
    fig.savefig(figure_dir / "best_model_prediction_scatter.png")
    plt.close(fig)


def save_residual_distribution(
    predictions: pd.DataFrame, best_model_name: str, figure_dir: Path
) -> None:
    best_predictions = predictions[predictions["model"] == best_model_name]

    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    ax.hist(best_predictions["residual"], bins=45, color="#72b7b2", edgecolor="white")
    ax.axvline(0, color="#d62728", linestyle="--", linewidth=1.5)
    ax.set_title(f"Residual Distribution ({best_model_name})")
    ax.set_xlabel("Actual pm - Predicted pm")
    ax.set_ylabel("Sample count")
    fig.tight_layout()
    fig.savefig(figure_dir / "best_model_residuals.png")
    plt.close(fig)


def get_feature_names(pipeline: Pipeline, feature_columns: List[str]) -> List[str]:
    preprocessor = pipeline.named_steps["preprocess"]
    numeric_features = [col for col in feature_columns if col != PROFILE_COLUMN]

    try:
        onehot = preprocessor.named_transformers_["profile"].named_steps["onehot"]
        profile_names = onehot.get_feature_names_out([PROFILE_COLUMN]).tolist()
    except Exception:
        profile_names = [PROFILE_COLUMN]

    return numeric_features + profile_names


def save_feature_importance(
    models: Dict[str, Pipeline],
    best_model_name: str,
    feature_columns: List[str],
    figure_dir: Path,
) -> None:
    model = models[best_model_name].named_steps["model"]

    if not hasattr(model, "feature_importances_"):
        fallback_name = "RandomForest"
        model = models[fallback_name].named_steps["model"]
        pipeline = models[fallback_name]
        title_model_name = fallback_name
    else:
        pipeline = models[best_model_name]
        title_model_name = best_model_name

    if not hasattr(model, "feature_importances_"):
        return

    feature_names = get_feature_names(pipeline, feature_columns)
    importances = pd.DataFrame(
        {
            "feature": feature_names[: len(model.feature_importances_)],
            "importance": model.feature_importances_,
        }
    )
    importances = importances.sort_values("importance", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(9, 6), dpi=140)
    ax.barh(importances["feature"][::-1], importances["importance"][::-1], color="#59a14f")
    ax.set_title(f"Top Feature Importances ({title_model_name})")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(figure_dir / "feature_importance.png")
    plt.close(fig)


def create_visualizations(
    data: pd.DataFrame,
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    models: Dict[str, Pipeline],
    best_model_name: str,
    feature_columns: List[str],
    figure_dir: Path,
) -> None:
    configure_plot_style()
    save_target_distribution(data, figure_dir)
    save_correlation_heatmap(data, figure_dir)
    save_metrics_bar(metrics, figure_dir)
    save_prediction_scatter(predictions, best_model_name, figure_dir)
    save_residual_distribution(predictions, best_model_name, figure_dir)
    save_feature_importance(models, best_model_name, feature_columns, figure_dir)


def build_summary(
    data: pd.DataFrame,
    metrics: pd.DataFrame,
    best_model_name: str,
    sample_size: int | None,
) -> Dict[str, object]:
    target = data[TARGET_COLUMN]
    return {
        "sample_size": int(len(data)),
        "requested_sample_size": sample_size,
        "feature_count": len(get_feature_columns()),
        "best_model": best_model_name,
        "target_min": float(target.min()),
        "target_max": float(target.max()),
        "target_mean": float(target.mean()),
        "target_std": float(target.std()),
        "metrics": metrics.to_dict(orient="records"),
    }


def save_outputs(
    paths: ProjectPaths,
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    summary: Dict[str, object],
) -> None:
    metrics.to_csv(paths.metrics_path, index=False, encoding="utf-8-sig")
    predictions.to_csv(paths.prediction_sample_path, index=False, encoding="utf-8-sig")
    with paths.summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)


def predict_single_sample(model_path: Path, sample: Dict[str, float]) -> float:
    """Load the saved model and predict one sample."""

    with model_path.open("rb") as file:
        model = pickle.load(file)

    sample_df = pd.DataFrame([sample])
    sample_df = add_engineered_features(sample_df)
    feature_columns = get_feature_columns()
    prediction = model.predict(sample_df[feature_columns])
    return float(prediction[0])


def example_prediction(paths: ProjectPaths, data: pd.DataFrame) -> float:
    sample = data.iloc[0][RAW_FEATURE_COLUMNS].to_dict()
    return predict_single_sample(paths.model_dir / "best_model.pkl", sample)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PMSM permanent magnet temperature models.")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=50_000,
        help="Number of rows sampled from data.csv. Use 0 to train on all rows.",
    )
    parser.add_argument(
        "--data",
        default="data.csv",
        help="CSV file name under the project directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_reproducibility()

    base_dir = Path(__file__).resolve().parent
    paths = ProjectPaths.from_base(base_dir, args.data)
    paths.ensure_dirs()

    sample_size = None if args.sample_size == 0 else args.sample_size
    print("Loading dataset ...")
    raw_data = load_dataset(paths.data_path, sample_size=sample_size)
    validate_dataset(raw_data)

    print("Engineering features ...")
    data = add_engineered_features(raw_data)
    feature_columns = get_feature_columns()

    print("Training and evaluating models ...")
    models, metrics, predictions, best_model_name = train_and_evaluate(data, feature_columns)

    print("Saving models ...")
    save_models(models, paths.model_dir, best_model_name)

    print("Creating visualizations ...")
    create_visualizations(
        data=data,
        metrics=metrics,
        predictions=predictions,
        models=models,
        best_model_name=best_model_name,
        feature_columns=feature_columns,
        figure_dir=paths.figure_dir,
    )

    summary = build_summary(data, metrics, best_model_name, sample_size)
    summary["example_prediction"] = example_prediction(paths, raw_data)
    save_outputs(paths, metrics, predictions, summary)

    print("\nModel metrics:")
    print(metrics.to_string(index=False))
    print(f"\nBest model: {best_model_name}")
    print(f"Outputs saved to: {paths.output_dir}")


if __name__ == "__main__":
    main()
