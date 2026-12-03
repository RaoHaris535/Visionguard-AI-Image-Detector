from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import mlflow.tensorflow
import tensorflow as tf

from visionguard.tracking.mlflow_tools import common_tags, configure_tracking


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish an already evaluated Keras model")
    parser.add_argument("--model", type=Path, default=Path("models/transfer.keras"))
    parser.add_argument(
        "--metrics", type=Path, default=Path("reports/figures/transfer_metrics.json")
    )
    parser.add_argument("--family", choices=("baseline", "transfer"), default="transfer")
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(args.model)
    configure_tracking("visionguard-model-development")
    architecture = "MobileNetV2" if args.family == "transfer" else "custom_cnn"
    with mlflow.start_run(run_name=f"{args.family}-registry-publication"):
        mlflow.log_params(
            {
                "architecture": architecture,
                "image_size": "[224, 224]",
                "batch_size": 32,
                "frozen_stage_epochs": 13 if args.family == "transfer" else 0,
                "fine_tuning_epochs": 27 if args.family == "transfer" else 0,
                "unfrozen_layers": 20 if args.family == "transfer" else 0,
                "fine_tune_learning_rate": 1e-5 if args.family == "transfer" else 0,
                "selection_policy": "validation_f1_threshold_then_single_test_evaluation",
            }
        )
        mlflow.set_tags(
            {
                **common_tags(42, "mobilenet_v2" if args.family == "transfer" else "baseline_cnn"),
                "recovery_reason": "short_lived_token_expired_after_local_evaluation",
                "evaluation_split": "held_out_test_146_images",
            }
        )
        mlflow.log_metrics({f"test_{key}": value for key, value in metrics.items()})
        mlflow.log_artifacts("reports/figures", artifact_path="figures")
        mlflow.log_artifacts("data/splits", artifact_path="splits")
        mlflow.log_artifacts("artifacts", artifact_path="evaluation")
        model_info = mlflow.tensorflow.log_model(
            model,
            name="model",
            registered_model_name="visionguard-classifier",
        )
        version = getattr(model_info, "registered_model_version", None)
        if version and args.promote:
            mlflow.MlflowClient().set_registered_model_alias(
                "visionguard-classifier", "champion", version
            )
        print(json.dumps({"run_id": mlflow.active_run().info.run_id, "version": version}))


if __name__ == "__main__":
    main()
