from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import tensorflow as tf

from visionguard.tracking.mlflow_tools import configure_tracking


def main() -> None:
    parser = argparse.ArgumentParser(description="Load the champion model by MLflow alias")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model-name", default="visionguard-classifier")
    parser.add_argument("--threshold", type=float, default=0.55)
    args = parser.parse_args()
    configure_tracking("visionguard-model-development")
    model = mlflow.tensorflow.load_model(f"models:/{args.model_name}@champion")
    image = tf.io.decode_image(tf.io.read_file(str(args.image)), channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize_with_pad(image, 224, 224)
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    probability = float(model.predict(image[None, ...], verbose=0).reshape(-1)[0])
    print(
        {
            "label": "AI generated" if probability >= args.threshold else "Real",
            "ai_probability": probability,
            "threshold": args.threshold,
        }
    )


if __name__ == "__main__":
    main()
