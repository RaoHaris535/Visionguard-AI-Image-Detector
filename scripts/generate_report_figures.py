from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

from visionguard.data.pipeline import build_dataset


def augmented_batch() -> None:
    dataset = build_dataset(
        Path("data/splits/train.csv"),
        Path("data/raw"),
        image_size=(224, 224),
        batch_size=12,
        positive_class="ai_generated",
        training=True,
        seed=42,
        preprocessing="scale_01",
    )
    images, labels = next(iter(dataset))
    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    for axis, image, label in zip(axes.flat, images.numpy(), labels.numpy(), strict=True):
        axis.imshow(np.clip(image, 0, 1))
        axis.set_title("AI generated" if label else "Real")
        axis.axis("off")
    fig.suptitle("One training batch after random augmentation and padded resizing")
    fig.tight_layout()
    fig.savefig("reports/figures/augmented_batch.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _hypothesis(path: Path, probability: float) -> str:
    with Image.open(path) as image:
        width, height = image.size
        mode = image.mode
    confidence = max(probability, 1 - probability)
    if min(width, height) < 256:
        return "Low native resolution may remove generator or camera texture cues."
    if max(width, height) / min(width, height) > 2:
        return "Extreme aspect ratio creates substantial padding and less useful image area."
    if mode not in {"RGB", "RGBA"}:
        return f"The {mode} colour mode differs from most training examples."
    if confidence < 0.6:
        return "The score is close to the boundary, suggesting overlapping visual cues."
    return "Content or style likely resembles the opposite class despite normal dimensions."


def misclassifications() -> None:
    model = tf.keras.models.load_model("models/transfer.keras")
    manifest = pd.read_csv("data/splits/test.csv")
    dataset = build_dataset(
        Path("data/splits/test.csv"),
        Path("data/raw"),
        image_size=(224, 224),
        batch_size=32,
        positive_class="ai_generated",
        training=False,
        seed=42,
        preprocessing="mobilenet_v2",
    )
    probabilities = model.predict(dataset, verbose=0).reshape(-1)
    labels = (manifest["label"] == "ai_generated").astype(int).to_numpy()
    threshold = 0.55
    predictions = (probabilities >= threshold).astype(int)
    wrong = np.flatnonzero(predictions != labels)
    ranked = sorted(wrong, key=lambda index: abs(probabilities[index] - threshold), reverse=True)[
        :10
    ]

    rows = []
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.5))
    for axis, index in zip(axes.flat, ranked, strict=True):
        record = manifest.iloc[index]
        path = Path("data/raw") / record["path"]
        probability = float(probabilities[index])
        true_label = "AI" if labels[index] else "Real"
        predicted_label = "AI" if predictions[index] else "Real"
        with Image.open(path) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(f"True {true_label} · Pred {predicted_label}\nP(AI)={probability:.2f}")
        axis.axis("off")
        rows.append(
            {
                "path": record["path"],
                "true_label": true_label,
                "predicted_label": predicted_label,
                "ai_probability": probability,
                "hypothesis": _hypothesis(path, probability),
            }
        )
    fig.suptitle("Ten highest-confidence transfer-model errors on the held-out test set")
    fig.tight_layout()
    fig.savefig("reports/figures/misclassified_grid.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    with Path("reports/misclassification_analysis.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    augmented_batch()
    misclassifications()
