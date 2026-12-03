"""Render plain black-and-white evidence excerpts for the academic report."""

from __future__ import annotations

import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "reports" / "evidence"
OUTPUT = ROOT / "reports" / "screenshots"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
BOLD_FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def render(source: str, target: str, title: str, max_lines: int = 38) -> None:
    raw = (EVIDENCE / source).read_text(encoding="utf-8").strip().splitlines()
    wrapped: list[str] = []
    for line in raw:
        wrapped.extend(textwrap.wrap(line, width=80) or [""])
    wrapped = wrapped[:max_lines]

    width = 1600
    margin = 70
    font = ImageFont.truetype(FONT_PATH, 24)
    bold = ImageFont.truetype(BOLD_FONT_PATH, 28)
    line_height = 34
    height = margin * 2 + 65 + line_height * len(wrapped)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((18, 18, width - 18, height - 18), outline="#555555", width=2)
    draw.text((margin, margin), title, fill="black", font=bold)
    y = margin + 65
    for line in wrapped:
        draw.text((margin, y), line, fill="black", font=font)
        y += line_height
    image.save(OUTPUT / target, optimize=True)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    render("environment-versions.txt", "environment-evidence.png", "Environment evidence")
    render("dvc-validation.txt", "dvc-evidence.png", "DVC evidence")
    render("model-lab-validation.txt", "model-lab-evidence.png", "Model and tuner evidence")
    render("mlflow-dagshub-summary.txt", "mlflow-dagshub-evidence.png", "MLflow and DagsHub evidence")
    render("docker-summary.txt", "docker-evidence.png", "Docker and Compose evidence")


if __name__ == "__main__":
    main()
