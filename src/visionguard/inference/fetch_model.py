from __future__ import annotations

import hashlib
import os
from pathlib import Path

import requests


def _download_file(url: str, target: Path) -> Path:
    expected_sha256 = os.getenv("MODEL_SHA256", "").lower()
    temporary = target.with_name(f".{target.stem}.download.keras")
    digest = hashlib.sha256()
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading champion model from {url}")
    with requests.get(url, stream=True, timeout=180) as response:
        response.raise_for_status()
        with temporary.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
                    digest.update(chunk)
    actual_sha256 = digest.hexdigest()
    if expected_sha256 and actual_sha256 != expected_sha256:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"Model checksum mismatch: expected {expected_sha256}, got {actual_sha256}"
        )
    temporary.replace(target)
    print(f"Saved verified champion model to {target} ({actual_sha256})")
    return target


def fetch_champion() -> Path:
    """Download the registry champion once during service startup."""
    target = Path(os.getenv("MODEL_PATH", "/app/models/champion.keras"))
    if target.is_file() and target.stat().st_size > 0:
        print(f"Using packaged model at {target}")
        return target

    download_url = os.getenv("MODEL_DOWNLOAD_URL")
    if download_url:
        return _download_file(download_url, target)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is required when MODEL_PATH is absent")

    import mlflow
    import mlflow.tensorflow

    model_name = os.getenv("MLFLOW_MODEL_NAME", "visionguard-classifier")
    model_alias = os.getenv("MLFLOW_MODEL_ALIAS", "champion")
    mlflow.set_tracking_uri(tracking_uri)
    print(f"Downloading models:/{model_name}@{model_alias} from {tracking_uri}")
    model = mlflow.tensorflow.load_model(f"models:/{model_name}@{model_alias}")

    temporary = target.with_name(f".{target.stem}.download.keras")
    model.save(temporary)
    temporary.replace(target)
    print(f"Saved registry champion to {target}")
    return target


def main() -> None:
    fetch_champion()


if __name__ == "__main__":
    main()
