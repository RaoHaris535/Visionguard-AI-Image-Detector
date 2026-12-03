#!/usr/bin/env sh
set -eu

python -m visionguard.inference.fetch_model
exec gunicorn \
  --bind "0.0.0.0:${PORT:-10000}" \
  --workers 1 \
  --threads 4 \
  --timeout 180 \
  "visionguard.api.app:create_api()"
