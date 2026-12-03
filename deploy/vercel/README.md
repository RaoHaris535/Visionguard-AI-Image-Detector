# VisionGuard Vercel Interface

This directory is the Vercel project root for the lightweight Flask interface. It never loads
TensorFlow. It sends each validated upload to the protected Render inference API and records the
returned decision in PostgreSQL when `DATABASE_URL` is configured.

Current Vercel Flask deployments detect the top-level `app` object in `app.py` without a custom
rewrite or function pattern. The project therefore uses Vercel's zero-configuration Flask preset.

Required Vercel environment variables:

- `SECRET_KEY`
- `INFERENCE_API_URL`
- `INFERENCE_API_KEY`
- `DATABASE_URL`
- `MODEL_VERSION=visionguard-classifier@champion`
- `MAX_UPLOAD_MB=8`
