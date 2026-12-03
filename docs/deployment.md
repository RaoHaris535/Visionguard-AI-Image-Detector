# Render API and Vercel Interface Deployment

Deployed endpoints:

- Vercel interface: https://visionguard-ai-image-detector.vercel.app
- Render API: https://visionguard-inference-api.onrender.com

The required model API runs as a Docker web service on Render. The lightweight Flask interface can
run locally for the graded Task 8 demonstration and is also deployable to Vercel from
`deploy/vercel`. Both interfaces call the same protected Render endpoint.

## Architecture

```text
Local Flask + local PostgreSQL ─┐
                                ├── HTTPS + X-API-Key ──> Render TensorFlow API
Vercel Flask + Render PostgreSQL┘
```

The Render container downloads the exported MLflow champion from the project's GitHub release only
during process startup, verifies its SHA-256 checksum, and then reuses that model for every request.
Request handling never contacts GitHub or DagsHub.

## Required accounts

- GitHub account with access to the repository
- Render account connected to GitHub
- Vercel account connected to GitHub

## Required secret values

Generate two different random values locally:

```bash
openssl rand -hex 32
openssl rand -hex 32
```

Use one as `INFERENCE_API_KEY` on Render, Vercel, and the local Flask environment. Use the other as
the Vercel `SECRET_KEY`. Never commit either value.

## Render deployment

1. In Render, create a new Blueprint from this GitHub repository.
2. Render reads `render.yaml` and proposes the `visionguard-inference-api` web service and
   `visionguard-postgres` database.
3. Enter `INFERENCE_API_KEY` when Render requests it.
4. Apply the Blueprint and wait for the health check at `/health` to pass.
5. Record the generated `https://<service>.onrender.com` URL.

The free Render web service can spin down after 15 idle minutes, so the first request after an idle
period can take about one minute. Its filesystem is ephemeral; this is why the model is restored from
the immutable release asset at startup and prediction history is stored in PostgreSQL instead of SQLite.

## Vercel deployment

1. Import the same GitHub repository into Vercel.
2. Set the project root directory to `deploy/vercel`.
3. Set these production environment variables:
   - `SECRET_KEY`
   - `INFERENCE_API_URL` with the Render URL
   - `INFERENCE_API_KEY` with the same Render API key
   - `DATABASE_URL` with the Render PostgreSQL external URL
   - `MODEL_VERSION=visionguard-classifier@champion`
   - `MAX_UPLOAD_MB=8`
4. Deploy and verify `/`, `/health`, `/predict`, and `/history`.

The Vercel project intentionally excludes TensorFlow. It is only the interface and database client;
the heavyweight model remains in the Render container.

## Local Flask integration

Set the local untracked `.env` values:

```dotenv
INFERENCE_MODE=remote
INFERENCE_API_URL=https://<service>.onrender.com
INFERENCE_API_KEY=<same-secret-as-render>
MODEL_VERSION=visionguard-classifier@champion
```

Start the local application and submit multiple AI and real images:

```bash
uv run visionguard-web
```

The `/history` page must show `remote` as the inference source.

## API verification

Health check:

```bash
curl --fail https://<service>.onrender.com/health
```

Unauthorized request, expected status 401:

```bash
curl -i -F image=@sample.jpg https://<service>.onrender.com/predict
```

Authorized request:

```bash
curl --fail \
  -H "X-API-Key: $INFERENCE_API_KEY" \
  -F image=@sample.jpg \
  https://<service>.onrender.com/predict
```

Repeat the authorized request in Postman from a different network and capture the URL, request
header name, uploaded file field, response status, and JSON body without exposing the API key.
The importable `postman/VisionGuard.postman_collection.json` collection already contains the health
and prediction requests; its `api_key` collection variable is intentionally empty.

The public health request was verified on 2026-12-03 through Postman Cloud Agent. The first request
reached the agent's 30-second limit while the free Render service was waking; an immediate retry
returned HTTP 200 in 4.40 seconds with `model_loaded: true` and `status: healthy`. The report includes
the Postman screenshot. Authenticated multipart predictions were verified separately through the
deployed Vercel-to-Render path so the API key did not appear in report evidence.
