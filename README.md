# face-verify-api

An open-source REST service for face comparison, built with FastAPI. It answers one question:
"are these two photos of the same person?" It can also enroll a person once and check later
photos against them. Every check is stored in PostgreSQL, so you can audit it afterwards.

> **Warning: there is no liveness detection.** The service compares faces. It does not tell
> a live person from a photo, a screen or a printed picture. Used alone, it must not be the
> only protection for anything sensitive (payments, access control, identity proofing).

## Features

- `POST /v1/detect`: find faces and report quality (size, sharpness, brightness, pose).
- `POST /v1/verify`: compare two photos (1:1).
- `POST /v1/subjects/{external_id}/enroll`, `/verify`, `DELETE`: keep 1-5 reference photos
  per person and compare new photos against them.
- `GET /v1/verifications`: check history with filters and cursor pagination.
- Three decision zones: `match`, `review` (close to the threshold, a human should look),
  `no_match`.
- API keys per client, an admin API to manage them, `Idempotency-Key` support, a bounded
  queue (`503` + `Retry-After` when overloaded), JSON logs with `X-Request-ID`.
- Face code lives in `face_core/`, which depends only on OpenCV and NumPy and can be used
  without the web service.

## Quick start (Docker)

```sh
cp .env.example .env
# Fill in DB_NAME, DB_USER, DB_PASSWORD, DB_HOST, DB_PORT, API_PORT and ADMIN_API_KEY.
# With docker compose, DB_HOST is overridden to the "db" service.
docker compose up --build
```

The image downloads the default models at build time. The database is migrated
automatically before the API starts.

Create an API client (the key is shown once):

```sh
curl -X POST http://localhost:$API_PORT/v1/admin/clients \
  -H "X-Admin-Key: $ADMIN_API_KEY" -H "Content-Type: application/json" \
  -d '{"name": "attendance"}'
# or, inside the container:
docker compose exec api python -m app.cli create-client --name attendance
```

Interactive API docs are served at `http://localhost:$API_PORT/docs`.

### Running in production

The API speaks plain HTTP and the API keys travel in headers, so never expose it directly.
docker compose publishes it on localhost only. Put a reverse proxy with TLS in front of it
(nginx, Caddy, Traefik) that forwards `https://api.example.uz` to `localhost:$API_PORT`,
and keep its request body limit at least `5 x MAX_IMAGE_MB + 1` MB. Set `API_BIND` only if
the proxy runs on another machine, and then limit access with a firewall.

## Local development

```sh
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements-dev.txt
sh scripts/download_models.sh
cp .env.example .env              # fill it in, then start PostgreSQL
alembic upgrade head
uvicorn app.main:create_app --factory --port $API_PORT
```

Checks:

```sh
ruff check . && ruff format --check .
mypy face_core app scripts tests
pytest                            # needs the PostgreSQL from .env (CI: --require-db)
```

## API examples

All `/v1/*` endpoints (except admin) need `X-API-Key`. Images are `multipart/form-data`,
JPEG or PNG, up to `MAX_IMAGE_MB`.

```sh
# Compare two photos
curl -X POST http://localhost:$API_PORT/v1/verify \
  -H "X-API-Key: $KEY" -H "Idempotency-Key: 6f1c2a0e-attendance-0001" \
  -F image1=@a.jpg -F image2=@b.jpg
```

```json
{
  "id": "0d4f...",
  "is_match": true,
  "score": 0.71,
  "threshold": 0.363,
  "decision": "match",
  "model_name": "sface",
  "model_version": "2021dec",
  "duration_ms": 31
}
```

```sh
# Enroll a person (1-5 photos), then verify a new photo against them
curl -X POST http://localhost:$API_PORT/v1/subjects/employee-42/enroll \
  -H "X-API-Key: $KEY" -F images=@front.jpg -F images=@side.jpg

curl -X POST http://localhost:$API_PORT/v1/subjects/employee-42/verify \
  -H "X-API-Key: $KEY" -F image=@new.jpg

# Delete the person and their templates
curl -X DELETE http://localhost:$API_PORT/v1/subjects/employee-42 -H "X-API-Key: $KEY"

# History
curl "http://localhost:$API_PORT/v1/verifications?subject=employee-42&limit=20" \
  -H "X-API-Key: $KEY"
```

Errors share one format and a stable `code`:

```json
{"error": {"code": "no_face", "message": "No face found", "details": {}}}
```

Codes: `no_face`, `multiple_faces`, `low_quality`, `invalid_image`, `payload_too_large`,
`validation_error`, `unauthorized`, `not_found`, `subject_not_found`, `model_mismatch`,
`idempotency_conflict`, `rate_limited`, `server_busy`, `internal_error`.

### Retries and idempotency

Send an `Idempotency-Key` with every verify request. Retrying with the same key returns the
stored result (header `Idempotent-Replayed: true`) instead of running the check again. The
same key with different images gives `409 idempotency_conflict`.

Clients should retry on network errors and on `429` and `503` (wait for `Retry-After`). Busy requests
are rejected before they are processed, so they are not written to the history.

## Configuration

Settings are read from `.env` (see `.env.example`). The database is configured with separate
keys (`DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT`), not a URL.

| Key | Meaning |
| --- | --- |
| `API_PORT` | Port the API listens on |
| `ADMIN_API_KEY` | Admin key for `/v1/admin/*`, at least 32 characters (`python -c "import secrets; print(secrets.token_urlsafe(32))"`). Empty disables the admin API |
| `FACE_ENGINE` | `sface` (default) or `buffalo_l` |
| `THRESHOLD` | Match threshold. Empty uses the engine default (0.363 / 0.40) |
| `REVIEW_MARGIN` | Width of the `review` zone below the threshold |
| `WORKERS` | Worker processes, each holds its own copy of the models |
| `MAX_QUEUE` | Waiting tasks allowed before answering `503` |
| `MAX_QUEUE_MB` | Image megabytes held by queued and running tasks before answering `503`. Keep it well below the memory limit |
| `MAX_IMAGE_MB` | Upload size limit |
| `RATE_LIMIT_PER_MINUTE` | Requests per minute for one API client (`429` above it), `0` turns it off |
| `LARGEST_FACE_ONLY` | Use the largest face instead of rejecting multi-face photos |
| `STORE_IMAGES`, `STORAGE_DIR` | Keep uploaded images on local disk (off by default) |
| `DOCS_ENABLED` | Serve the interactive docs (`/docs`, `/redoc`, `/openapi.json`). `false` hides them |
| `RETENTION_DAYS` | Age after which `python -m app.cli purge-images` deletes verification photos |

With `STORE_IMAGES` on, run `python -m app.cli purge-images` every day (cron, a scheduled
job). It deletes the photos of checks older than `RETENTION_DAYS`; the check records stay.
Reference photos of enrolled people are kept until the person is enrolled again or deleted.

## Performance

Measured on an 8-core Windows laptop, CPU only, one photo (detect + quality + embed),
30 runs (`scripts/benchmark.py`):

| Engine | Median | p95 |
| --- | --- | --- |
| `sface` (YuNet + SFace) | 13 ms | 18 ms |
| `buffalo_l` (InsightFace) | 245 ms | 525 ms |

Load test in Docker (2 CPUs, 2 GB): 500 simultaneous `/v1/verify` requests finished in about
20 s (roughly 25 req/s) with no errors. Run it yourself with `scripts/load_test.py`.

## Models and licenses

The code of this project is MIT licensed (see `LICENSE`). The models are separate works with
their own licenses:

| Model | Use | License |
| --- | --- | --- |
| YuNet (OpenCV Zoo) | face detection | MIT |
| SFace (OpenCV Zoo) | face embedding, default | Apache-2.0 |
| InsightFace `buffalo_l` | optional, more accurate | **non-commercial research use only** |

`buffalo_l` is optional and is not installed by default
(`pip install --no-deps -r requirements-insightface.txt`). Check its license before using it
in a commercial product.

## Limitations

- No liveness / anti-spoofing (see the warning above).
- Accuracy depends on photo quality. Low light, blur, large angles, masks and big age gaps
  raise the error rate. Pick the threshold for your own data and use the `review` zone.
- 1:1 only. There is no 1:N search over all enrolled people.
- Embeddings are stored unencrypted in PostgreSQL. Treat the database as sensitive
  biometric data and follow the privacy law that applies to you.
- Scores from different models are not comparable. Changing `FACE_ENGINE` after enrollment
  gives `model_mismatch` until people are enrolled again.

## Author

Ulugbek Yuldoshev
