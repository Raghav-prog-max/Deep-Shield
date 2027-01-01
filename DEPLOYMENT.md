# Deployment

Two ways to run the server:

- **Option A:** one container for the API and the worker, with the web page on Vercel. The public demo uses the photo-only version.
- **Option B:** everything on one Linux machine with Docker Compose, HTTPS and a password.

---

## Option A: one container and Vercel

`scripts/cloud_entrypoint.py` starts the API and the worker, and restarts the worker if it stops. Models that are missing are downloaded at the first start.

| File | Checks | Largest file | Models |
|---|---|---|---|
| `Dockerfile.hf` | Photos only | 10 MB | Downloaded while the image is built |
| `Dockerfile` | Photos and video | 200 MB | Downloaded at the first start |

### How much memory the photo server needs

**Give it 2 GB and 2 CPUs.** Measured on 1 January 2027 with two photos, one after another:

| Measurement | Docker, limited to 2 GB and 2 CPUs | Windows 11 laptop, no Docker |
|---|---|---|
| Time for each photo | 6.1 s, 12.6 s (an earlier run: 5.6 s, 8.6 s) | 10.1 s, 7.5 s |
| Peak memory, including `/api/v1/intelligence/models` | 905 MB (the higher of two runs) | 1,778 MB |

Less than 2 GB was not tested. For the laptop numbers, run `python scripts/measure_server.py`. A slower processor will take longer. Video was not measured and needs more.

**Threads:** `Dockerfile.hf` sets `OMP_NUM_THREADS` and `OPENCV_FOR_THREADS_NUM` to 2. If the server has a different number of CPUs, set both to that number. Without them, the first photo was still not finished after 69 s on 2 CPUs.

### Where to host it

Plans as of 1 January 2027. Check the current terms before you choose.

| Host | Fits? |
|---|---|
| [Render](https://render.com/docs/free) free plan | No. It has 512 MB. `render.yaml` uses a paid plan. |
| [Railway](https://railway.com/pricing) free plan | No. It has 0.5 GB. `railway.json` needs a paid plan. |
| [Hugging Face](https://huggingface.co/docs/hub/en/spaces-overview) Docker Space | Needs a paid PRO account. |
| [Modal](https://modal.com/pricing) | Has $30 of free credit a month, but needs a payment method. |
| Google Cloud Run | Needs a billing account. |

### Steps

1. Build and test the photo server:

   ```sh
   docker build -f Dockerfile.hf -t deep-shield-photos .
   docker run --rm --memory 2g --cpus 2 -p 7860:7860 -e DEEPSHIELD_TRUST_PROXY=0 deep-shield-photos
   ```

2. Deploy it with at least 2 GB of memory and one instance. Jobs are kept in a SQLite file, so a second instance would not see them.
3. Keep `DEEPSHIELD_TRUST_PROXY=1` only if the host's proxy adds `X-Forwarded-For`. Otherwise set it to `0`.
4. Open `https://<your-server>/api/v1/intelligence/limits` and check that `image_only` is `true`.
5. In Vercel, set `NEXT_PUBLIC_API_BASE_URL` to the server's address and deploy the web page again. If the page is not on `deep-shield-sooty.vercel.app`, add its address to `DEEPSHIELD_CORS_ORIGINS` on the server.

---

## Option B: Single-Host Docker Compose + Caddy HTTPS

Runs separate `api`, `worker`, `frontend`, `model-setup`, and `caddy` containers on one Linux host behind HTTPS + Basic Auth.

### Requirements
- A Linux host with Docker Engine and Docker Compose v2.
- A DNS name pointed at the host, with inbound ports `80` and `443` available.
- At least `5–10 GB` free disk space for PyTorch, checkpoints, uploaded media, and evidence.
- Review [LICENSE](LICENSE) (AGPL-3.0-only) before deployment.

### Configure and start

1. Copy `.env.production.example` to `.env.production`.
2. Set `SITE_ADDRESS`, `SITE_USER`, and `SITE_PASSWORD_HASH` (generate with `docker run --rm caddy:2-alpine caddy hash-password --plaintext '<password>'`, doubling each `$` in `.env.production`).
3. Start the services from the repository root:

   ```sh
   docker compose --env-file .env.production up -d --build
   ```

4. Follow first-boot checkpoint downloads with `docker compose logs -f model-setup api worker caddy`.
5. Open `https://<SITE_ADDRESS>`, sign in, and verify `GET https://<SITE_ADDRESS>/api/v1/intelligence/models`.

---

## Operations, Retention & Limits

- **Retention:** An uploaded file is deleted as soon as its analysis finishes. Results and evidence images are deleted after `DEEPSHIELD_RETENTION_HOURS` (default `1`). The worker checks every 5 minutes, or after the job it is running. A user can delete a job earlier with `DELETE /api/v1/intelligence/jobs/{job_id}`. `POST /api/v1/intelligence/retention/purge` removes every user's finished jobs, so it needs an `X-Admin-Token` header that matches `DEEPSHIELD_ADMIN_TOKEN`, and is off when that setting is empty.
- **Upload limits:** Enforced for every upload route in `deep_shield/api/uploads.py`.

  | Setting | Default | Meaning |
  |---|---|---|
  | `DEEPSHIELD_MAX_UPLOAD_MB` | `200` | Largest file. Images are also limited to 40 megapixels. |
  | `DEEPSHIELD_IMAGE_ONLY` | `0` | `1` refuses video. |
  | `DEEPSHIELD_UPLOADS_PER_HOUR` | `20` | Uploads per client address. `0` turns the limit off. |
  | `DEEPSHIELD_MAX_QUEUED_JOBS` | `20` | More waiting jobs than this returns `503`. |
  | `DEEPSHIELD_TRUST_PROXY` | `0` | Set `1` only behind a proxy that adds `X-Forwarded-For`. |

  File type is checked from the file's content as well as its extension.
- **Scaling:** SQLite is durable for a single host; for multi-replica API scaling, switch job storage to PostgreSQL + Redis/RQ or Celery + shared object storage.
- **Advisory Policy:** Deployment does not make outputs operationally validated; all results remain separate and advisory for human review.

### Stop Docker Compose

```sh
docker compose --env-file .env.production down
```

(`docker compose down -v` permanently removes all stored volumes.)
