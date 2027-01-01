# Deep Shield

**Shows what may have been changed in a photo or video, where, and when each check can be wrong. A person makes the final decision.**

[Open the site](https://deep-shield-sooty.vercel.app) · [See a sample case](https://deep-shield-sooty.vercel.app/sample/edited-photo)

The sample cases are saved results and always work. The public site has no analysis server connected yet, so to check your own file, [run it on your computer](#run-it).

![Sample result: a copied part of a coffee photo is marked. A second check wrongly says the photo is AI-generated, and the page says so.](docs/images/sample-result.jpg)

## What it does

- **Marks the evidence.** Matching areas are boxed on the photo. Moments in a video are blocks on a timeline.
- **Keeps every check separate.** There is no overall "real" or "fake" score.
- **Says when it may be wrong.** Each result names the common reasons, and "unclear" is a normal answer.
- **Records a human decision.** The reviewer's choice and reason go into a PDF report.
- **Limits what it keeps.** The uploaded file is deleted after the check, and the result about an hour later.

It does not recognise people, and it does not say who did something or why.

## How it works

```mermaid
flowchart LR
    Web["Web page (Next.js)"] -->|upload| API["API (FastAPI)"]
    API -->|job| Queue[("SQLite queue")]
    Queue --> Worker
    Worker --> Edits["Copied areas and edit maps (SIFT, OpenCV)"]
    Worker --> Faces["Altered faces and AI images (SigLIP2 + trained heads)"]
    Worker --> Objects["People and bags (YOLOS-tiny)"]
    Worker --> Events["Video events (rules + GRU)"]
    Edits & Faces & Objects & Events --> Result["Separate results, evidence images, PDF"]
    Result -->|live updates| Web
```

The worker saves each result as soon as it is ready, so the page can show it while other checks run. [Module details](docs/modules.md) cover the API, settings and limits.

## Measured results

A check can answer "unclear". "Right" counts only the files where it gave an answer.

| Check | Test files | Gave an answer | Right | ROC-AUC |
|---|---|---|---|---|
| AI-generated image | 240 pictures | 91% | 204 of 218 | 0.974 |
| Altered face, photos | 651 faces | 56% | 349 of 364 | 0.935 |
| **Altered face, video frames (weak)** | 315 faces | 27% | 67 of 84 | 0.638 |
| **Altered face, whole videos (weak)** | 40 videos | 25% | 8 of 10 | 0.613 |

ROC-AUC is 1.0 for perfect ranking and 0.5 for guessing.

| Check | Result |
|---|---|
| **Copied area (misses many)** | Found 7 of 16 copied areas. Wrongly flagged 0 of 16 untouched photos. |
| **Unusual movement (weak)** | Flagged 3 of 6 normal CCTV clips and 2 of 6 clips with an incident. |

Recompute the numbers:

```sh
python scripts/check_reported_metrics.py         # AI images, faces, videos, movement: from saved scores
python scripts/evaluate_all.py --copied-areas    # copied areas: runs the check again
```

The AI-image test pictures come from the same two datasets as the training pictures, so expect worse results on other photos. Both real photos in our sample cases are wrongly flagged as AI-generated.

## Run it

You need Python 3.11 or 3.13 and Node.js 20 or newer. The models take about 400 MB.

```sh
python -m venv .venv
.venv\Scripts\activate                  # Linux or macOS: source .venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
python scripts/download_models.py
python scripts/download_m01_model.py
```

Then use three terminals. Activate `.venv` in the first two.

```sh
uvicorn deep_shield.api.main:app --port 8002
python -m deep_shield.jobs.worker
cd frontend && npm ci && npm run dev    # open http://127.0.0.1:3000
```

To put the photo checks online, see [DEPLOYMENT.md](DEPLOYMENT.md). The server needs at least 2 GB of memory.

## Test it

Set `DEEPSHIELD_M02_BACKEND=stub` for the first command, so it uses a stand-in for the large face and image models. The second uses the real models.

```sh
pytest -q --ignore=tests/test_deep_models_media.py
pytest -q tests/test_deep_models_media.py
cd frontend && npm run typecheck && npm run build
```

On 1 January 2027 the first gave 73 passed and 1 skipped, and the second 3 passed. CI runs the first command, the type check and the build on every pull request.

## Known limits

- Results are leads for a person to look at, not proof. "Nothing found" does not mean a file is genuine.
- Face checks on compressed video are weak, as the table shows.
- The copied-area check can match repeated patterns such as tiles, and misses flat areas such as sky.
- Anyone with a result's ID can open it and set its decision. There are no user accounts.
- The PDF cannot show a reason written in Hindi.
- The queue is one SQLite file, so the server runs on one machine.

## Team and contributions

From the git history of `main`:

| Person | Main work |
|---|---|
| [Raghav](https://github.com/Raghav-prog-max) | People and bag detection, video event rules, linking of results, job queue and worker, PDF reports, first web page and deployment |
| [Udbhav](https://github.com/udbhav968-creator) | Face and AI-image checks, photo edit checks, model training and evaluation, movement model, tests, landing page, CI |

## Licence

[AGPL-3.0](LICENSE). The YOLOS-tiny and SigLIP2 models are Apache-2.0. Sources of the sample photos are in [eval/examples](eval/examples/README.md).
