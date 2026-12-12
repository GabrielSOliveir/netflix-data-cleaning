# Member top picks · Zero, stage 4

[Guia em português para retomar o projeto](GUIA_ZERO.md) · [Decision history](DECISIONS.md) · [Response schema](contract.json)

A Streamlit page calls FastAPI on each lookup. Qdrant retrieves all 300 catalog candidates using the trained dot product. The service excludes every recorded play through 9 November 2026, blends content for sparse titles and applies one discovery rule for a new series.

## Run a self-contained demo

Use Python 3.11. The public demo uses synthetic histories and the existing public title names and genres. The app labels demo mode. A clean checkout contains no private serving state.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ui.txt
export OPENBLAS_NUM_THREADS=1
export PICKS_DEMO=1
python make_demo.py
python -m unittest -v
python run_review.py
```

Open [Member top picks](http://127.0.0.1:8501) and try `M-10042`, then `M-10073` for a matching launch and `M-99999` for a missing profile. [API docs](http://127.0.0.1:8000/docs) are local. Ctrl+C stops both services. Run `python run_review.py --check-only` for a noninteractive check that exits with an error if P95 is at least 50 ms.

To start services separately, use the same activated environment and mode in **both** terminals, from the repository root.

```sh
# Terminal 1
python -m uvicorn api:app --host 127.0.0.1 --port 8000
# Terminal 2
python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

The standalone page accepts `PICKS_API_URL`. The launcher always uses the local API. Qdrant runs in memory unless `QDRANT_URL` points to a trusted server. Use one startup worker. Each export gets its own collection to avoid mixing old and new vector schemas.

## Run the original review privately

Use the same environment, with the original two CSV files under `data/`. The prepared Mac checkout also has [Iniciar.command](Iniciar.command), which creates a virtual environment if necessary, installs dependencies on first use, then starts the private review. It requires an existing private export.

```sh
unset PICKS_DEMO
export OPENBLAS_NUM_THREADS=1
catalog="data/Netflix title catalog, November 2026.csv"
events="data/Netflix viewing events export, 17 Aug to 16 Nov 2026.csv"
python build_snapshot.py --catalog "$catalog" --events "$events"
python evaluate_snapshot.py --catalog "$catalog" --events "$events"
python run_review.py
```

The 24 Member ID cells from the review sheet belong in `private/review_members.txt`, one per line in review order, including the repeat. The prepared Mac checkout contains that list. With a missing list the launcher skips the benchmark and still serves the page. To run it against an existing API, use `python review_live.py`. Keep the original files, per-member export, list and logs local. Only synthetic data is used by CI.

## Evidence and boundaries

| Question | Population | Result |
|---|---|---|
| Predict the next new title after the common cutoff | 171 eligible members, 10–16 Nov | Popular unseen 32 hits, learned 112, hybrid 112 |
| Exclude every recorded play in the review window | 599 known members | 10 unique titles per profile, no overlap with the source history |
| Surface the release in the December catalog | 47 profiles with a strict genre majority | 47 of 47 with the discovery policy, 0 of 47 with learned scores alone |
| Check live HTTP timing in CI | 24 synthetic requests | [Example run](https://github.com/GabrielSOliveir/netflix-data-cleaning/actions/runs/49002783033) measured P95 6.808 ms on the runner |

The latency target for the original 24 requests must be checked separately on the review machine. The new series was unavailable during the historical test. Its later inclusion is a policy check, not a measured gain in engagement. The score is the final ordering value, not a probability. [Details and formulas](GUIA_ZERO.md).

## Archived training exercise · per-member split

The sections below reproduce the earlier research task. They use different data boundaries from the operational snapshot. Do not feed their holdout or checkpoints to the current API.

A small training project: clean viewing events using a title catalog, then split them per member.
Python 3.9+. Cleaning and the top 10 need no packages; the model needs Python 3.10+ and
`pip install -r requirements.txt`. The raw files are not in this repository: put them in `data/`.

## Run

```sh
python3 clean_data.py \
  --catalog "data/Netflix title catalog, November 2026.csv" \
  --events "data/Netflix viewing events export, 17 Aug to 16 Nov 2026.csv" \
  --out data/clean
python3 -m unittest test_clean_data test_popular_top10
```

For another dataset, change the paths. Column names are options too: see `python3 clean_data.py --help`.

## Rules

1. Watch time above the title's catalog runtime: the record is removed.
2. Blank watch time: the record is removed.
3. `completed` is `True` only when the watch time equals the catalog runtime.
4. For each member, holdout is the last watch of a catalog title they had not watched before. Train is every
   watch before it. Same timestamp: the higher title id counts as later.
5. Every watch after the member's own holdout watch is removed.
6. Members without one holdout title and one watch before it stay whole in train.

## Result

| File in `data/clean` | Rows | Members | Dates | Completed |
|---|---|---|---|---|
| `train.csv` | 3,140 | 598 | 17 Aug to 15 Nov 2026 | 1 |
| `holdout.csv` | 585 (one per member) | 585 | 25 Aug to 16 Nov 2026 | 0 |

Of 5,000 events, 1,000 were removed for exceeding the runtime and 74 for a blank watch time, which leaves 3,926.
Of those, 201 are after the member's own holdout watch and were removed: 41 repeats of the holdout title and
160 other titles (3,140 + 585 + 201 = 3,926). 13 members have no holdout row; their 18 watches stay in train.
Two columns are added: `completed_raw` (the original value) and `completed_check` (`verified`, or
`no_runtime` when the catalog has no runtime). **Do not use these two columns as model features.**

## Popular top 10

One list for every member: the 10 catalog titles with the most rows in `train.csv`. The holdout
is read only to stop the script if any of its rows is in train. The catalog file must be in `data/`.

```sh
python3 popular_top10.py --train data/clean/train.csv \
  --catalog "data/Netflix title catalog, November 2026.csv" \
  --holdout data/clean/holdout.csv --out data/baseline/popular_top10.csv
```

TT-0412, TT-0347 and TT-0588 have enough views for the list but are not in the catalog, so they are left out.

## Two-tower model

**Finding:** the model beats the popular top 10, but a simple favourite-genre rule beats the model.

Member tower: genres and other catalog features of the titles watched, plus country, profile and device.
Title tower: catalog features plus a small vector per title. Both give 64 numbers. The score is their dot product
plus one popularity bias per title. The historical briefs are in [PROMPT.md](PROMPT.md). Only unwatched catalog titles are recommended.

```sh
python3 train_two_tower.py tune --train data/clean/train.csv \
  --catalog "data/Netflix title catalog, November 2026.csv"
python3 train_two_tower.py final --train data/clean/train.csv --holdout data/clean/holdout.csv \
  --catalog "data/Netflix title catalog, November 2026.csv" --popular data/baseline/popular_top10.csv
```

`tune` uses a validation set cut from train and logs one run per setting to W&B (project `netflix-zero`). It needs
`WANDB_API_KEY` in `.env`. `final` reads the holdout and refuses to run again while `results.json` exists in its
output folder. `models/` is not in git. Holdout result, 585 members:

| List | hit@10 | NDCG@10 | Hits |
|---|---|---|---|
| Popular top 10 | 0.164 | 0.097 | 96 |
| Popular, unwatched | 0.174 | 0.105 | 102 |
| Two-tower, 16 dimensions (seed 0) | 0.581 | 0.296 | 340 |
| **Two-tower, 64 dimensions (seed 0)** | **0.603** | **0.310** | **353** |
| Popular in favourite genre, unwatched (no learning) | 0.641 | 0.337 | 375 |

The 64-dimension model beats both popular lists (McNemar p < 0.001) and **loses to the genre rule** (p = 0.017):
almost all of its gain is the member's favourite genre. Over seeds 0 to 4 it gives 0.573 to 0.603 (mean 0.587) and
the 16-dimension model 0.568 to 0.600 (mean 0.585), so 64 is not clearly better than 16. The 64-dimension score is a
second look at the holdout: 64 comes from the brief, and its other settings were chosen on validation.

## Known limits

- Each member is cut at their own holdout watch, not at one date. Train, and so the top 10, includes watches by
  other members that are later than a given member's holdout watch.
- Only 1 of the 3,926 kept events equals the catalog runtime exactly, so `completed` is almost constant
  and the holdout has no completed event. A model cannot learn or be tested on this label.
- 278 kept events have no known runtime (175 with titles missing from the catalog, 103 with a blank
  runtime). Rule 1 cannot check them, and they are marked not completed.
- Of the 1,000 events above the runtime, 985 are series. A series runtime may be one episode, in which
  case the removed events may be valid views of several episodes.

The reasons for each rule are in [DECISIONS.md](DECISIONS.md).

### Archived API export

The original stage 3 experiment used 64 learned dimensions without per-title residuals or bias, plus 64 text dimensions, scored by cosine similarity. The tracked files in `serving/` and `saved_responses/` preserve that historical example. To reproduce the old API exactly use commit `cff1857`. The legacy exporter now writes to `models/legacy_export/` by default. Current inference reads `private/serving/` or the explicit synthetic demo.
