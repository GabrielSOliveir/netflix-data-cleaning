"""Fit the date-based service without changing the per-member research split."""
import argparse
from pathlib import Path
import json

import numpy as np

from build_index_data import description_features
from clean_data import clean_event, read_csv, runtime_by_title
from features import Encoder, examples, histories
from two_tower import forward, init_params, train

START = "2026-08-17"
END = "2026-11-09"
SETTINGS = dict(dim=64, hidden=32, lr=0.003, decay=2., epochs=20, seed=0)


def period(events):
    return [r for r in events if START <= r["event_datetime"][:10] <= END]


def cleaned(events, catalog):
    runtime = runtime_by_title(catalog, "title_id", "runtime_minutes", 60)
    for event in events:
        row, _ = clean_event(event, runtime.get(event["title_id"]), "watch_seconds", "completed")
        if row is not None:
            yield row


def build(events, catalog, out):
    catalog = sorted(catalog, key=lambda r: r["title_id"])
    raw = period(events)
    rows = list(cleaned(raw, catalog))
    enc = Encoder(rows, catalog)
    if enc.ids != [f"TT-{i:04}" for i in range(1, 301)]:
        raise ValueError("Expected 300 distinct catalog IDs in order")
    raw_history, fit_history = histories(raw), histories(rows)
    users = sorted(raw_history)
    # Only aggregated state is exported. An unverified play still blocks a title.
    counts = np.zeros((len(users), len(catalog)), dtype=np.int32)
    for i, member in enumerate(users):
        for event in raw_history[member]:
            j = enc.index.get(event["title_id"])
            if j is not None:
                counts[i, j] += 1
    totals = np.array([len(raw_history[m]) for m in users])
    x = np.array([enc.member(fit_history.get(m, [])) for m in users])
    support = np.bincount([enc.index[r["title_id"]] for r in rows if r["title_id"] in enc.index],
                          minlength=len(catalog))
    released = np.array([r["release_date"] <= END for r in catalog])
    data = examples(rows, enc)
    if not released[data["answer"]].all():
        raise ValueError("Positive example for a title outside the snapshot")
    # Keep the new release out of the training softmax, including negative examples.
    data["seen"][:, ~released] = True
    s = SETTINGS
    params = init_params(enc.n_member, enc.titles.shape[1], len(catalog), s["dim"],
                         s["hidden"], enc.log_pop, s["seed"])
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        train(params, data, enc.titles, s["epochs"], s["lr"], s["decay"], s["seed"])
        direct, (_, _, member_vectors, title_vectors) = forward(params, x, enc.titles)
    # DOT([member,1], [tower+own,bias]) is exactly the trained scorer.
    titles = np.column_stack((title_vectors, params["bias"])).astype("float32")
    projected = np.dot(np.column_stack((member_vectors, np.ones(len(users)))), titles.T)
    if not np.isfinite(projected).all():
        raise ValueError("Nonfinite model weights")
    np.testing.assert_allclose(direct, projected, rtol=1e-5, atol=1e-5)
    descriptions = description_features([r["description"] for r in catalog], released).astype("float32")
    out.mkdir(exist_ok=True, parents=True)
    public = [{k: r[k] for k in ("title_id", "title_name", "primary_genre")} for r in catalog]
    (out / "catalog.json").write_text(json.dumps(public, indent=2, ensure_ascii=False) + "\n")
    # Release status is metadata for the demo, never inferred from review IDs.
    launch = np.array([r["is_new_series"].lower() == "true" for r in catalog])
    np.savez_compressed(out / "vectors.npz", users=users, titles=titles, counts=counts, totals=totals,
                        support=support, launch=launch, descriptions=descriptions, features=x,
                        **{k: params[k] for k in ("mw1", "mb1", "mw2")})
    info = dict(start=START, end=END, raw_events=len(raw), clean_events=len(rows),
                known_members=len(users), members_with_clean_data=len(fit_history), settings=s,
                max_abs_score_error=float(np.max(np.abs(projected - direct))))
    (out / "snapshot.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--catalog", required=True)
    cli.add_argument("--events", required=True)
    cli.add_argument("--out", type=Path, default=Path("private/serving"))
    args = cli.parse_args()
    build(read_csv(args.events), read_csv(args.catalog), args.out)
