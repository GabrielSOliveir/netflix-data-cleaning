"""Compare three frozen policies on the first eligible new title per member."""
import argparse
import json
from pathlib import Path

import numpy as np
from build_snapshot import END, cleaned, period
from clean_data import read_csv
from evaluate import score
from features import histories
from ranking import ROOT, Snapshot


def evaluate(events, catalog, folder):
    snap = Snapshot(folder)
    # Audit against the source, independently of the exported exclusion matrix.
    raw = histories(period(events))
    assert set(raw) == set(snap.users)
    checks = 0
    for m, i in snap.users.items():
        seen = {r["title_id"] for r in raw[m]}
        rec = snap.rank(i)
        ids = {r["title_id"] for r in rec}
        assert len(ids) == len(rec) == 10 and not ids & seen
        if snap.matching_launch(i).any():
            checks += 1
            assert any(snap.catalog[j]["title_id"] in ids for j in np.flatnonzero(snap.matching_launch(i)))
    # Start with the same catalog for every member at the end of Nov 9.
    release = {r["title_id"]: r["release_date"] for r in catalog}
    available = np.array([release[r["title_id"]] <= END for r in snap.catalog])
    after = [r for r in events if END < r["event_datetime"][:10] <= "2026-11-16"]
    future = histories(list(cleaned(after, catalog)))
    answers = {}
    for member, rows in future.items():
        if member not in raw:
            continue
        seen = {r["title_id"] for r in raw[member]}
        for row in rows:
            t = row["title_id"]
            if t in release and release[t] <= END and t not in seen:
                answers[member] = t
                break
    result = dict(raw_members=len(raw), matching_launch_profiles=checks, future_events=len(after),
                  future_clean_members=len(future), evaluated=len(answers), metrics={})
    for mode in ("popular", "learned", "hybrid"):
        predictions = {m: [r["title_id"] for r in snap.rank(snap.users[m], mode=mode, available=available)]
                       for m in answers}
        metrics = score(predictions, answers)
        result["metrics"][mode] = dict(hits=sum(metrics["hits"]), hit_at_10=metrics["hit"],
                                        ndcg_at_10=metrics["ndcg"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--folder", type=Path, default=ROOT / "private" / "serving")
    args = parser.parse_args()
    print(json.dumps(evaluate(read_csv(args.events), read_csv(args.catalog), args.folder), indent=2))
