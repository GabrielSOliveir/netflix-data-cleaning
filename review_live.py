"""Record every live lookup including repeats. Fail on missed pass rules."""
import argparse
import json
import numpy as np
from picks_client import lookup
from ranking import Snapshot, serving_folder


def check(base_url=None, strict=True):
    snap = Snapshot()
    ids = (serving_folder().parent / "review_members.txt").read_text().splitlines()
    if len(ids) != 24 or ids[4] != ids[18]:
        raise ValueError("Incorrect review sequence")
    timings = []
    for n, member in enumerate(ids, 1):
        result = lookup(member, base_url)
        if result.error or result.ms <= 0:
            raise ValueError((member, result.error or "No latency measured"))
        i = snap.users[member]
        got = [row["title_id"] for row in result.rows]
        expected = [row["title_id"] for row in snap.rank(i)]
        if got != expected:
            raise ValueError((member, got, expected))
        if any(snap.counts[i, int(t[3:]) - 1] for t in got):
            raise ValueError((member, "previously watched"))
        if snap.matching_launch(i).any() and not set(got).intersection(
                snap.catalog[k]["title_id"] for k in np.flatnonzero(snap.matching_launch(i))):
            raise ValueError((member, "missing matching launch"))
        timings.append(result.ms)
        print(json.dumps(dict(order=n, member=member, latency_ms=result.ms, ids=got)))
    p95 = float(np.percentile(timings, 95, method="linear"))
    print(f"24 fresh HTTP calls | p95 = {p95:.3f} ms | maximum = {max(timings):.3f} ms")
    if p95 >= 50:
        if strict:
            raise SystemExit("p95 must be strictly below 50 ms")
        print("FAIL: p95 must be strictly below 50 ms. The page remains available for diagnosis.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url")
    check(parser.parse_args().base_url)
