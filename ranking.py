"""One scorer for local evaluation and live Qdrant results."""
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def serving_folder():
    if os.getenv("PICKS_DEMO") == "1":
        return ROOT / "demo" / "serving"
    return ROOT / "private" / "serving"


def unit(x):
    return x / max(np.linalg.norm(x), 1e-12)


def percentile(scores):
    # Average rank for ties, strictly increasing for distinct scores.
    ordered = np.sort(scores)
    left = np.searchsorted(ordered, scores, side="left")
    right = np.searchsorted(ordered, scores, side="right")
    return (left + right) / (2 * len(scores))


class Snapshot:
    def __init__(self, folder=None):
        folder = folder or serving_folder()
        if not (folder / "vectors.npz").exists():
            raise FileNotFoundError("Missing snapshot. See README for private or synthetic setup.")
        self.catalog = json.loads((folder / "catalog.json").read_text())
        with np.load(folder / "vectors.npz", allow_pickle=False) as data:
            self.users = {m: i for i, m in enumerate(data["users"].tolist())}
            for k in ("titles", "features", "mw1", "mb1", "mw2", "support", "counts",
                      "descriptions", "launch", "totals"):
                setattr(self, k, data[k])
        genres = np.asarray([r["primary_genre"] for r in self.catalog])
        self.same_genre = (genres[:, None] == genres).astype(np.int32)
        self.shares = np.dot(self.counts, self.same_genre) / self.totals[:, None]
        if not all(np.isfinite(x).all() for x in (self.titles, self.descriptions, self.shares)):
            raise ValueError("Invalid serving artifact")

    def query(self, i):
        hidden = np.tanh(np.dot(self.features[i], self.mw1) + self.mb1)
        return np.append(np.dot(hidden, self.mw2), 1.).astype("float32")

    def matching_launch(self, i):
        return self.launch & (self.support == 0) & (self.shares[i] > .5) & (self.counts[i] == 0)

    def rank(self, i, learned=None, mode="hybrid", available=None):
        eligible = self.counts[i] == 0
        if available is not None:
            eligible &= available
        idx = np.flatnonzero(eligible)
        if len(idx) < 10:
            return []
        if learned is None:
            learned = np.dot(self.titles, self.query(i))
        scores = learned[idx]
        if mode == "popular":
            scores = self.support[idx]
        elif mode == "hybrid":
            profile = unit(np.dot(self.counts[i], self.descriptions))
            similarity = np.dot(self.descriptions[idx], profile)
            content = .8 * self.shares[i, idx] + .2 * np.clip(similarity, 0., 1.)
            # Remain on the learned ordering for titles with at least five clean plays.
            weight = np.minimum(self.support[idx] / 5., 1.)
            scores = weight * percentile(scores) + (1 - weight) * content
            # One discovery slot at most. No lookup-specific IDs or forced nonmatches.
            matches = np.flatnonzero(self.matching_launch(i)[idx])
            if matches.size:
                winner = matches[np.argmax(content[matches])]
                threshold = np.partition(scores, -10)[-10]
                scores[winner] = max(scores[winner], np.nextafter(threshold, np.inf))
        elif mode != "learned":
            raise ValueError(mode)
        order = np.argsort(-scores, kind="stable")[:10]
        return [dict(self.catalog[idx[k]], score=float(scores[k])) for k in order]
