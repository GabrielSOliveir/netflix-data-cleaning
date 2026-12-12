"""Retrieve the complete, small catalog using exact learned dot products."""
import hashlib

import numpy as np
from qdrant_client import models

from ranking import ROOT, Snapshot, serving_folder

COLLECTION = "netflix_dot_" + hashlib.sha256((ROOT / "serving/vectors.npz").read_bytes()).hexdigest()[:12]


class Store:
    def __init__(self, client):
        self.client = client
        self.snapshot = Snapshot()
        self.history = self.snapshot.users
        self.catalog = self.snapshot.catalog
        self.index_titles()

    def index_titles(self):
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(COLLECTION, vectors_config={
                "learned": models.VectorParams(size=65, distance=models.Distance.DOT),
                "description": models.VectorParams(size=64, distance=models.Distance.COSINE),
            })
        points = [models.PointStruct(id=i + 1, payload=row, vector={
            "learned": self.snapshot.titles[i].tolist(),
            "description": self.snapshot.descriptions[i].tolist(),
        }) for i, row in enumerate(self.catalog)]
        self.client.upsert(COLLECTION, points=points, wait=True)
        if self.client.count(COLLECTION, exact=True).count != len(self.catalog):
            raise ValueError("Unexpected index size")

    def picks(self, member):
        i = self.history.get(member)
        if i is None:
            return []
        hits = self.client.query_points(
            COLLECTION, query=self.snapshot.query(i).tolist(), using="learned",
            search_params=models.SearchParams(exact=True),
            limit=len(self.catalog), with_payload=False, with_vectors=False).points
        scores = np.full(len(self.catalog), np.nan)
        for hit in hits:
            scores[int(hit.id) - 1] = hit.score
        if not np.isfinite(scores).all():
            raise ValueError("Incomplete Qdrant response")
        return self.snapshot.rank(i, scores)
