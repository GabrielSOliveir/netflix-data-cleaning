"""Generate a deterministic synthetic example. No interaction files needed."""
import json
from pathlib import Path
from build_snapshot import build
from ranking import ROOT


def generate():
    folder = ROOT / "demo"
    titles = json.loads((ROOT / "serving" / "catalog.json").read_text())
    genre = titles[-1]["primary_genre"]
    for i, t in enumerate(titles):
        t.update(title_type="series", secondary_genre="", release_date="2026-11-20" if i == 299 else "2020-01-01",
                 is_new_series=str(i == 299), maturity_rating="PG", runtime_minutes="45",
                 description=f'{t["primary_genre"]} story about {t["title_name"]}')
    pool = [t for t in titles[:-1] if t["primary_genre"] == genre]
    events = []
    ids = [f"M-{10001 + n:05}" for n in range(120)]
    for n, member in enumerate(ids):
        choices = pool if n % 3 == 0 else titles[:-1]
        for d in range(8):
            item = choices[(d + n * 11) % len(choices)]
            events.append(dict(event_id=str(len(events)), event_datetime=f"2026-10-{d+1:02}",
                               member_id=member, title_id=item["title_id"], country="ZZ",
                               profile_type="standard", device_type="tv", watch_seconds="90",
                               completed="False"))
    build(events, titles, folder / "serving")
    review = ids[:24]
    review[18] = review[4]
    (folder / "review_members.txt").write_text("\n".join(review) + "\n")


if __name__ == "__main__":
    generate()
