"""HTTP boundary shared by Streamlit and the live 24-request review."""
import json
import math
import os
import re
from dataclasses import dataclass
from time import perf_counter_ns

import httpx
from jsonschema import Draft202012Validator

from ranking import ROOT

CONTRACT = json.loads((ROOT / "contract.json").read_text())
VALIDATOR = Draft202012Validator(CONTRACT)
ERROR = Draft202012Validator(CONTRACT["$defs"]["ErrorResponse"])


@dataclass(frozen=True)
class Result:
    ms: float
    rows: list
    error: str = ""


def validate(member, body):
    if not isinstance(body, dict) or body.get("user_id") != member:
        return "The API returned the wrong member."
    rows = body.get("recommendations")
    if not isinstance(rows, list) or len(rows) != 10:
        return "Expected exactly 10 recommendations."
    missing = [str(i) for i, row in enumerate(rows, 1) if not isinstance(row, dict) or not row.get("title_id")]
    if missing:
        return "Missing title_id on row(s) " + ", ".join(missing)
    if not VALIDATOR.is_valid(body):
        return "Invalid response fields. Check the API contract."
    if len({r["title_id"] for r in rows}) != 10:
        return "Repeated title_id in the API response."
    scores = [r["score"] for r in rows]
    if not all(map(math.isfinite, scores)) or scores != sorted(scores, reverse=True):
        return "Invalid score or ranking order."
    return ""


def lookup(member, base_url=None):
    if not re.fullmatch(r"M-[0-9]{5}", member):
        return Result(0., [], "Enter a member ID such as M-10042.")
    base = base_url or os.getenv("PICKS_API_URL", "http://127.0.0.1:8000")
    url = base.rstrip("/") + "/recommendations/" + member
    with httpx.Client(timeout=5.0, trust_env=False) as client:
        start = perf_counter_ns()
        try:
            response = client.get(url)
        except httpx.RequestError:
            return Result((perf_counter_ns() - start) / 1e6, [], "API unavailable or timed out.")
        ms = (perf_counter_ns() - start) / 1e6
    if response.status_code not in (200, 404):
        return Result(ms, [], f"API error (HTTP {response.status_code}).")
    try:
        body = response.json()
    except ValueError:
        return Result(ms, [], "The API did not return JSON.")
    if response.status_code == 404:
        valid = ERROR.is_valid(body) and body["user_id"] == member
        return Result(ms, [], body["detail"] if valid else "Invalid 404 response.")
    problem = validate(member, body)
    return Result(ms, [] if problem else body["recommendations"], problem)
