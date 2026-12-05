"""Race storage: one JSON file per race under ~/.fusion_app/races/."""
import json
import re
import secrets
from datetime import datetime
from pathlib import Path
from typing import Optional

from .config import DEFAULT_CONFIG_DIR

RACES_DIR = DEFAULT_CONFIG_DIR / "races"

# Every id taken from a URL must match this before touching the filesystem —
# it is the path-traversal guard.
RACE_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


def new_race_id(now: datetime) -> str:
    """YYYYMMDD-HHMMSS-<6 lowercase hex>."""
    return f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def _race_path(race_id: str) -> Optional[Path]:
    # fullmatch: re's `$` would also accept a trailing newline.
    if not RACE_ID_RE.fullmatch(race_id):
        return None
    return RACES_DIR / f"{race_id}.json"


def save_race(race: dict) -> None:
    RACES_DIR.mkdir(parents=True, exist_ok=True)
    (RACES_DIR / f"{race['id']}.json").write_text(json.dumps(race))


def load_race(race_id: str) -> Optional[dict]:
    path = _race_path(race_id)
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text())


def delete_race(race_id: str) -> bool:
    path = _race_path(race_id)
    if path is None or not path.is_file():
        return False
    path.unlink()
    return True


def _summary(race: dict) -> dict:
    models = {s["slot"]: s["model"] for s in race["slots"]}
    results = []
    for ev in race["events"]:
        if ev["type"] == "done":
            results.append(
                {"slot": ev["slot"], "model": ev["model"], "latency_ms": ev["latency_ms"], "error": None}
            )
        elif ev["type"] == "error":
            results.append(
                {"slot": ev["slot"], "model": models.get(ev["slot"]), "latency_ms": None, "error": ev["error"]}
            )
    return {
        "id": race["id"],
        "created_at": race["created_at"],
        "prompt": race["prompt"],
        "duration_ms": race["duration_ms"],
        "slots": race["slots"],
        "results": results,
    }


def list_races() -> list[dict]:
    """Summaries of all saved races, newest first."""
    if not RACES_DIR.is_dir():
        return []
    races = [json.loads(p.read_text()) for p in RACES_DIR.glob("*.json")]
    races.sort(key=lambda r: (r["created_at"], r["id"]), reverse=True)
    return [_summary(r) for r in races]
