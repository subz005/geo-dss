import json
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "competitor_pools.json"


def load_competitor_pools(path: Path = DATA_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_competitors_for_sector(sector: str, pools: dict | None = None) -> list[dict]:
    pools = pools if pools is not None else load_competitor_pools()
    return pools.get(sector.lower(), [])
