import json
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "query_templates.json"


def load_query_templates(path: Path = DATA_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_queries_for_sector(sector: str, templates: dict | None = None) -> list[str]:
    templates = templates if templates is not None else load_query_templates()
    return templates.get(sector.lower(), [])
