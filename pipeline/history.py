import json

from db.models import Run


def get_run_history(business_id: int, session) -> list[dict]:
    runs = (
        session.query(Run)
        .filter_by(business_id=business_id)
        .order_by(Run.id.desc())
        .all()
    )
    return [
        {
            "run_id": run.id,
            "geo_score": run.geo_score,
            "query_count": run.query_count,
            "created_at": run.created_at,
        }
        for run in runs
    ]


def get_run_report(run_id: int, session) -> dict | None:
    """Load a past run's full stored report, for re-rendering on the History page."""
    run = session.query(Run).filter_by(id=run_id).first()
    if run is None:
        return None
    report = json.loads(run.report_json)
    report.setdefault("run_id", run.id)
    report.setdefault("business_id", run.business_id)
    return report
