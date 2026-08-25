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
