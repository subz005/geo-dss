from pipeline.query_templates import get_queries_for_sector


def test_known_sector_returns_list_of_query_strings():
    result = get_queries_for_sector("electronics")

    assert isinstance(result, list)
    assert len(result) >= 1
    assert all(isinstance(q, str) for q in result)


def test_unknown_sector_returns_empty_list():
    result = get_queries_for_sector("nonexistent-sector")

    assert result == []


def test_sector_lookup_is_case_insensitive():
    result = get_queries_for_sector("ELECTRONICS")

    assert len(result) >= 1
