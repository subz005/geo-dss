from pipeline.competitor_pool import get_competitors_for_sector


def test_known_sector_returns_list_of_dicts():
    result = get_competitors_for_sector("electronics")

    assert isinstance(result, list)
    assert len(result) >= 1
    assert "name" in result[0] and "url" in result[0]


def test_unknown_sector_returns_empty_list():
    result = get_competitors_for_sector("nonexistent-sector")

    assert result == []


def test_sector_lookup_is_case_insensitive():
    result = get_competitors_for_sector("ELECTRONICS")

    assert len(result) >= 1
