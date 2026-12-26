"""Tests for the package surface of :mod:`plato_room_search`."""

import plato_room_search
from plato_room_search import MatchType, RoomSearcher


def test_version_is_exposed():
    assert plato_room_search.__version__ == "0.1.0"


def test_public_api_is_exported():
    assert set(plato_room_search.__all__) == {"RoomSearcher", "MatchType"}
    assert plato_room_search.RoomSearcher is RoomSearcher
    assert plato_room_search.MatchType is MatchType


def test_match_type_members_and_values():
    assert [m.name for m in MatchType] == [
        "EXACT",
        "TAG",
        "DOMAIN",
        "KEYWORD",
        "FUZZY",
    ]
    assert [m.value for m in MatchType] == [
        "exact",
        "tag",
        "domain",
        "keyword",
        "fuzzy",
    ]


def test_match_type_lookup_by_value():
    assert MatchType("keyword") is MatchType.KEYWORD


def test_match_types_are_distinct():
    assert len({m.value for m in MatchType}) == len(list(MatchType))


def test_searcher_is_constructible_without_arguments():
    searcher = RoomSearcher()
    assert isinstance(searcher, RoomSearcher)
    assert searcher.rooms == {}
