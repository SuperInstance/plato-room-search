"""Tests for :class:`plato_room_search.RoomSearcher`."""

import pytest

from plato_room_search import MatchType, RoomSearcher

# Confidence used by tile t1; the other tiles fall back to the default 0.5.
CONF = 0.9
CONF_BONUS = CONF * 0.2
DEFAULT_BONUS = 0.5 * 0.2


@pytest.fixture
def rooms():
    """Two rooms holding three tiles between them."""
    return {
        "ct-lab": [
            {
                "id": "t1",
                "content": "constraint theory snaps vectors "
                           "to exact coordinates",
                "tags": ["math"],
                "domain": "science",
                "confidence": CONF,
            },
            {
                "id": "t2",
                "content": "tiles are the atomic unit of knowledge",
                "tags": ["core", "knowledge"],
                "domain": "plato",
            },
        ],
        "forge": [
            {
                "id": "t3",
                "content": "the forge trains models on GPU hardware",
                "tags": ["ml"],
                "domain": "science",
            },
        ],
    }


@pytest.fixture
def searcher(rooms):
    return RoomSearcher(rooms)


# --------------------------------------------------------------------------
# construction
# --------------------------------------------------------------------------


def test_init_without_rooms_is_empty():
    searcher = RoomSearcher()
    assert searcher.rooms == {}
    assert searcher.stats == {"rooms": 0, "total_tiles": 0}


def test_init_keeps_the_given_mapping(searcher, rooms):
    assert searcher.rooms is rooms


def test_init_with_empty_mapping_keeps_the_same_object():
    """An empty mapping passed in must be the mapping that gets filled."""
    rooms = {}
    searcher = RoomSearcher(rooms)
    searcher.add_room("ct-lab", [{"content": "hello"}])
    assert rooms == {"ct-lab": [{"content": "hello"}]}


# --------------------------------------------------------------------------
# room management
# --------------------------------------------------------------------------


def test_add_room(searcher):
    searcher.add_room("new", [{"content": "fresh tile"}])
    assert searcher.rooms["new"] == [{"content": "fresh tile"}]
    assert searcher.stats["rooms"] == 3


def test_add_room_replaces_existing_tiles(searcher):
    searcher.add_room("forge", [{"content": "replaced"}])
    assert searcher.rooms["forge"] == [{"content": "replaced"}]
    assert searcher.stats["total_tiles"] == 3


def test_remove_room(searcher):
    searcher.remove_room("forge")
    assert "forge" not in searcher.rooms
    assert searcher.stats == {"rooms": 1, "total_tiles": 2}


def test_remove_unknown_room_is_a_noop(searcher):
    searcher.remove_room("does-not-exist")
    assert set(searcher.rooms) == {"ct-lab", "forge"}


def test_room_tile_count(searcher):
    assert searcher.room_tile_count() == {"ct-lab": 2, "forge": 1}


def test_room_tile_count_after_removal(searcher):
    searcher.remove_room("ct-lab")
    assert searcher.room_tile_count() == {"forge": 1}


def test_stats_counts_rooms_and_tiles(searcher):
    assert searcher.stats == {"rooms": 2, "total_tiles": 3}


# --------------------------------------------------------------------------
# keyword search
# --------------------------------------------------------------------------


def test_keyword_matches_shared_words(searcher):
    results = searcher.search("constraint theory")
    assert [r["id"] for r in results] == ["t1"]
    assert results[0]["_score"] == pytest.approx(2 / 7 + CONF_BONUS)


def test_keyword_is_case_insensitive(searcher):
    assert len(searcher.search("CONSTRAINT THEORY")) == 1
    assert len(searcher.search("Constraint")) == 1


def test_keyword_ignores_punctuation(searcher):
    """Punctuation must not stop a word from matching."""
    assert len(searcher.search("constraint, theory.")) == 1
    assert len(searcher.search("vectors -- snaps")) == 1


def test_keyword_score_is_a_jaccard_ratio(searcher):
    results = searcher.search("tiles")
    assert results[0]["_score"] == pytest.approx(1 / 7 + DEFAULT_BONUS)


def test_keyword_without_overlap_returns_nothing(searcher):
    assert searcher.search("banana") == []


def test_empty_query_returns_no_results(searcher):
    assert searcher.search("") == []


def test_whitespace_only_query_returns_no_results(searcher):
    assert searcher.search("   \t ") == []


def test_tile_without_content_never_matches(searcher):
    searcher.add_room("empty", [{"id": "t4"}])
    assert searcher.search("") == []
    assert searcher.search("anything") == []


# --------------------------------------------------------------------------
# exact search
# --------------------------------------------------------------------------


def test_exact_match(searcher):
    results = searcher.search(
        "tiles are the atomic unit of knowledge", match_type=MatchType.EXACT
    )
    assert [r["id"] for r in results] == ["t2"]
    assert results[0]["_score"] == pytest.approx(1.0 + DEFAULT_BONUS)


def test_exact_is_case_insensitive(searcher):
    results = searcher.search(
        "TILES ARE THE ATOMIC UNIT OF KNOWLEDGE", match_type=MatchType.EXACT
    )
    assert [r["id"] for r in results] == ["t2"]


def test_exact_rejects_partial_matches(searcher):
    assert searcher.search("tiles", match_type=MatchType.EXACT) == []


def test_exact_does_not_match_empty_content_with_empty_query(searcher):
    searcher.add_room("empty", [{"id": "t4", "content": ""}])
    assert searcher.search("", match_type=MatchType.EXACT) == []


# --------------------------------------------------------------------------
# tag search
# --------------------------------------------------------------------------


def test_tag_match(searcher):
    results = searcher.search("knowledge", match_type=MatchType.TAG)
    assert [r["id"] for r in results] == ["t2"]
    assert results[0]["_score"] == pytest.approx(0.9 + DEFAULT_BONUS)


def test_tag_match_is_case_insensitive(searcher):
    results = searcher.search("MATH", match_type=MatchType.TAG)
    assert [r["id"] for r in results] == ["t1"]
    assert results[0]["_score"] == pytest.approx(0.9 + CONF_BONUS)


def test_tag_without_matching_tag_returns_nothing(searcher):
    assert searcher.search("constraint", match_type=MatchType.TAG) == []


# --------------------------------------------------------------------------
# domain search
# --------------------------------------------------------------------------


def test_domain_match(searcher):
    results = searcher.search("science", match_type=MatchType.DOMAIN)
    assert {r["id"] for r in results} == {"t1", "t3"}
    assert results[0]["_score"] == pytest.approx(0.8 + CONF_BONUS)


def test_domain_match_is_case_insensitive(searcher):
    results = searcher.search("PLATO", match_type=MatchType.DOMAIN)
    assert [r["id"] for r in results] == ["t2"]


def test_domain_without_matching_domain_returns_nothing(searcher):
    assert searcher.search("nonexistent", match_type=MatchType.DOMAIN) == []


# --------------------------------------------------------------------------
# fuzzy search
# --------------------------------------------------------------------------


def test_fuzzy_matches_a_single_character_typo(searcher):
    results = searcher.search("constrain", match_type=MatchType.FUZZY)
    assert [r["id"] for r in results] == ["t1"]
    assert results[0]["_score"] == pytest.approx(0.5 + CONF_BONUS)


def test_fuzzy_matches_exact_words_too(searcher):
    results = searcher.search("theory", match_type=MatchType.FUZZY)
    assert [r["id"] for r in results] == ["t1"]


def test_fuzzy_scales_with_the_number_of_matched_words(searcher):
    results = searcher.search("constraint unknown", match_type=MatchType.FUZZY)
    assert [r["id"] for r in results] == ["t1"]
    assert results[0]["_score"] == pytest.approx(0.25 + CONF_BONUS)


def test_fuzzy_returns_nothing_for_an_unrelated_word(searcher):
    assert searcher.search("banana", match_type=MatchType.FUZZY) == []


def test_fuzzy_does_not_match_words_beyond_the_edit_distance(searcher):
    assert searcher.search("xyzzy", match_type=MatchType.FUZZY) == []


# --------------------------------------------------------------------------
# ranking, boost and limits
# --------------------------------------------------------------------------


def test_room_boost_raises_the_score_of_that_room(searcher):
    plain = searcher.search("constraint theory")[0]["_score"]
    boosted = searcher.search(
        "constraint theory", room_boost="ct-lab"
    )[0]["_score"]
    assert boosted == pytest.approx(2 / 7 * 1.5 + CONF_BONUS)
    assert boosted > plain


def test_room_boost_only_affects_the_named_room(searcher):
    results = searcher.search(
        "science", match_type=MatchType.DOMAIN, room_boost="forge"
    )
    by_id = {r["id"]: r for r in results}
    assert by_id["t3"]["_score"] == pytest.approx(0.8 * 1.5 + DEFAULT_BONUS)
    assert by_id["t1"]["_score"] == pytest.approx(0.8 + CONF_BONUS)


def test_room_boost_for_an_unknown_room_changes_nothing(searcher):
    plain = searcher.search("constraint theory")[0]["_score"]
    boosted = searcher.search(
        "constraint theory", room_boost="nowhere"
    )[0]["_score"]
    assert boosted == pytest.approx(plain)


def test_top_n_limits_the_number_of_results(searcher):
    results = searcher.search("science", match_type=MatchType.DOMAIN, top_n=1)
    assert len(results) == 1


def test_top_n_zero_returns_no_results(searcher):
    assert searcher.search("constraint theory", top_n=0) == []


def test_negative_top_n_returns_no_results(searcher):
    assert searcher.search("constraint theory", top_n=-1) == []


def test_results_are_sorted_by_descending_score(searcher):
    results = searcher.search("science", match_type=MatchType.DOMAIN)
    scores = [r["_score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_results_carry_the_room_they_came_from(searcher):
    results = searcher.search("constraint theory")
    assert results[0]["_room"] == "ct-lab"


# --------------------------------------------------------------------------
# side effects
# --------------------------------------------------------------------------


def test_search_does_not_modify_the_stored_tiles(searcher, rooms):
    searcher.search("constraint theory")
    searcher.search("science", match_type=MatchType.DOMAIN)
    for tiles in rooms.values():
        for tile in tiles:
            assert "_score" not in tile
            assert "_room" not in tile


def test_results_are_copies_not_the_stored_tiles(searcher, rooms):
    results = searcher.search("constraint theory")
    assert results[0] is not rooms["ct-lab"][0]
    results[0]["_score"] = 999.0
    assert "_score" not in rooms["ct-lab"][0]


def test_a_tile_shared_between_rooms_keeps_its_own_room_label():
    shared = {"id": "shared", "content": "shared tile"}
    searcher = RoomSearcher({"a": [shared], "b": [shared]})
    results = searcher.search("shared")
    assert {r["_room"] for r in results} == {"a", "b"}
    assert "_room" not in shared


def test_repeated_searches_return_the_same_results(searcher):
    first = searcher.search("constraint theory")
    second = searcher.search("constraint theory")
    assert first == second


def test_search_across_rooms_finds_tiles_in_every_room(searcher):
    results = searcher.search("the")
    assert {r["_room"] for r in results} == {"ct-lab", "forge"}
