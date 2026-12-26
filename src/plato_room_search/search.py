"""Cross-room tile search."""

import re
from enum import Enum
from typing import Any, Dict, List, Optional

# Word characters excluding underscore; mirrors the Rust tokenizer in lib.rs,
# which splits on any non-alphanumeric character.
_TOKEN_RE = re.compile(r"[^\W_]+")

# Maximum edit distance between a query word and a tile word for a fuzzy hit.
_FUZZY_DISTANCE = 1


def _tokenize(text: str) -> set:
    """Split text into lowercase word tokens, discarding punctuation."""
    return set(_TOKEN_RE.findall(text.lower()))


def _edit_distance(a: str, b: str, max_distance: int) -> int:
    """Levenshtein distance between two words, capped at max_distance.

    Returns max_distance + 1 as soon as the distance is known to exceed
    max_distance, so that long words stay cheap to compare.
    """
    if a == b:
        return 0
    # The distance can never be smaller than the difference in length.
    if abs(len(a) - len(b)) > max_distance:
        return max_distance + 1
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + cost,
                )
            )
        previous = current
    distance = previous[-1]
    return distance if distance <= max_distance else max_distance + 1


class MatchType(Enum):
    EXACT = "exact"
    TAG = "tag"
    DOMAIN = "domain"
    KEYWORD = "keyword"
    FUZZY = "fuzzy"


class RoomSearcher:
    """Search tiles across rooms."""

    def __init__(
        self, rooms: Optional[Dict[str, List[Dict[str, Any]]]] = None
    ):
        self.rooms = rooms if rooms is not None else {}

    def add_room(self, room_id: str, tiles: List[Dict[str, Any]]):
        self.rooms[room_id] = tiles

    def remove_room(self, room_id: str):
        self.rooms.pop(room_id, None)

    def search(
        self,
        query: str,
        match_type: MatchType = MatchType.KEYWORD,
        room_boost: Optional[str] = None,
        top_n: int = 10,
    ) -> List[Dict[str, Any]]:
        """Return tiles matching query, best match first.

        Each result is a copy of the tile with _score and _room added; the
        tiles stored in the searcher are never modified.
        """
        q_lower = query.lower().strip()
        if not q_lower:
            return []

        results = []
        for room_id, tiles in self.rooms.items():
            for tile in tiles:
                score = self._score_tile(tile, q_lower, match_type)
                if score <= 0:
                    continue
                if room_boost and room_id == room_boost:
                    score *= 1.5
                score += tile.get("confidence", 0.5) * 0.2
                result = dict(tile)
                result["_score"] = score
                result["_room"] = room_id
                results.append(result)

        results.sort(key=lambda r: -r["_score"])
        return results[: max(top_n, 0)]

    @staticmethod
    def _score_tile(
        tile: Dict[str, Any], q_lower: str, match_type: MatchType
    ) -> float:
        content = tile.get("content", "")
        if match_type == MatchType.EXACT:
            return 1.0 if q_lower == content.lower() else 0.0
        if match_type == MatchType.TAG:
            tags = tile.get("tags", [])
            return 0.9 if q_lower in [tag.lower() for tag in tags] else 0.0
        if match_type == MatchType.DOMAIN:
            return 0.8 if tile.get("domain", "").lower() == q_lower else 0.0
        if match_type == MatchType.KEYWORD:
            q_words = _tokenize(q_lower)
            c_words = _tokenize(content)
            if not q_words or not c_words:
                return 0.0
            return len(q_words & c_words) / len(q_words | c_words)
        if match_type == MatchType.FUZZY:
            q_words = _tokenize(q_lower)
            c_words = _tokenize(content)
            if not q_words or not c_words:
                return 0.0
            matched = 0
            for q_word in q_words:
                if any(
                    _edit_distance(q_word, c_word, _FUZZY_DISTANCE)
                    <= _FUZZY_DISTANCE
                    for c_word in c_words
                ):
                    matched += 1
            if not matched:
                return 0.0
            return matched / len(q_words) * 0.5
        return 0.0

    def room_tile_count(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self.rooms.items()}

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "rooms": len(self.rooms),
            "total_tiles": sum(len(v) for v in self.rooms.values()),
        }
