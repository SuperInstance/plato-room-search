# plato-room-search

Keyword search over PLATO rooms. This repository holds two separate packages with different APIs.

## Rust crate

BM25 keyword ranking over an in-memory inverted index, with optional fuzzy matching by edit distance (on by default, distance 1) and filtering by room or field. A document's `weight` multiplies its score.

```rust
use plato_room_search::{Document, RoomSearch, SearchConfig};

let mut search = RoomSearch::new(SearchConfig::default());
search.add_document(Document {
    id: "t1".into(),
    content: "tiles are the atomic unit of knowledge".into(),
    room: "ct-lab".into(),
    field: "body".into(),
    weight: 1.0,
});
assert_eq!(search.search_room("tile", "ct-lab")[0].doc_id, "t1");
```

### Install

```toml
[dependencies]
plato-room-search = { git = "https://github.com/SuperInstance/plato-room-search" }
```

## Python package

Cross-room tile search with composite ranking (`src/plato_room_search`): `pip install plato-room-search`. It does not call the Rust crate.

## License

MIT
