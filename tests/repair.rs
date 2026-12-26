use plato_room_search::*;

fn doc(id: &str, content: &str, room: &str, weight: f64) -> Document {
    Document {
        id: id.into(),
        content: content.into(),
        room: room.into(),
        field: room.into(),
        weight,
    }
}

#[test]
fn filtering_happens_before_the_result_limit() {
    let mut s = RoomSearch::new(SearchConfig {
        max_results: 1,
        ..Default::default()
    });
    s.add_document(doc("a", "tile tile tile", "other", 1.0));
    s.add_document(doc("b", "tile and more words here", "mine", 1.0));
    assert_eq!(s.search_room("tile", "mine").len(), 1);
    assert_eq!(s.search_field("tile", "mine").len(), 1);
}

#[test]
fn document_weight_boosts_the_score() {
    let mut s = RoomSearch::new(SearchConfig::default());
    s.add_document(doc("plain", "tile", "r", 1.0));
    s.add_document(doc("boosted", "tile", "r", 3.0));
    let r = s.search("tile");
    assert_eq!(r[0].doc_id, "boosted");
    assert!((r[0].score / r[1].score - 3.0).abs() < 1e-12);
}

#[test]
fn index_size_grows_with_the_index() {
    let mut s = RoomSearch::new(SearchConfig::default());
    let empty = s.stats().index_size_bytes;
    s.add_document(doc("a", "many different words to index here", "r", 1.0));
    assert!(s.stats().index_size_bytes > empty);
}

#[test]
fn lookups_ignore_case_like_search_does() {
    let mut s = RoomSearch::new(SearchConfig::default());
    s.add_document(doc("a", "Tile", "r", 1.0));
    assert_eq!(s.doc_freq("Tile"), 1);
    assert_eq!(s.autocomplete("Ti", 5), vec!["tile"]);
}
