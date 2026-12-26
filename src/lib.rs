//! # plato-room-search
//!
//! Full-text search for PLATO rooms. Inverted index with BM25 ranking, fuzzy matching,
//! and field-scoped queries.
//!
//! The notes on the choice of language and alternatives are in ARCHITECTURE.md.

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// A searchable document (tile or room description).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub content: String,
    pub room: String,
    pub field: String, // "title", "body", "tag"
    pub weight: f64,   // document-level boost
}

/// A search result with relevance score.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub doc_id: String,
    pub score: f64,
    pub room: String,
    pub field: String,
    pub matches: Vec<String>,
}

/// Search configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchConfig {
    pub min_term_length: usize,
    pub max_results: usize,
    pub fuzzy_distance: usize,
    pub bm25_k1: f64,
    pub bm25_b: f64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            min_term_length: 2,
            max_results: 50,
            fuzzy_distance: 1,
            bm25_k1: 1.2,
            bm25_b: 0.75,
        }
    }
}

/// Term posting: which documents contain this term and where.
#[derive(Debug, Clone, Default)]
struct Posting {
    doc_ids: Vec<usize>,        // indices into the document list
    positions: Vec<Vec<usize>>, // character positions within each doc
    tf: HashMap<usize, usize>,  // term frequency per doc
}

/// The search engine.
pub struct RoomSearch {
    config: SearchConfig,
    documents: Vec<Document>,
    index: HashMap<String, Posting>, // term → posting list
    doc_lengths: Vec<usize>,
    avg_doc_length: f64,
    total_length: usize,
    total_docs: usize,
    /// term → document frequency (how many docs contain this term)
    df: HashMap<String, usize>,
}

impl RoomSearch {
    pub fn new(config: SearchConfig) -> Self {
        Self {
            config,
            documents: Vec::new(),
            index: HashMap::new(),
            doc_lengths: Vec::new(),
            avg_doc_length: 0.0,
            total_length: 0,
            total_docs: 0,
            df: HashMap::new(),
        }
    }

    /// Add a document to the index.
    /// Returns false, adding nothing, if `weight` is negative or not finite.
    pub fn add_document(&mut self, doc: Document) -> bool {
        if !(doc.weight.is_finite() && doc.weight >= 0.0) {
            return false;
        }
        let doc_idx = self.documents.len();
        let tokens = tokenize(&doc.content, self.config.min_term_length);
        self.doc_lengths.push(tokens.len());

        let mut seen_terms: HashSet<String> = HashSet::new();
        for (pos, token) in tokens.iter().enumerate() {
            let posting = self.index.entry(token.clone()).or_default();
            if posting.doc_ids.last() != Some(&doc_idx) {
                posting.doc_ids.push(doc_idx);
                posting.positions.push(Vec::new());
            }
            if let Some(positions) = posting.positions.last_mut() {
                positions.push(pos);
            }
            *posting.tf.entry(doc_idx).or_insert(0) += 1;
            seen_terms.insert(token.clone());
        }

        // Update document frequency
        for term in seen_terms {
            *self.df.entry(term).or_insert(0) += 1;
        }

        self.documents.push(doc);
        self.total_docs = self.documents.len();
        self.total_length += self.doc_lengths[doc_idx];
        self.avg_doc_length = self.total_length as f64 / self.total_docs.max(1) as f64;
        true
    }

    /// Add multiple documents (batch).
    pub fn add_documents(&mut self, docs: Vec<Document>) {
        for doc in docs {
            self.add_document(doc);
        }
    }

    /// Search the index. Returns results sorted by BM25 score.
    ///
    /// Empty also when `bm25_k1` is negative or not finite, or `bm25_b` is
    /// outside `0..=1`. Words over 64 characters are matched exactly only.
    pub fn search(&self, query: &str) -> Vec<SearchResult> {
        self.ranked(query, |_| true)
    }

    fn ranked(&self, query: &str, keep: impl Fn(&Document) -> bool) -> Vec<SearchResult> {
        let k1 = self.config.bm25_k1;
        if !(k1.is_finite() && k1 >= 0.0 && (0.0..=1.0).contains(&self.config.bm25_b)) {
            return Vec::new();
        }
        let terms = tokenize(query, self.config.min_term_length);
        if terms.is_empty() {
            return Vec::new();
        }

        let mut scores: HashMap<usize, f64> = HashMap::new();
        let mut matches: HashMap<usize, Vec<String>> = HashMap::new();

        for term in &terms {
            // Exact match
            if let Some(posting) = self.index.get(term) {
                self.bm25_score(posting, &mut scores);
                for &doc_idx in &posting.doc_ids {
                    push_match(&mut matches, doc_idx, term);
                }
            }
            // Fuzzy match. Terms at distance 0 are exact matches and were already
            // scored above; scoring them again would double-count their weight.
            if self.config.fuzzy_distance > 0 && term.chars().count() <= MAX_FUZZY_CHARS {
                for (idx_term, posting) in &self.index {
                    if idx_term.chars().count() > MAX_FUZZY_CHARS {
                        continue;
                    }
                    let distance = levenshtein(term, idx_term);
                    if distance > 0 && distance <= self.config.fuzzy_distance {
                        self.bm25_score(posting, &mut scores);
                        for &doc_idx in &posting.doc_ids {
                            push_match(&mut matches, doc_idx, idx_term);
                        }
                    }
                }
            }
        }

        // ties are broken by insertion order
        let mut scored: Vec<(usize, f64)> = scores
            .into_iter()
            .filter(|&(doc_idx, _)| keep(&self.documents[doc_idx]))
            .map(|(doc_idx, score)| (doc_idx, score * self.documents[doc_idx].weight))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scored.truncate(self.config.max_results);

        scored
            .into_iter()
            .map(|(doc_idx, score)| {
                let doc = &self.documents[doc_idx];
                SearchResult {
                    doc_id: doc.id.clone(),
                    score,
                    room: doc.room.clone(),
                    field: doc.field.clone(),
                    matches: matches.remove(&doc_idx).unwrap_or_default(),
                }
            })
            .collect()
    }

    /// Search within a specific room.
    pub fn search_room(&self, query: &str, room: &str) -> Vec<SearchResult> {
        self.ranked(query, |d| d.room == room)
    }

    /// Search a specific field.
    pub fn search_field(&self, query: &str, field: &str) -> Vec<SearchResult> {
        self.ranked(query, |d| d.field == field)
    }

    /// Get all terms in the index (useful for autocomplete).
    pub fn terms(&self) -> Vec<String> {
        let mut terms: Vec<String> = self.index.keys().cloned().collect();
        terms.sort();
        terms
    }

    /// Autocomplete: prefix matching on index terms.
    ///
    /// Results are sorted so that the same prefix always yields the same
    /// completions, independent of hash iteration order.
    pub fn autocomplete(&self, prefix: &str, limit: usize) -> Vec<String> {
        let prefix = prefix.to_lowercase();
        let mut completions: Vec<String> = self
            .index
            .keys()
            .filter(|t| t.starts_with(&prefix))
            .cloned()
            .collect();
        completions.sort();
        completions.truncate(limit);
        completions
    }

    /// Document frequency for a term.
    pub fn doc_freq(&self, term: &str) -> usize {
        *self.df.get(&term.to_lowercase()).unwrap_or(&0)
    }

    /// Index statistics.
    pub fn stats(&self) -> SearchStats {
        SearchStats {
            documents: self.total_docs,
            terms: self.index.len(),
            avg_doc_length: self.avg_doc_length,
            // terms and posting entries; map overhead is not counted
            index_size_bytes: self
                .index
                .iter()
                .map(|(term, p)| {
                    let entries =
                        p.doc_ids.len() * 4 + p.positions.iter().map(Vec::len).sum::<usize>();
                    term.len() + entries * std::mem::size_of::<usize>()
                })
                .sum(),
        }
    }

    fn bm25_score(&self, posting: &Posting, scores: &mut HashMap<usize, f64>) {
        let n = self.total_docs as f64;
        let df = posting.doc_ids.len() as f64;
        let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
        let k1 = self.config.bm25_k1;
        let b = self.config.bm25_b;

        for (&doc_idx, &tf) in &posting.tf {
            let dl = self.doc_lengths[doc_idx] as f64;
            let tf_norm = (tf as f64 * (k1 + 1.0))
                / (tf as f64 + k1 * (1.0 - b + b * dl / self.avg_doc_length.max(0.1)));
            let score = idf * tf_norm;
            *scores.entry(doc_idx).or_insert(0.0) += score;
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchStats {
    pub documents: usize,
    pub terms: usize,
    pub avg_doc_length: f64,
    pub index_size_bytes: usize,
}

/// Record a matched term for a document, keeping the list free of duplicates.
fn push_match(matches: &mut HashMap<usize, Vec<String>>, doc_idx: usize, term: &str) {
    let entry = matches.entry(doc_idx).or_default();
    if !entry.iter().any(|t| t == term) {
        entry.push(term.to_string());
    }
}

/// Simple tokenizer: lowercase, split on non-alphanumeric, filter short terms.
fn tokenize(text: &str, min_len: usize) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| s.chars().count() >= min_len.max(1))
        .map(String::from)
        .collect()
}

/// Levenshtein distance for fuzzy matching.
/// Longer words are not matched fuzzily: the cost grows with the square.
const MAX_FUZZY_CHARS: usize = 64;

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let m = a.len();
    let n = b.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut dp = vec![vec![0; n + 1]; m + 1];
    for (i, row) in dp.iter_mut().enumerate().take(m + 1) {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate().take(n + 1) {
        *cell = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    dp[m][n]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_doc(id: &str, content: &str, room: &str) -> Document {
        Document {
            id: id.into(),
            content: content.into(),
            room: room.into(),
            field: "body".into(),
            weight: 1.0,
        }
    }

    #[test]
    fn test_basic_search() {
        let mut engine = RoomSearch::new(SearchConfig::default());
        engine.add_document(make_doc(
            "1",
            "constraint theory snaps vectors to exact coordinates",
            "ct-lab",
        ));
        engine.add_document(make_doc(
            "2",
            "tiles are the atomic unit of knowledge",
            "plato",
        ));
        engine.add_document(make_doc(
            "3",
            "the forge trains models on GPU hardware",
            "forge",
        ));
        let results = engine.search("constraint theory");
        assert_eq!(results[0].doc_id, "1");
    }

    #[test]
    fn test_room_scoped() {
        let mut engine = RoomSearch::new(SearchConfig::default());
        engine.add_document(make_doc("1", "hello world", "room-a"));
        engine.add_document(make_doc("2", "hello again", "room-b"));
        let results = engine.search_room("hello", "room-a");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].doc_id, "1");
    }

    #[test]
    fn test_fuzzy() {
        let config = SearchConfig {
            fuzzy_distance: 2,
            ..SearchConfig::default()
        };
        let mut engine = RoomSearch::new(config);
        engine.add_document(make_doc(
            "1",
            "constraint theory is about exact geometry",
            "ct",
        ));
        let results = engine.search("constriant"); // typo
        assert!(!results.is_empty());
    }

    #[test]
    fn test_autocomplete() {
        let mut engine = RoomSearch::new(SearchConfig::default());
        engine.add_document(make_doc("1", "tile tilemap tiles tiling", "test"));
        let completions = engine.autocomplete("tile", 10);
        assert!(completions.len() >= 2);
    }

    #[test]
    fn test_exact_match_is_not_double_scored() {
        let doc = make_doc("1", "hello world", "room-a");
        let mut with_fuzzy = RoomSearch::new(SearchConfig::default());
        with_fuzzy.add_document(doc.clone());
        let mut exact_only = RoomSearch::new(SearchConfig {
            fuzzy_distance: 0,
            ..SearchConfig::default()
        });
        exact_only.add_document(doc);

        let fuzzy_results = with_fuzzy.search("hello");
        let exact_results = exact_only.search("hello");
        assert_eq!(fuzzy_results.len(), 1);
        assert_eq!(exact_results.len(), 1);
        assert!(
            (fuzzy_results[0].score - exact_results[0].score).abs() < 1e-12,
            "exact term scored twice: {} vs {}",
            fuzzy_results[0].score,
            exact_results[0].score
        );
        assert_eq!(fuzzy_results[0].matches, vec!["hello".to_string()]);
    }

    #[test]
    fn test_matches_are_deduplicated() {
        let mut engine = RoomSearch::new(SearchConfig::default());
        engine.add_document(make_doc("1", "hello hello hello", "room-a"));
        let results = engine.search("hello");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].matches, vec!["hello".to_string()]);
    }

    #[test]
    fn test_autocomplete_is_deterministic() {
        let mut engine = RoomSearch::new(SearchConfig::default());
        for (i, content) in ["tile", "tilemap", "tiles", "tiling", "tiled"]
            .iter()
            .enumerate()
        {
            engine.add_document(make_doc(&i.to_string(), content, "room-a"));
        }
        let completions = engine.autocomplete("tile", 10);
        let mut expected = vec![
            "tile".to_string(),
            "tiled".to_string(),
            "tilemap".to_string(),
            "tiles".to_string(),
        ];
        expected.sort();
        assert_eq!(completions, expected);
        // A limit must select a deterministic prefix of the sorted list.
        assert_eq!(engine.autocomplete("tile", 2), vec!["tile", "tiled"]);
    }

    #[test]
    fn test_levenshtein_distances() {
        assert_eq!(levenshtein("", ""), 0);
        assert_eq!(levenshtein("", "abc"), 3);
        assert_eq!(levenshtein("abc", ""), 3);
        assert_eq!(levenshtein("abc", "abc"), 0);
        assert_eq!(levenshtein("kitten", "sitting"), 3);
        assert_eq!(levenshtein("constraint", "constriant"), 2);
        assert_eq!(levenshtein("flaw", "lawn"), 2);
    }

    #[test]
    fn test_stats() {
        let mut engine = RoomSearch::new(SearchConfig::default());
        engine.add_document(make_doc("1", "hello world foo bar", "test"));
        engine.add_document(make_doc("2", "hello baz qux", "test"));
        let stats = engine.stats();
        assert_eq!(stats.documents, 2);
        assert!(stats.terms >= 4);
    }
}
