//! SQLite FTS5 trigram keyword index (issue #71), ported from the
//! `nerv-retrieval-proto` prototype (`Fts5Trigram`).
//!
//! Why trigram: the substring scan in [`super::manager::MemoryManager::search_messages`]
//! splits queries on `\W`, so a whitespace-free CJK sentence becomes one huge
//! "term" that only matches itself. The trigram tokenizer matches any 3+
//! character substring in any script, and a strict phrase match keeps near-miss
//! identifiers (E1042 vs E1043) apart. 1-2 character queries cannot be seen by
//! trigram MATCH and fall back to `LIKE`.
//!
//! The index is built in memory per search from the already-filtered messages:
//! one owner's chat history is small, and an in-memory table can never drift
//! out of sync with the day files (the on-disk JSONL stays the single source of
//! truth).

use rusqlite::{params, Connection};

/// Escape `%`, `_` and the escape char itself for `LIKE ... ESCAPE '\'`.
fn escape_like(q: &str) -> String {
    let mut out = String::with_capacity(q.len() + 4);
    for c in q.chars() {
        if matches!(c, '%' | '_' | '\\') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Wrap as an FTS5 phrase: double quotes doubled, whole string quoted.
fn fts_phrase(q: &str) -> String {
    format!("\"{}\"", q.replace('"', "\"\""))
}

/// An in-memory FTS5 trigram index over `(id, text)` documents.
pub struct TrigramIndex {
    conn: Connection,
}

impl TrigramIndex {
    /// Create an empty index. Fails only if this SQLite build lacks FTS5
    /// trigram (the bundled build has it; a test asserts so).
    pub fn new() -> rusqlite::Result<Self> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(
            "CREATE TABLE msgs(id TEXT PRIMARY KEY, text TEXT NOT NULL);
             CREATE VIRTUAL TABLE msgs_fts USING fts5(id UNINDEXED, text, tokenize='trigram');",
        )?;
        Ok(Self { conn })
    }

    /// Build an index from documents in one transaction.
    pub fn from_docs<'a, I>(docs: I) -> rusqlite::Result<Self>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let mut index = Self::new()?;
        let tx = index.conn.transaction()?;
        {
            let mut plain = tx.prepare("INSERT OR REPLACE INTO msgs(id, text) VALUES (?1, ?2)")?;
            let mut fts = tx.prepare("INSERT INTO msgs_fts(id, text) VALUES (?1, ?2)")?;
            for (id, text) in docs {
                plain.execute(params![id, text])?;
                fts.execute(params![id, text])?;
            }
        }
        tx.commit()?;
        Ok(index)
    }

    /// Strict search: the whole query as one phrase, ranked by bm25; 1-2
    /// character queries use `LIKE` (shorter messages first). Returns ids,
    /// best first. Matching is case-insensitive for ASCII (trigram default).
    pub fn search(&self, query: &str, limit: usize) -> rusqlite::Result<Vec<String>> {
        let q = query.trim();
        let n = q.chars().count();
        if n == 0 || limit == 0 {
            return Ok(Vec::new());
        }
        let limit = limit as i64;
        let mut out = Vec::new();
        if n <= 2 {
            let mut st = self.conn.prepare(
                "SELECT id FROM msgs WHERE text LIKE ?1 ESCAPE '\\'
                 ORDER BY length(text), id LIMIT ?2",
            )?;
            let pat = format!("%{}%", escape_like(q));
            for row in st.query_map(params![pat, limit], |r| r.get::<_, String>(0))? {
                out.push(row?);
            }
        } else {
            let mut st = self.conn.prepare(
                "SELECT id FROM msgs_fts WHERE msgs_fts MATCH ?1 ORDER BY rank LIMIT ?2",
            )?;
            for row in st.query_map(params![fts_phrase(q), limit], |r| r.get::<_, String>(0))? {
                out.push(row?);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(docs: &[(&str, &str)]) -> TrigramIndex {
        TrigramIndex::from_docs(docs.iter().copied()).unwrap()
    }

    #[test]
    fn bundled_sqlite_has_fts5_trigram() {
        assert!(TrigramIndex::new().is_ok());
    }

    #[test]
    fn phrase_match_separates_near_miss_codes() {
        let idx = index(&[("a", "error E1043 again"), ("b", "build failed: E1042")]);
        assert_eq!(idx.search("E1042", 10).unwrap(), vec!["b".to_string()]);
        assert_eq!(idx.search("e1042", 10).unwrap(), vec!["b".to_string()]);
    }

    #[test]
    fn cjk_substring_and_short_queries() {
        let idx = index(&[("a", "量子计算机需要极低温环境运行"), ("b", "今天天气很好")]);
        assert_eq!(idx.search("极低温", 10).unwrap(), vec!["a".to_string()]);
        assert_eq!(idx.search("天气", 10).unwrap(), vec!["b".to_string()]);
        assert!(idx.search("", 10).unwrap().is_empty());
    }

    #[test]
    fn quotes_and_like_wildcards_are_literal() {
        let idx = index(&[("a", "100% done"), ("b", "say \"hi\" now"), ("c", "plain")]);
        assert_eq!(idx.search("%", 10).unwrap(), vec!["a".to_string()]);
        assert_eq!(idx.search("\"hi\"", 10).unwrap(), vec!["b".to_string()]);
    }
}
