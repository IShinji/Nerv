//! Retrieval experiment (issue #71) on the `nerv-retrieval-proto` eval
//! corpus: keyword (FTS5 trigram phrase), vector, hybrid (RRF), each with
//! and without the e5 `query:` / `passage:` prefixes, plus an optional
//! cross-encoder rerank of the hybrid top 20.
//!
//!     cargo run --release -p nerv-brain --example retrieval_experiment -- <proto dir> [--rerank]
//!
//! Queries run under scope `alice@tg` (as in the prototype); only that
//! scope's messages are indexed. Hit@5 = any expected id in the top 5;
//! MRR@10. Nothing is tuned: RRF k = 60, 50 candidates per path.

use std::collections::BTreeMap;
use std::path::Path;

use nerv_brain::memory::{cosine_similarity, rrf_fuse, Embedder, FastembedEmbedder, TrigramIndex};

const SCOPE: &str = "alice@tg";
const CANDIDATES: usize = 50;
const RERANK_TOP: usize = 20;

struct Doc {
    id: String,
    text: String,
}

struct Query {
    kind: String,
    query: String,
    expected: Vec<String>,
}

fn read_jsonl(dir: &Path) -> Result<Vec<serde_json::Value>, Box<dyn std::error::Error>> {
    let mut out = Vec::new();
    let mut files: Vec<_> = std::fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .collect();
    files.sort();
    for file in files {
        if file.extension().and_then(|e| e.to_str()) != Some("jsonl") {
            continue;
        }
        for line in std::fs::read_to_string(&file)?.lines() {
            if !line.trim().is_empty() {
                out.push(serde_json::from_str(line)?);
            }
        }
    }
    Ok(out)
}

fn metrics(ranked: &[String], expected: &[String]) -> (f64, f64) {
    let hit = ranked.iter().take(5).any(|id| expected.contains(id));
    let mrr = ranked
        .iter()
        .take(10)
        .position(|id| expected.contains(id))
        .map(|p| 1.0 / (p as f64 + 1.0))
        .unwrap_or(0.0);
    (if hit { 1.0 } else { 0.0 }, mrr)
}

fn vector_rank(query: &[f32], docs: &[Doc], vectors: &[Vec<f32>]) -> Vec<String> {
    let mut scored: Vec<(f32, &str)> = vectors
        .iter()
        .zip(docs)
        .map(|(v, d)| (cosine_similarity(query, v), d.id.as_str()))
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored
        .into_iter()
        .take(CANDIDATES)
        .map(|(_, id)| id.to_string())
        .collect()
}

/// Reranker weights go to `RERANK_CACHE` (default `target/rerank_cache`),
/// never into the prototype's directory.
fn rerank_cache() -> std::path::PathBuf {
    std::env::var_os("RERANK_CACHE")
        .map(Into::into)
        .unwrap_or_else(|| "target/rerank_cache".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let proto = Path::new(
        args.get(1)
            .ok_or("usage: retrieval_experiment <proto dir> [--rerank]")?,
    );
    let rerank = args.iter().any(|a| a == "--rerank");

    let docs: Vec<Doc> = read_jsonl(&proto.join("corpus"))?
        .into_iter()
        .filter(|v| v["scope"] == SCOPE)
        .map(|v| Doc {
            id: v["id"].as_str().unwrap_or_default().to_string(),
            text: v["text"].as_str().unwrap_or_default().to_string(),
        })
        .collect();
    let queries: Vec<Query> = read_jsonl(&proto.join("eval"))?
        .into_iter()
        .map(|v| Query {
            kind: v["kind"].as_str().unwrap_or_default().to_string(),
            query: v["query"].as_str().unwrap_or_default().to_string(),
            expected: v["expected_ids"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default(),
        })
        .collect();
    eprintln!("{} docs in {SCOPE}, {} queries", docs.len(), queries.len());

    let cache = proto.join(".fastembed_cache");
    let embedder = FastembedEmbedder::new(Some(&cache))?;
    let plain: Vec<&str> = docs.iter().map(|d| d.text.as_str()).collect();
    let prefixed: Vec<String> = docs
        .iter()
        .map(|d| format!("passage: {}", d.text))
        .collect();
    let prefixed_refs: Vec<&str> = prefixed.iter().map(String::as_str).collect();
    let vec_plain = embedder.embed(&plain)?;
    let vec_prefixed = embedder.embed(&prefixed_refs)?;
    let index = TrigramIndex::from_docs(docs.iter().map(|d| (d.id.as_str(), d.text.as_str())))?;

    #[allow(unused_mut)]
    let mut reranker: Option<fastembed::TextRerank> = None;
    if rerank {
        let opts = fastembed::RerankInitOptions::new(
            fastembed::RerankerModel::JINARerankerV2BaseMultiligual,
        )
        .with_cache_dir(rerank_cache());
        reranker = Some(fastembed::TextRerank::try_new(opts)?);
    }
    let text_of: BTreeMap<&str, &str> = docs
        .iter()
        .map(|d| (d.id.as_str(), d.text.as_str()))
        .collect();

    let mut methods: Vec<&str> = vec![
        "kw_strict",
        "vec_noprefix",
        "vec_e5prefix",
        "hyb_noprefix",
        "hyb_e5prefix",
    ];
    if rerank {
        methods.push("hyb_e5prefix+rerank");
    }
    // (method, kind) -> (n, hit sum, mrr sum)
    let mut table: BTreeMap<(String, String), (usize, f64, f64)> = BTreeMap::new();
    let mut rerank_ms: Vec<f64> = Vec::new();

    for q in &queries {
        let kw = index.search(&q.query, CANDIDATES)?;
        let qv_plain = embedder.embed(&[q.query.as_str()])?.remove(0);
        let qv_pref = embedder
            .embed(&[format!("query: {}", q.query).as_str()])?
            .remove(0);
        let v_plain = vector_rank(&qv_plain, &docs, &vec_plain);
        let v_pref = vector_rank(&qv_pref, &docs, &vec_prefixed);
        let h_plain: Vec<String> = rrf_fuse(&kw, &v_plain, 60.0)
            .into_iter()
            .map(|x| x.0)
            .collect();
        let h_pref: Vec<String> = rrf_fuse(&kw, &v_pref, 60.0)
            .into_iter()
            .map(|x| x.0)
            .collect();
        let mut rankings: Vec<(&str, Vec<String>)> = vec![
            ("kw_strict", kw),
            ("vec_noprefix", v_plain),
            ("vec_e5prefix", v_pref),
            ("hyb_noprefix", h_plain),
            ("hyb_e5prefix", h_pref.clone()),
        ];
        if let Some(r) = reranker.as_ref() {
            let top: Vec<&String> = h_pref.iter().take(RERANK_TOP).collect();
            let texts: Vec<&str> = top.iter().map(|id| text_of[id.as_str()]).collect();
            let t0 = std::time::Instant::now();
            let scored = r.rerank(q.query.as_str(), texts, false, None)?;
            rerank_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            let mut reranked: Vec<String> = scored.iter().map(|s| top[s.index].clone()).collect();
            reranked.extend(h_pref.iter().skip(RERANK_TOP).cloned());
            rankings.push(("hyb_e5prefix+rerank", reranked));
        }
        for (method, ranked) in rankings {
            let (hit, mrr) = metrics(&ranked, &q.expected);
            for kind in [q.kind.as_str(), "ALL"] {
                let e = table
                    .entry((method.to_string(), kind.to_string()))
                    .or_insert((0, 0.0, 0.0));
                e.0 += 1;
                e.1 += hit;
                e.2 += mrr;
            }
        }
    }

    let mut kinds: Vec<String> = queries.iter().map(|q| q.kind.clone()).collect();
    kinds.sort();
    kinds.dedup();
    kinds.push("ALL".to_string());
    for (label, pick) in [("hit@5", 1usize), ("MRR@10", 2usize)] {
        println!("\n### {label}\n");
        println!("| kind | n | {} |", methods.join(" | "));
        println!("|---|---|{}", "---|".repeat(methods.len()));
        for kind in &kinds {
            let n = table
                .get(&(methods[0].to_string(), kind.clone()))
                .map(|e| e.0)
                .unwrap_or(0);
            let cells: Vec<String> = methods
                .iter()
                .map(|m| {
                    let e = table[&(m.to_string(), kind.clone())];
                    let v = if pick == 1 { e.1 } else { e.2 };
                    format!("{:.3}", v / e.0 as f64)
                })
                .collect();
            println!("| {kind} | {n} | {} |", cells.join(" | "));
        }
    }
    if !rerank_ms.is_empty() {
        rerank_ms.sort_by(|a, b| a.total_cmp(b));
        println!(
            "\nrerank latency per query (top {RERANK_TOP}, CPU): median {:.1} ms, p95 {:.1} ms",
            rerank_ms[rerank_ms.len() / 2],
            rerank_ms[(rerank_ms.len() * 95 / 100).min(rerank_ms.len() - 1)]
        );
    }
    Ok(())
}
