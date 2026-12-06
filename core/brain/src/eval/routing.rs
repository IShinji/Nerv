//! Model-routing cost and quality statistics (issue #71, item 4).
//!
//! Two inputs, both local and offline:
//! - **Usage**: `personal/logs/trace.jsonl` (one line per request, written by
//!   [`crate::turn::TraceRecord::write`]). Grouped by `(tier, model)`: call
//!   count, errors, estimated input tokens, provider-reported cost and a cost
//!   estimate from a price table data file.
//! - **Quality**: the offline agent eval task set, each prompt routed through
//!   the keyword fallback classifier (no model call), joined with the replayed
//!   eval outcome per tier.
//!
//! Limits stated up front: the trace has no output-token count, so the cost
//! estimate covers input tokens only; eval model turns are scripted, so the
//! per-tier quality measures the harness, not a live model.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// The subset of a trace line the stats use. Unknown fields are ignored.
#[derive(Debug, Clone, Deserialize)]
pub struct TraceLine {
    #[serde(default)]
    pub tier: Option<i64>,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub est_input_tokens: i64,
    #[serde(default)]
    pub duration_ms: f64,
    #[serde(default)]
    pub cost_usd: Option<f64>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub pending_created: bool,
}

/// One price entry (USD per million tokens). `None` = no per-token price
/// (subscription or unknown): the estimate is reported as unpriced.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Price {
    #[serde(default)]
    pub input_per_mtok: Option<f64>,
    #[serde(default)]
    pub output_per_mtok: Option<f64>,
    #[serde(default)]
    pub note: String,
}

/// Price table: model string, or a `prefix*` pattern, to price.
pub type PriceTable = BTreeMap<String, Price>;

/// Parse the price table data file.
pub fn load_prices(yaml: &str) -> Result<PriceTable, serde_yaml::Error> {
    serde_yaml::from_str(yaml)
}

/// Look a model up: exact key first, then the longest matching `prefix*`.
pub fn price_for<'a>(table: &'a PriceTable, model: &str) -> Option<&'a Price> {
    if let Some(p) = table.get(model) {
        return Some(p);
    }
    table
        .iter()
        .filter_map(|(k, p)| {
            let prefix = k.strip_suffix('*')?;
            model.starts_with(prefix).then_some((prefix.len(), p))
        })
        .max_by_key(|(len, _)| *len)
        .map(|(_, p)| p)
}

/// Parsed trace plus the count of lines that were not valid records.
#[derive(Debug, Clone)]
pub struct ParsedTrace {
    pub lines: Vec<TraceLine>,
    pub skipped: usize,
}

/// Parse `trace.jsonl` text; blank lines are ignored, malformed ones counted.
pub fn parse_trace(text: &str) -> ParsedTrace {
    let mut lines = Vec::new();
    let mut skipped = 0;
    for raw in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        match serde_json::from_str::<TraceLine>(raw) {
            Ok(l) => lines.push(l),
            Err(_) => skipped += 1,
        }
    }
    ParsedTrace { lines, skipped }
}

/// Usage and cost for one `(tier, model)` route target.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RouteUsage {
    /// `None` = the request ended before routing (e.g. a confirm command).
    pub tier: Option<i64>,
    pub model: String,
    pub calls: usize,
    pub errors: usize,
    pub pending_created: usize,
    pub est_input_tokens: i64,
    pub mean_duration_ms: f64,
    /// Sum over the calls that reported a cost.
    pub reported_cost_usd: f64,
    pub calls_with_reported_cost: usize,
    /// est_input_tokens × input price; `None` when the model has no price.
    pub est_input_cost_usd: Option<f64>,
}

/// Group trace lines by `(tier, model)`, sorted by tier then model.
pub fn aggregate_usage(lines: &[TraceLine], prices: &PriceTable) -> Vec<RouteUsage> {
    let mut groups: BTreeMap<(Option<i64>, String), Vec<&TraceLine>> = BTreeMap::new();
    for l in lines {
        groups.entry((l.tier, l.model.clone())).or_default().push(l);
    }
    groups
        .into_iter()
        .map(|((tier, model), ls)| {
            let tokens: i64 = ls.iter().map(|l| l.est_input_tokens).sum();
            let reported: Vec<f64> = ls.iter().filter_map(|l| l.cost_usd).collect();
            let est_input_cost_usd = price_for(prices, &model)
                .and_then(|p| p.input_per_mtok)
                .map(|price| tokens as f64 * price / 1_000_000.0);
            RouteUsage {
                tier,
                calls: ls.len(),
                errors: ls
                    .iter()
                    .filter(|l| l.error.as_deref().is_some_and(|e| !e.is_empty()))
                    .count(),
                pending_created: ls.iter().filter(|l| l.pending_created).count(),
                est_input_tokens: tokens,
                mean_duration_ms: ls.iter().map(|l| l.duration_ms).sum::<f64>() / ls.len() as f64,
                reported_cost_usd: reported.iter().sum(),
                calls_with_reported_cost: reported.len(),
                est_input_cost_usd,
                model,
            }
        })
        .collect()
}

/// Per-tier quality from the offline eval.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct TierQuality {
    pub tier: i64,
    pub tasks: usize,
    pub successes: usize,
    pub task_ids: Vec<String>,
}

/// Join each task's routed tier with its eval outcome (`(task_id, tier,
/// success)` triples), grouped by tier.
pub fn tier_quality(rows: &[(String, i64, bool)]) -> Vec<TierQuality> {
    let mut by_tier: BTreeMap<i64, TierQuality> = BTreeMap::new();
    for (id, tier, ok) in rows {
        let q = by_tier.entry(*tier).or_insert_with(|| TierQuality {
            tier: *tier,
            tasks: 0,
            successes: 0,
            task_ids: Vec::new(),
        });
        q.tasks += 1;
        q.successes += usize::from(*ok);
        q.task_ids.push(id.clone());
    }
    by_tier.into_values().collect()
}

#[cfg(test)]
#[path = "routing_tests.rs"]
mod tests;
