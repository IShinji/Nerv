use super::*;

const PRICES: &str = include_str!("../../eval/model_prices.yaml");

fn line(tier: Option<i64>, model: &str, tokens: i64, cost: Option<f64>, err: bool) -> TraceLine {
    TraceLine {
        tier,
        model: model.into(),
        provider: String::new(),
        est_input_tokens: tokens,
        duration_ms: 100.0,
        cost_usd: cost,
        error: err.then(|| "boom".to_string()),
        pending_created: false,
    }
}

#[test]
fn parse_trace_skips_blank_and_counts_malformed() {
    let text = "{\"tier\":1,\"model\":\"claude-cli:opus\",\"est_input_tokens\":40,\"duration_ms\":12.5,\"cost_usd\":0.01,\"error\":null}\n\nnot json\n{\"tier\":null,\"model\":\"\"}\n";
    let parsed = parse_trace(text);
    assert_eq!(parsed.lines.len(), 2);
    assert_eq!(parsed.skipped, 1);
    assert_eq!(parsed.lines[0].tier, Some(1));
    assert_eq!(parsed.lines[0].est_input_tokens, 40);
}

#[test]
fn price_lookup_prefers_exact_then_longest_prefix() {
    let mut t = PriceTable::new();
    let p = |x: f64| Price {
        input_per_mtok: Some(x),
        output_per_mtok: None,
        note: String::new(),
    };
    t.insert("litellm:*".into(), p(1.0));
    t.insert("litellm:claude*".into(), p(2.0));
    t.insert("litellm:claude-x".into(), p(3.0));
    assert_eq!(
        price_for(&t, "litellm:claude-x").unwrap().input_per_mtok,
        Some(3.0)
    );
    assert_eq!(
        price_for(&t, "litellm:claude-y").unwrap().input_per_mtok,
        Some(2.0)
    );
    assert_eq!(
        price_for(&t, "litellm:gpt").unwrap().input_per_mtok,
        Some(1.0)
    );
    assert!(price_for(&t, "local:qwen").is_none());
}

#[test]
fn aggregate_groups_by_tier_and_model_with_costs() {
    let prices = load_prices(PRICES).unwrap();
    let lines = vec![
        line(
            Some(1),
            "litellm:claude-sonnet",
            1_000_000,
            Some(0.5),
            false,
        ),
        line(Some(1), "litellm:claude-sonnet", 1_000_000, None, true),
        line(Some(0), "claude-cli:opus", 10, None, false),
        line(None, "", 0, None, false),
    ];
    let usage = aggregate_usage(&lines, &prices);
    assert_eq!(usage.len(), 3);
    assert_eq!(usage[0].tier, None);
    assert_eq!(usage[1].model, "claude-cli:opus");
    assert_eq!(
        usage[1].est_input_cost_usd, None,
        "subscription is unpriced"
    );
    let s = &usage[2];
    assert_eq!((s.calls, s.errors, s.calls_with_reported_cost), (2, 1, 1));
    assert_eq!(s.est_input_tokens, 2_000_000);
    assert!((s.reported_cost_usd - 0.5).abs() < 1e-9);
    // litellm anthropic input price is 3 USD / Mtok (litellm.rs)
    assert!((s.est_input_cost_usd.unwrap() - 6.0).abs() < 1e-9);
    assert!((s.mean_duration_ms - 100.0).abs() < 1e-9);
}

#[test]
fn tier_quality_groups_outcomes() {
    let rows = vec![
        ("a".to_string(), 0, true),
        ("b".to_string(), 1, false),
        ("c".to_string(), 0, false),
    ];
    let q = tier_quality(&rows);
    assert_eq!(q.len(), 2);
    assert_eq!((q[0].tier, q[0].tasks, q[0].successes), (0, 2, 1));
    assert_eq!(q[0].task_ids, vec!["a", "c"]);
    assert_eq!((q[1].tier, q[1].successes), (1, 0));
}
