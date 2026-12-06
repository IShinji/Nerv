//! Run the offline agent eval suite and write `eval/REPORT.md` and
//! `eval/report.json` (issue #71). No network, no paid API.
//!
//!     cargo run -p nerv-brain --example agent_eval

use nerv_brain::eval::{load_tasks, render_markdown, run_suite};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("eval");
    let tasks = load_tasks(&std::fs::read_to_string(dir.join("agent_tasks.yaml"))?)?;
    let mut reports = Vec::new();
    for mode in ["keyword", "hybrid", "hybrid_fts"] {
        reports.push(run_suite(&tasks, mode).await?);
    }
    std::fs::write(dir.join("REPORT.md"), render_markdown(&reports))?;
    std::fs::write(
        dir.join("report.json"),
        serde_json::to_string_pretty(&reports)?,
    )?;
    for r in &reports {
        println!(
            "{}: success {:.3}, tool accuracy {:.3}, est tokens {}, mean latency {:.1} ms",
            r.retrieval_mode,
            r.success_rate,
            r.tool_call_accuracy,
            r.total_est_tokens,
            r.mean_latency_ms
        );
    }
    Ok(())
}
