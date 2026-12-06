use super::*;

const TASKS: &str = include_str!("../../eval/agent_tasks.yaml");
const BASELINE: &str = include_str!("../../eval/baseline.json");

fn task(id: &str) -> EvalTask {
    load_tasks(TASKS)
        .unwrap()
        .into_iter()
        .find(|t| t.id == id)
        .unwrap()
}

#[test]
fn task_file_parses_and_ids_are_unique() {
    let tasks = load_tasks(TASKS).unwrap();
    assert!(tasks.len() >= 6);
    let mut ids: Vec<&str> = tasks.iter().map(|t| t.id.as_str()).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), tasks.len());
}

#[test]
fn grader_rejects_wrong_tool_missing_output_and_wrong_pending() {
    let t = task("recall_ticket_id");
    let (ok, failures, valid) = grade(
        &t,
        &["web_search".to_string()],
        &["nothing".to_string()],
        "I don't know",
        true,
    );
    assert!(!ok);
    assert_eq!(valid, 0);
    assert_eq!(failures.len(), 4, "{failures:?}");
}

#[test]
fn grader_accepts_a_correct_run() {
    let t = task("recall_ticket_id");
    let (ok, failures, valid) = grade(
        &t,
        &["search_memory".to_string()],
        &["[2026-10-03 10:00] user: opened ticket NRV-881".to_string()],
        "It was NRV-881.",
        false,
    );
    assert!(ok, "{failures:?}");
    assert_eq!(valid, 1);
}

#[test]
fn grader_flags_tools_on_a_no_tool_task() {
    let t = task("plain_chat_no_tools");
    let (ok, _, _) = grade(&t, &["shell".to_string()], &[], "Hi", false);
    assert!(!ok);
}

#[tokio::test]
async fn suite_runs_offline_and_does_not_regress_against_baseline() {
    let tasks = load_tasks(TASKS).unwrap();
    let baseline: serde_json::Value = serde_json::from_str(BASELINE).unwrap();
    for mode in ["hybrid", "hybrid_fts"] {
        let report = run_suite(&tasks, mode).await.unwrap();
        let failed: Vec<_> = report.tasks.iter().filter(|t| !t.success).collect();
        let base = &baseline[mode];
        assert!(
            report.success_rate >= base["success_rate"].as_f64().unwrap(),
            "{mode}: success rate regressed; failures: {failed:?}"
        );
        assert!(
            report.tool_call_accuracy >= base["tool_call_accuracy"].as_f64().unwrap(),
            "{mode}: tool-call accuracy regressed"
        );
        assert!(report.total_est_tokens > 0);
    }
}

#[tokio::test]
async fn unknown_tool_is_counted_against_tool_accuracy() {
    let t = task("recover_from_unknown_tool");
    let r = run_task(&t, "hybrid").await.unwrap();
    assert_eq!(r.tools_called, vec!["search_memroy", "search_memory"]);
    assert_eq!(r.valid_tool_calls, 1);
    assert!(r.success, "{:?}", r.failures);
}
