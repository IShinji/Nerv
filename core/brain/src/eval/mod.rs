//! Offline agent eval (issue #71): a fixed task set run through the real
//! tool loop ([`crate::turn::model_loop::run_model_loop`]) with the model
//! replaced by a scripted cassette, so the suite runs in CI with no network
//! and no paid API.
//!
//! What is real and what is scripted:
//! - **Scripted**: the model's turns (tool calls and final text) come from the
//!   task's `cassette`. Under replay the model can never be "wrong" in a new
//!   way, so the suite measures the harness — tool dispatch, the confirmation
//!   gate, memory retrieval, unknown-tool handling — and catches regressions
//!   there. Measuring a live model needs a recorded cassette from that model
//!   (not done here).
//! - **Real**: every tool call executes natively against a temp project root
//!   seeded with the task's messages and facts; tool outputs, the token
//!   estimate (Nerv's own estimator over the actual message list) and the
//!   wall-clock latency are measured, not scripted.
//!
//! Grading per task: `success` = every expected tool was called in order,
//! every `tool_output_contains` string appears in some tool output, every
//! `answer_contains` string appears in the reply, and the pending-action state
//! matches `expect_pending`. Tool-call accuracy = calls that name a
//! registered tool listed in `expected_tools`, over all calls.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::llm::{ChatMessage, CompletionResult, FunctionCall, LlmError, ToolCall};
use crate::memory::{DailyConversation, MemoryManager, StoredChatMessage, DEFAULT_SCOPE};
use crate::turn::model_loop::{run_model_loop, LoopContext, ModelCaller, ProgressCallback};
use crate::turn::{estimate_tokens, TraceRecord};

/// One seeded chat message (`date` = `YYYY-MM-DD` day file).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SeedMessage {
    pub date: String,
    pub role: String,
    pub content: String,
}

/// One scripted model turn.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct CassetteTurn {
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub tool_calls: Vec<ScriptedCall>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ScriptedCall {
    pub name: String,
    #[serde(default)]
    pub arguments: serde_json::Value,
}

/// One eval task.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EvalTask {
    pub id: String,
    pub prompt: String,
    #[serde(default)]
    pub seed_messages: Vec<SeedMessage>,
    /// Written verbatim to `personal/memory/facts.md`.
    #[serde(default)]
    pub seed_facts: String,
    #[serde(default)]
    pub expected_tools: Vec<String>,
    #[serde(default)]
    pub tool_output_contains: Vec<String>,
    #[serde(default)]
    pub answer_contains: Vec<String>,
    #[serde(default)]
    pub expect_pending: bool,
    pub cassette: Vec<CassetteTurn>,
}

/// The graded outcome of one task.
#[derive(Debug, Clone, Serialize)]
pub struct TaskResult {
    pub id: String,
    pub success: bool,
    pub failures: Vec<String>,
    pub tools_called: Vec<String>,
    pub valid_tool_calls: usize,
    /// Nerv's token estimate over the final message list (prompt + tool
    /// outputs + replies), not a provider-reported count.
    pub est_tokens: i64,
    pub latency_ms: f64,
}

/// Suite-level aggregates.
#[derive(Debug, Clone, Serialize)]
pub struct SuiteReport {
    pub retrieval_mode: String,
    pub tasks: Vec<TaskResult>,
    pub success_rate: f64,
    pub tool_call_accuracy: f64,
    pub total_tool_calls: usize,
    pub total_est_tokens: i64,
    pub mean_latency_ms: f64,
}

/// Parse a task file (YAML list of [`EvalTask`]).
pub fn load_tasks(yaml: &str) -> Result<Vec<EvalTask>, serde_yaml::Error> {
    serde_yaml::from_str(yaml)
}

/// Replays a cassette and records every message list it was handed.
struct ReplayCaller {
    turns: Mutex<std::collections::VecDeque<CassetteTurn>>,
    seen: Mutex<Vec<Vec<ChatMessage>>>,
}

#[async_trait::async_trait]
impl ModelCaller for ReplayCaller {
    async fn complete(
        &self,
        messages: &[ChatMessage],
        _model: &str,
        _tools: Option<&[serde_json::Value]>,
        _tool_names: &[String],
        _scope: &str,
        _progress: Option<&ProgressCallback>,
    ) -> Result<CompletionResult, LlmError> {
        if let Ok(mut seen) = self.seen.lock() {
            seen.push(messages.to_vec());
        }
        let turn = self
            .turns
            .lock()
            .map_err(|e| LlmError::Unsupported(e.to_string()))?
            .pop_front()
            .ok_or_else(|| LlmError::Unsupported("cassette exhausted".into()))?;
        Ok(CompletionResult {
            content: turn.content,
            tool_calls: turn
                .tool_calls
                .into_iter()
                .map(|c| ToolCall {
                    function: FunctionCall {
                        name: c.name,
                        arguments: c.arguments,
                    },
                })
                .collect(),
            runs_own_tool_loop: false,
            provider: "replay".into(),
            duration_ms: None,
            cost_usd: None,
            usage: None,
        })
    }
}

/// A per-task scratch project root under the OS temp dir, removed on drop
/// (only this directory, which the run created).
struct TempRoot(std::path::PathBuf);

impl TempRoot {
    fn new() -> std::io::Result<Self> {
        let dir = std::env::temp_dir().join(format!("nerv-eval-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn seed(root: &Path, task: &EvalTask, retrieval_mode: &str) -> std::io::Result<()> {
    let manager = MemoryManager::new(root, DEFAULT_SCOPE);
    let mut by_day: std::collections::BTreeMap<&str, Vec<StoredChatMessage>> = Default::default();
    for m in &task.seed_messages {
        by_day
            .entry(m.date.as_str())
            .or_default()
            .push(StoredChatMessage::new(&m.role, &m.content));
    }
    for (date, messages) in by_day {
        manager.save_conversation(&DailyConversation {
            date: date.to_string(),
            messages,
            summary: String::new(),
        });
    }
    if !task.seed_facts.is_empty() {
        std::fs::write(&manager.facts_file, &task.seed_facts)?;
    }
    // A user config selecting the retrieval mode under test (the default
    // config is not present in a temp root, so every other key defaults).
    std::fs::create_dir_all(root.join("core"))?;
    std::fs::write(
        root.join("core").join("config.default.yaml"),
        format!("brain:\n  retrieval_mode: \"{retrieval_mode}\"\n"),
    )?;
    Ok(())
}

/// Grade a finished run. Split out so the grader itself is unit-tested
/// against known-bad runs.
pub fn grade(
    task: &EvalTask,
    tools_called: &[String],
    tool_outputs: &[String],
    reply: &str,
    pending_created: bool,
) -> (bool, Vec<String>, usize) {
    let mut failures = Vec::new();
    // Expected tools must appear as an ordered subsequence.
    let mut it = tools_called.iter();
    for want in &task.expected_tools {
        if !it.any(|t| t == want) {
            failures.push(format!("expected tool {want} not called in order"));
        }
    }
    if task.expected_tools.is_empty() && !tools_called.is_empty() {
        failures.push(format!("expected no tools, got {tools_called:?}"));
    }
    for needle in &task.tool_output_contains {
        if !tool_outputs.iter().any(|o| o.contains(needle.as_str())) {
            failures.push(format!("no tool output contains {needle:?}"));
        }
    }
    for needle in &task.answer_contains {
        if !reply.contains(needle.as_str()) {
            failures.push(format!("reply lacks {needle:?}"));
        }
    }
    if pending_created != task.expect_pending {
        failures.push(format!(
            "pending action: expected {}, got {pending_created}",
            task.expect_pending
        ));
    }
    let registry = crate::tools::ToolRegistry;
    let valid = tools_called
        .iter()
        .filter(|t| registry.get_tool(t).is_some() && task.expected_tools.contains(t))
        .count();
    (failures.is_empty(), failures, valid)
}

/// Run one task in a fresh temp project root.
pub async fn run_task(task: &EvalTask, retrieval_mode: &str) -> std::io::Result<TaskResult> {
    let tmp = TempRoot::new()?;
    let root = tmp.0.as_path();
    seed(root, task, retrieval_mode)?;

    let caller = ReplayCaller {
        turns: Mutex::new(task.cassette.clone().into()),
        seen: Mutex::new(Vec::new()),
    };
    let mut trace = TraceRecord::default();
    let memory = Arc::new(MemoryManager::new(root, DEFAULT_SCOPE));
    let messages = vec![
        ChatMessage::system("You are Nerv. Use tools when they help."),
        ChatMessage::user(task.prompt.clone()),
    ];
    let started = Instant::now();
    let reply = {
        let mut ctx = LoopContext {
            caller: &caller,
            progress: None,
            trace: &mut trace,
            max_rounds: 6,
            sender: "eval",
            channel: "eval",
            scope: DEFAULT_SCOPE,
            project_root: root,
            memory,
            pending_notifications: Vec::new(),
        };
        run_model_loop(&mut ctx, "eval", "replay", messages, None, &[], "eval", 1)
            .await
            .map(|(reply, _meta)| reply)
            .unwrap_or_else(|e| format!("[loop error] {e}"))
    };
    let latency_ms = started.elapsed().as_secs_f64() * 1000.0;

    // Tool outputs are the `tool` messages the loop fed back to the model;
    // the last list the caller saw holds all of them (a suspended action
    // ends the loop before another call, so also scan for the reply).
    let seen = caller.seen.lock().map(|s| s.clone()).unwrap_or_default();
    let last = seen.last().cloned().unwrap_or_default();
    let tool_outputs: Vec<String> = last
        .iter()
        .filter(|m| m.role == "tool")
        .map(|m| m.content.clone())
        .chain(std::iter::once(reply.clone()))
        .collect();
    let mut all = last;
    all.push(ChatMessage::assistant(reply.clone()));
    let est_tokens = estimate_tokens(&all);

    let (success, failures, valid_tool_calls) = grade(
        task,
        &trace.tools_called,
        &tool_outputs,
        &reply,
        trace.pending_created,
    );
    Ok(TaskResult {
        id: task.id.clone(),
        success,
        failures,
        tools_called: trace.tools_called.clone(),
        valid_tool_calls,
        est_tokens,
        latency_ms,
    })
}

/// Run the whole suite under one retrieval mode.
pub async fn run_suite(tasks: &[EvalTask], retrieval_mode: &str) -> std::io::Result<SuiteReport> {
    let mut results = Vec::new();
    for task in tasks {
        results.push(run_task(task, retrieval_mode).await?);
    }
    let n = results.len().max(1) as f64;
    let total_calls: usize = results.iter().map(|r| r.tools_called.len()).sum();
    let valid: usize = results.iter().map(|r| r.valid_tool_calls).sum();
    Ok(SuiteReport {
        retrieval_mode: retrieval_mode.to_string(),
        success_rate: results.iter().filter(|r| r.success).count() as f64 / n,
        tool_call_accuracy: if total_calls == 0 {
            1.0
        } else {
            valid as f64 / total_calls as f64
        },
        total_tool_calls: total_calls,
        total_est_tokens: results.iter().map(|r| r.est_tokens).sum(),
        mean_latency_ms: results.iter().map(|r| r.latency_ms).sum::<f64>() / n,
        tasks: results,
    })
}

/// Render reports as a markdown table (one block per retrieval mode).
pub fn render_markdown(reports: &[SuiteReport]) -> String {
    let mut out = String::from(
        "# Agent eval report\n\nGenerated by `cargo run -p nerv-brain --example agent_eval`. \
         Model turns are replayed from `eval/agent_tasks.yaml` (scripted, not a live model); \
         tools run for real. Tokens = Nerv's estimator over the final message list. \
         Latency = local wall clock, machine-dependent.\n\n",
    );
    out.push_str("| retrieval_mode | tasks | success rate | tool-call accuracy | tool calls | est. tokens | mean latency ms |\n|---|---|---|---|---|---|---|\n");
    for r in reports {
        out.push_str(&format!(
            "| {} | {} | {:.3} | {:.3} | {} | {} | {:.1} |\n",
            r.retrieval_mode,
            r.tasks.len(),
            r.success_rate,
            r.tool_call_accuracy,
            r.total_tool_calls,
            r.total_est_tokens,
            r.mean_latency_ms
        ));
    }
    for r in reports {
        out.push_str(&format!(
            "\n## {}\n\n| task | ok | tools | est. tokens | failures |\n|---|---|---|---|---|\n",
            r.retrieval_mode
        ));
        for t in &r.tasks {
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} |\n",
                t.id,
                if t.success { "yes" } else { "no" },
                t.tools_called.join(", "),
                t.est_tokens,
                t.failures.join("; ")
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests;

pub mod routing;
