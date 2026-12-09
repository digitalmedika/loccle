//! Deterministic history selection based on Cline's `basic-compaction.ts`.
use crate::{
    AgentMessage, AgentMessagePart as Part, AgentMessageRole as Role, AgentPrepareTurnResult,
    PrepareTurnHandler, prepare_turn_handler,
};
use serde_json::Value;

pub(super) fn typed(m: &AgentMessage) -> bool {
    let meta = m.metadata.as_ref();
    m.role == Role::User
        && meta
            .and_then(|v| v.get("userRunSpan"))
            .and_then(Value::as_i64)
            != Some(0)
        && meta.and_then(|v| v.get("kind")).and_then(Value::as_str) != Some("compaction_summary")
        && m.content
            .iter()
            .any(|p| matches!(p, Part::Text{text} if !text.trim().is_empty()))
}

// Count only the model-facing content, not timestamps, IDs or accounting metadata.
pub(super) fn estimate(m: &AgentMessage) -> usize {
    4 + serde_json::to_vec(&m.content).map_or(0, |v| v.len().div_ceil(4))
}

/// Cline-style basic compaction. Both limits are estimated **message** tokens;
/// callers reserve room for system prompt, tool schemas and model output separately.
/// Typed prompts are mandatory, so the target is best effort. Does not edit the session.
/// ```
/// use sontoloyo::{AgentConfig, core::basic_compaction};
/// let config = AgentConfig { prepare_turn: Some(basic_compaction(24_000, 16_000)), ..Default::default() };
/// ```
pub fn basic_compaction(trigger_tokens: usize, target_tokens: usize) -> PrepareTurnHandler {
    prepare_turn_handler(move |ctx| async move {
        project(
            &ctx.messages,
            trigger_tokens,
            target_tokens,
            ctx.overflow_recovery,
        )
        .map(|messages| AgentPrepareTurnResult {
            messages: Some(messages),
            system_prompt: None,
        })
    })
}

/// Basic policy with Cline's automatic request budget. Supply the model's
/// **maximum input tokens**, not its combined input/output context window.
/// Unknown models skip auto compaction; confirmed overflow can still recover.
/// ```
/// use sontoloyo::{AgentConfig, core::auto_basic_compaction};
/// let config = AgentConfig { prepare_turn: Some(auto_basic_compaction(Some(128_000))), ..Default::default() };
/// ```
pub fn auto_basic_compaction(max_input_tokens: Option<usize>) -> PrepareTurnHandler {
    prepare_turn_handler(move |ctx| async move {
        let limit = max_input_tokens
            .filter(|&n| n > 0)
            .or(ctx.overflow_recovery.then_some(128_000))?;
        let overhead = ctx.system_prompt.as_deref().unwrap_or("").len().div_ceil(4)
            + if ctx.tools.is_empty() {
                0
            } else {
                serde_json::to_vec(&ctx.tools).ok()?.len().div_ceil(4)
            };
        let estimate = ctx.messages.iter().map(estimate).sum::<usize>() + overhead;
        let factor = (ctx.previous_request_input_tokens.unwrap_or_default() as f64
            / estimate.max(1) as f64)
            .clamp(1.0, 4.0);
        let request_trigger = (limit as f64 / factor * 0.9) as usize;
        let trigger = request_trigger.saturating_sub(overhead).max(1);
        let target = ((request_trigger as f64 * 0.7) as usize)
            .saturating_sub(overhead)
            .max(1);
        project(&ctx.messages, trigger, target, ctx.overflow_recovery).map(|messages| {
            AgentPrepareTurnResult {
                messages: Some(messages),
                system_prompt: None,
            }
        })
    })
}

fn project(
    history: &[AgentMessage],
    trigger: usize,
    target: usize,
    overflow: bool,
) -> Option<Vec<AgentMessage>> {
    let costs: Vec<_> = history.iter().map(estimate).collect();
    let total = costs.iter().sum::<usize>();
    if history.len() < 2 || (!overflow && total < trigger.max(1)) {
        return None;
    }
    let starts: Vec<_> = history
        .iter()
        .enumerate()
        .filter_map(|(i, m)| typed(m).then_some(i))
        .collect();
    let latest = *starts.last()?;
    let target = target.min(trigger).max(1);
    let mut left = if overflow {
        target.min(total / 2)
    } else {
        target
    };
    let mut kept = vec![None; history.len()];
    let frozen = |i: usize| {
        history[i]
            .metadata
            .as_ref()
            .and_then(|m| m.get("compaction"))
            .and_then(Value::as_str)
            == Some("preserved")
    };
    for (i, m) in history.iter().enumerate() {
        if typed(m) || frozen(i) {
            kept[i] = Some(m.clone());
            left = left.saturating_sub(costs[i]);
        }
    }
    // Spend remaining space on the live suffix before considering older answers.
    let mut cut = history.len();
    let mut available = left;
    while cut > latest + 1 && !frozen(cut - 1) && costs[cut - 1] <= available {
        cut -= 1;
        available -= costs[cut];
    }
    while cut < history.len() && history[cut].role != Role::Assistant {
        cut += 1;
    }
    for i in cut..history.len() {
        kept[i] = Some(history[i].clone());
        left -= costs[i];
    }
    for span in starts.windows(2).rev() {
        if let Some(i) = (span[0] + 1..span[1]).rev().find(|&i| {
            history[i].role == Role::Assistant && history[i].tool_calls().next().is_none()
        }) {
            if frozen(i) {
                continue;
            }
            let mut answer = history[i].clone();
            answer
                .content
                .retain(|p| matches!(p, Part::Text { text } if !text.trim().is_empty()));
            let cost = estimate(&answer);
            if !answer.content.is_empty() && cost <= left {
                kept[i] = Some(answer);
                left -= cost;
            }
        }
    }
    let mut projected = super::merge::merge(
        history,
        kept.into_iter()
            .enumerate()
            .filter_map(|(i, m)| Some((i, m?)))
            .collect(),
    );
    if projected.iter().map(estimate).sum::<usize>() >= total {
        return None;
    }
    let removed = history.len().saturating_sub(projected.len());
    for (i, m) in projected.iter_mut().enumerate() {
        m.metrics = None;
        if i == 0 && typed(m) {
            let meta = m.metadata.get_or_insert_with(Default::default);
            meta.insert("kind".into(), "compaction".into());
            meta.insert(
                "reason".into(),
                if overflow {
                    "overflow_recovery_compaction"
                } else {
                    "auto_compaction"
                }
                .into(),
            );
            let prior = meta
                .get("messagesRemoved")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            meta.insert(
                "messagesRemoved".into(),
                prior.saturating_add(removed as u64).into(),
            );
            meta.insert("displayRole".into(), "system".into());
            if history.iter().any(|m| m.metrics.is_some()) {
                let prior = meta.get("usageBefore");
                let mut usage = crate::AgentUsage::default();
                for metrics in history.iter().filter_map(|m| m.metrics.as_ref()) {
                    usage.add(metrics);
                }
                let count = |key: &str, n: u64| {
                    prior
                        .and_then(|v| v.get(key))
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                        .saturating_add(n)
                };
                let totals = serde_json::json!({
                    "inputTokens": count("inputTokens", usage.input_tokens),
                    "outputTokens": count("outputTokens", usage.output_tokens),
                    "cacheReadTokens": count("cacheReadTokens", usage.cache_read_tokens),
                    "cacheWriteTokens": count("cacheWriteTokens", usage.cache_write_tokens),
                    "cost": prior.and_then(|v|v.get("cost")).and_then(Value::as_f64).unwrap_or(0.0) + usage.total_cost.unwrap_or(0.0),
                });
                meta.insert("usageBefore".into(), totals);
            }
        } else if !typed(m) {
            m.metadata
                .get_or_insert_with(Default::default)
                .insert("compaction".into(), "preserved".into());
        }
    }
    Some(projected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn basic_preserves_prompts_old_answer_and_live_tool_pair() {
        let call = || {
            AgentMessage::new(
                Role::Assistant,
                vec![Part::tool_call("1", "read", json!({}))],
            )
        };
        let result = |s: &str| {
            AgentMessage::new(
                Role::Tool,
                vec![Part::tool_result("1", "read", json!(s), None)],
            )
        };
        let history = vec![
            AgentMessage::user("first"),
            call(),
            result(&"x".repeat(8000)),
            AgentMessage::new(Role::Assistant, vec![Part::text("decision")]),
            AgentMessage::user("next"),
            call(),
            result("small"),
        ];
        assert!(project(&history, 5000, 500, false).is_none());
        let projected = project(&history, 5000, 500, true).unwrap();
        assert!(projected[0].text().contains("first"));
        assert_eq!(projected[1].text(), "decision");
        assert!(
            projected[2..]
                .iter()
                .map(|m| &m.id)
                .eq(history[4..].iter().map(|m| &m.id))
        );
    }
    #[test]
    fn never_truncates_only_prompt() {
        assert!(project(&[AgentMessage::user("important".repeat(200))], 1, 1, true).is_none());
    }
}
