//! 5-field cron expression parser and timezone-aware next-occurrence evaluator
//! (equivalent to `cron/schedule/scheduler.ts` in `@cline/core`).

use std::collections::BTreeSet;

use chrono::{Datelike, Local, TimeZone, Timelike, Utc};
use chrono_tz::Tz;

use super::types::{AutomationError, AutomationResult, now_epoch_ms};

const MONTH_NAMES: [&str; 12] = [
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
];

const DOW_NAMES: [&str; 7] = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"];

/// Parsed 5-field cron schedule (`minute hour day-of-month month day-of-week`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCron {
    pub minutes: Vec<u32>,
    pub hours: Vec<u32>,
    pub days_of_month: Vec<u32>,
    pub months: Vec<u32>,
    pub days_of_week: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
struct CronDateParts {
    month: u32,
    day_of_month: u32,
    day_of_week: u32,
    hour: u32,
    minute: u32,
}

fn resolve_value(raw: &str, min: u32, max: u32, names: Option<&[&str]>) -> AutomationResult<u32> {
    let lower = raw.to_ascii_lowercase();
    if let Some(names) = names {
        if let Some(idx) = names.iter().position(|name| *name == lower) {
            return Ok(idx as u32 + min);
        }
    }
    let value: u32 = raw.parse().map_err(|_| {
        AutomationError::InvalidSchedule(format!(
            "Invalid cron value \"{raw}\" for range [{min}-{max}]"
        ))
    })?;
    if value < min || value > max {
        return Err(AutomationError::InvalidSchedule(format!(
            "Invalid cron value \"{raw}\" for range [{min}-{max}]"
        )));
    }
    Ok(value)
}

fn parse_cron_field(
    token: &str,
    min: u32,
    max: u32,
    names: Option<&[&str]>,
) -> AutomationResult<Vec<u32>> {
    let mut results = BTreeSet::new();

    for part in token.split(',') {
        if part == "*" {
            for value in min..=max {
                results.insert(value);
            }
            continue;
        }

        if let Some((range_part, step_part)) = part.split_once('/') {
            let step: u32 = step_part.parse().map_err(|_| {
                AutomationError::InvalidSchedule(format!("Invalid step \"{step_part}\""))
            })?;
            if step < 1 {
                return Err(AutomationError::InvalidSchedule(format!(
                    "Invalid step \"{step_part}\""
                )));
            }
            let (from, to) = if range_part == "*" {
                (min, max)
            } else if let Some((start_s, end_s)) = range_part.split_once('-') {
                (
                    resolve_value(start_s, min, max, names)?,
                    resolve_value(end_s, min, max, names)?,
                )
            } else {
                (resolve_value(range_part, min, max, names)?, max)
            };
            if from > to {
                return Err(AutomationError::InvalidSchedule(format!(
                    "Invalid cron range \"{range_part}\""
                )));
            }
            let mut value = from;
            while value <= to {
                results.insert(value);
                value = match value.checked_add(step) {
                    Some(next) => next,
                    None => break,
                };
            }
            continue;
        }

        if let Some((start_s, end_s)) = part.split_once('-') {
            let from = resolve_value(start_s, min, max, names)?;
            let to = resolve_value(end_s, min, max, names)?;
            if from > to {
                return Err(AutomationError::InvalidSchedule(format!(
                    "Invalid cron range \"{part}\""
                )));
            }
            for value in from..=to {
                results.insert(value);
            }
            continue;
        }

        results.insert(resolve_value(part, min, max, names)?);
    }

    if results.is_empty() {
        return Err(AutomationError::InvalidSchedule(format!(
            "Invalid cron field \"{token}\": no values parsed"
        )));
    }
    Ok(results.into_iter().collect())
}

/// Parse a 5-field cron expression (`minute hour day-of-month month day-of-week`).
pub fn parse_cron(pattern: &str) -> AutomationResult<ParsedCron> {
    let fields: Vec<&str> = pattern.split_whitespace().collect();
    if fields.len() != 5 {
        return Err(AutomationError::InvalidSchedule(format!(
            "Invalid cron pattern \"{pattern}\": expected 5 fields, got {}",
            fields.len()
        )));
    }
    Ok(ParsedCron {
        minutes: parse_cron_field(fields[0], 0, 59, None)?,
        hours: parse_cron_field(fields[1], 0, 23, None)?,
        days_of_month: parse_cron_field(fields[2], 1, 31, None)?,
        months: parse_cron_field(fields[3], 1, 12, Some(&MONTH_NAMES))?,
        days_of_week: parse_cron_field(fields[4], 0, 6, Some(&DOW_NAMES))?,
    })
}

/// Validate cron expression syntax.
pub fn validate_cron_pattern(pattern: &str) -> AutomationResult<()> {
    parse_cron(pattern).map(|_| ())
}

fn normalize_timezone(timezone: Option<&str>) -> Option<&str> {
    timezone.map(str::trim).filter(|s| !s.is_empty())
}

/// Validate an optional IANA timezone name (empty or `None` uses system local time).
pub fn validate_timezone(timezone: Option<&str>) -> AutomationResult<Option<Tz>> {
    let Some(tz_name) = normalize_timezone(timezone) else {
        return Ok(None);
    };
    let tz = tz_name.parse::<Tz>().map_err(|_| {
        AutomationError::InvalidSchedule(format!("Invalid IANA timezone \"{tz_name}\""))
    })?;
    Ok(Some(tz))
}

/// Validate both the cron expression and timezone and verify an occurrence exists within 4 years.
pub fn validate_cron_schedule(
    pattern: &str,
    timezone: Option<&str>,
    after_ms: Option<i64>,
) -> AutomationResult<()> {
    let after = after_ms.unwrap_or_else(now_epoch_ms);
    get_next_cron_time(pattern, after, timezone).map(|_| ())
}

fn date_parts_in_tz(timestamp_ms: i64, tz: Tz) -> Option<CronDateParts> {
    let dt = Utc.timestamp_millis_opt(timestamp_ms).single()?.with_timezone(&tz);
    Some(CronDateParts {
        month: dt.month(),
        day_of_month: dt.day(),
        day_of_week: dt.weekday().num_days_from_sunday(),
        hour: dt.hour(),
        minute: dt.minute(),
    })
}

fn date_parts_local(timestamp_ms: i64) -> Option<CronDateParts> {
    let dt = Utc.timestamp_millis_opt(timestamp_ms).single()?.with_timezone(&Local);
    Some(CronDateParts {
        month: dt.month(),
        day_of_month: dt.day(),
        day_of_week: dt.weekday().num_days_from_sunday(),
        hour: dt.hour(),
        minute: dt.minute(),
    })
}

fn cron_matches(cron: &ParsedCron, parts: CronDateParts) -> bool {
    cron.months.contains(&parts.month)
        && cron.days_of_month.contains(&parts.day_of_month)
        && cron.days_of_week.contains(&parts.day_of_week)
        && cron.hours.contains(&parts.hour)
        && cron.minutes.contains(&parts.minute)
}

/// Compute the next UTC epoch millisecond timestamp strictly after `after_ms` matching `pattern`.
///
/// Matches Cline's semantics:
/// - Always rounds down to the current minute and advances by at least +1 minute.
/// - Searches up to 4 years (including leap years) in either the specified IANA `timezone`
///   or the system local timezone when omitted.
/// - Safe across DST spring-forward / fall-back transitions and non-whole-hour timezone offsets.
pub fn get_next_cron_time(
    pattern: &str,
    after_ms: i64,
    timezone: Option<&str>,
) -> AutomationResult<i64> {
    let cron = parse_cron(pattern)?;
    let tz = validate_timezone(timezone)?;

    // Start at the next whole minute boundary strictly after `after_ms`.
    let base_minute_ms = after_ms.div_euclid(60_000) * 60_000;
    let mut cursor_ms = base_minute_ms + 60_000;

    // 4 years + 2 days buffer to comfortably cover leap years (matching Cline's +4 years).
    let limit_ms = base_minute_ms + (4 * 365 + 2) * 86_400_000_i64;

    while cursor_ms <= limit_ms {
        let parts = match tz {
            Some(tz) => date_parts_in_tz(cursor_ms, tz),
            None => date_parts_local(cursor_ms),
        }
        .ok_or_else(|| {
            AutomationError::InvalidSchedule("Timestamp out of range during cron evaluation".into())
        })?;

        if cron_matches(&cron, parts) {
            return Ok(cursor_ms);
        }

        // Fast-path coarse skips that cannot overshoot any valid boundary or DST transition:
        // 1. If the month doesn't match and we're not near month-end (day <= 26), skip 12h safely.
        if !cron.months.contains(&parts.month) && parts.day_of_month <= 26 {
            cursor_ms += 12 * 3_600_000;
            continue;
        }
        // 2. If the day doesn't match and we're well away from midnight (hour <= 20), skip 2h safely.
        if (!cron.days_of_month.contains(&parts.day_of_month)
            || !cron.days_of_week.contains(&parts.day_of_week))
            && parts.hour <= 20
        {
            cursor_ms += 2 * 3_600_000;
            continue;
        }

        cursor_ms += 60_000;
    }

    match normalize_timezone(timezone) {
        Some(tz_name) => Err(AutomationError::InvalidSchedule(format!(
            "No cron occurrence found within 4 years for pattern \"{pattern}\" in timezone \"{tz_name}\""
        ))),
        None => Err(AutomationError::InvalidSchedule(format!(
            "No cron occurrence found within 4 years for pattern \"{pattern}\""
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::automation::types::parse_iso_millis;

    #[test]
    fn parses_ranges_steps_lists_and_names() {
        let cron = parse_cron("*/15 9-17 1,15 jan-mar mon,wed,fri").unwrap();
        assert_eq!(cron.minutes, vec![0, 15, 30, 45]);
        assert_eq!(cron.hours, vec![9, 10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(cron.days_of_month, vec![1, 15]);
        assert_eq!(cron.months, vec![1, 2, 3]);
        assert_eq!(cron.days_of_week, vec![1, 3, 5]);
    }

    #[test]
    fn rejects_invalid_patterns_and_timezones() {
        assert!(parse_cron("* * * *").is_err());
        assert!(parse_cron("60 * * * *").is_err());
        assert!(parse_cron("*/0 * * * *").is_err());
        assert!(parse_cron("0 10-5 * * *").is_err());
        assert!(validate_timezone(Some("Mars/Olympus")).is_err());
        assert!(validate_timezone(Some("Asia/Jakarta")).is_ok());
    }

    #[test]
    fn computes_next_time_in_iana_timezone_and_across_dst() {
        // 2026-03-08 is US spring-forward day in America/New_York (02:00 jumps to 03:00).
        // Asking for 03:30 America/New_York starting at 06:00Z (01:00 EST) should yield 07:30Z (03:30 EDT).
        let after = parse_iso_millis("2026-03-08T06:00:00.000Z").unwrap();
        let next = get_next_cron_time("30 3 * * *", after, Some("America/New_York")).unwrap();
        assert_eq!(next, parse_iso_millis("2026-03-08T07:30:00.000Z").unwrap());
    }

    #[test]
    fn computes_next_time_in_jakarta_timezone() {
        // 2026-05-01T00:00:00Z is 07:00 WIB (Asia/Jakarta, UTC+7).
        // Schedule "0 9 * * *" in Asia/Jakarta should fire at 02:00Z.
        let after = parse_iso_millis("2026-05-01T00:00:00.000Z").unwrap();
        let next = get_next_cron_time("0 9 * * *", after, Some("Asia/Jakarta")).unwrap();
        assert_eq!(next, parse_iso_millis("2026-05-01T02:00:00.000Z").unwrap());
    }

    #[test]
    fn rejects_impossible_calendar_date() {
        // Feb 31 never exists.
        let after = parse_iso_millis("2026-01-01T00:00:00.000Z").unwrap();
        assert!(get_next_cron_time("0 0 31 2 *", after, Some("UTC")).is_err());
    }
}
