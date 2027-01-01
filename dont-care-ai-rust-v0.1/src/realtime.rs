#![allow(dead_code)]
//! Real-time intelligence: tool routing, retrieval, caching and provenance.
//!
//! Retrieved knowledge is *not* model weights. Everything here stores facts
//! outside the network, injects them as context, and never touches training
//! data or checkpoints.
//!
//! Design notes:
//! - No SQLite crate.  The store is a small append-only file with a length
//!   prefix per record and an in-memory index; it gives us the same
//!   "external, durable, queryable by key" property without a dependency.
//! - Retrieval is strictly ON-DEMAND. No background collection, ever.
//! - Every record carries its source URL and, where the source provides one,
//!   a publication timestamp, so retrieved facts can be cited and dated.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------- time

/// Current date/time in UTC as a Unix timestamp.  `localtime_offset_secs` is
/// informational: the sandbox has no reliable TZ database, so callers should
/// treat this as UTC unless they pass an explicit offset.
pub fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Format a Unix timestamp as `YYYY-MM-DD HH:MM:SS UTC` without a date crate.
pub fn format_utc(ts: i64) -> String {
    let days = ts.div_euclid(86_400);
    let secs = ts.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    format!(
        "{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02} UTC",
        secs / 3600,
        (secs % 3600) / 60,
        secs % 60
    )
}

/// Howard Hinnant's days-from-civil inverse.  Pure integer arithmetic.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Parse `YYYY-MM-DD` into a Unix timestamp at 00:00:00 UTC.  Returns Err on
/// malformed or impossible dates rather than silently guessing.
pub fn parse_date(s: &str) -> Result<i64, String> {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 3 {
        return Err(format!("date {s:?} is not YYYY-MM-DD"));
    }
    let y: i64 = parts[0].parse().map_err(|_| format!("bad year in {s:?}"))?;
    let m: u32 = parts[1].parse().map_err(|_| format!("bad month in {s:?}"))?;
    let d: u32 = parts[2].parse().map_err(|_| format!("bad day in {s:?}"))?;
    if !(1..=12).contains(&m) {
        return Err(format!("month {m} out of range in {s:?}"));
    }
    if !(1..=31).contains(&d) {
        return Err(format!("day {d} out of range in {s:?}"));
    }
    // Reject impossible calendar days (e.g. 2023-02-30).
    let (_, cm, cd) = civil_from_days(0);
    let _ = (cm, cd); // silence unused in this branch
    let probe = days_from_civil(y, m, d);
    let (ry, rm, rd) = civil_from_days(probe);
    if (ry, rm, rd) != (y, m, d) {
        return Err(format!("{s:?} is not a real calendar date"));
    }
    Ok(probe * 86_400)
}

fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let mp = if m > 2 { m - 3 } else { m + 9 } as u64;
    let doy = (153 * mp + 2) / 5 + d as u64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

// ---------------------------------------------------------------- tool protocol

/// A validated tool request.  Anything the model emits must round-trip through
/// `parse_request`, which rejects unknown tools and bad arguments rather than
/// passing them to the network.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolRequest {
    pub tool: Tool,
    pub query: String,
    pub from: Option<i64>,
    pub to: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tool {
    CurrentTime,
    NewsSearch,
    WebSearch,
    ReadPage,
    Weather,
}

impl Tool {
    pub fn name(&self) -> &'static str {
        match self {
            Tool::CurrentTime => "current_time",
            Tool::NewsSearch => "news_search",
            Tool::WebSearch => "web_search",
            Tool::ReadPage => "read_page",
            Tool::Weather => "weather",
        }
    }

    fn from_name(s: &str) -> Option<Tool> {
        match s {
            "current_time" => Some(Tool::CurrentTime),
            "news_search" => Some(Tool::NewsSearch),
            "web_search" => Some(Tool::WebSearch),
            "read_page" => Some(Tool::ReadPage),
            "weather" => Some(Tool::Weather),
            _ => None,
        }
    }
}

/// Parse the model's tool-request JSON.  This is a strict, minimal reader for
/// the documented shape; it rejects anything it does not fully understand so a
/// malformed request never reaches the network.
pub fn parse_request(s: &str) -> Result<ToolRequest, String> {
    let s = s.trim();
    if !s.starts_with('{') || !s.ends_with('}') {
        return Err("request must be a JSON object".into());
    }
    let field = |k: &str| -> Option<String> { read_string_field(s, k) };
    let tool_name = field("tool").ok_or("missing \"tool\" field")?;
    let tool = Tool::from_name(&tool_name)
        .ok_or_else(|| format!("unknown tool {tool_name:?}"))?;
    let query = field("query").unwrap_or_default();
    if tool != Tool::CurrentTime && query.trim().is_empty() {
        return Err(format!("tool {} requires a non-empty query", tool.name()));
    }
    if query.len() > 500 {
        return Err("query exceeds 500 characters".into());
    }
    let from = match field("from") {
        Some(d) => Some(parse_date(&d)?),
        None => None,
    };
    let to = match field("to") {
        Some(d) => Some(parse_date(&d)?),
        None => None,
    };
    if let (Some(f), Some(t)) = (from, to) {
        if f > t {
            return Err(format!("date range inverted: from after to"));
        }
    }
    Ok(ToolRequest { tool, query, from, to })
}

fn read_string_field(s: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let i = s.find(&needle)?;
    let rest = &s[i + needle.len()..];
    let colon = rest.find(':')?;
    let rest = rest[colon + 1..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = rest[1..].chars();
    let mut esc = false;
    while let Some(c) = chars.next() {
        if esc {
            out.push(match c {
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                other => other,
            });
            esc = false;
            continue;
        }
        match c {
            '\\' => esc = true,
            '"' => return Some(out),
            other => out.push(other),
        }
    }
    None
}

// ---------------------------------------------------------------- results

/// One retrieved item, with enough provenance to be cited without inventing.
#[derive(Debug, Clone)]
pub struct Retrieved {
    pub title: String,
    pub url: String,
    pub snippet: String,
    pub published: Option<i64>,
    pub source: String,
}

impl Retrieved {
    /// Render for context injection.  Retrieved facts are prefixed and always
    /// carry a URL so the model can distinguish them from its own knowledge.
    pub fn to_context(&self) -> String {
        let date = self
            .published
            .map(format_utc)
            .unwrap_or_else(|| "undated".to_string());
        format!(
            "[retrieved] {} ({date})\nurl: {}\nsource: {}\n{}",
            self.title, self.url, self.source, self.snippet
        )
    }
}

/// Rank and deduplicate.  Duplicates are detected on normalised URL, which is
/// the only field guaranteed to identify the same page.
pub fn rank_and_dedup(mut items: Vec<Retrieved>) -> Vec<Retrieved> {
    let mut seen = std::collections::HashSet::new();
    items.retain(|r| seen.insert(normalise_url(&r.url)));
    // Prefer dated items, then longer snippets (crude but deterministic).
    items.sort_by(|a, b| {
        b.published
            .is_some()
            .cmp(&a.published.is_some())
            .then(b.snippet.len().cmp(&a.snippet.len()))
    });
    items
}

pub fn normalise_url(u: &str) -> String {
    let mut s = u.trim().to_lowercase();
    if let Some(rest) = s.strip_prefix("https://") {
        s = rest.to_string();
    } else if let Some(rest) = s.strip_prefix("http://") {
        s = rest.to_string();
    }
    if let Some(rest) = s.strip_prefix("www.") {
        s = rest.to_string();
    }
    if let Some(i) = s.find('#') {
        s.truncate(i);
    }
    while s.ends_with('/') {
        s.pop();
    }
    s
}

// ---------------------------------------------------------------- cache

#[derive(Debug, Clone)]
struct CacheEntry {
    value: Vec<Retrieved>,
    expires: Instant,
}

/// Bounded, expiring cache.  Retrieval is expensive and rate-limited, so
/// repeated identical queries within the TTL are served locally.
pub struct Cache {
    entries: HashMap<String, CacheEntry>,
    max_entries: usize,
    ttl: Duration,
    hits: u64,
    misses: u64,
}

impl Cache {
    pub fn new(max_entries: usize, ttl: Duration) -> Self {
        Cache { entries: HashMap::new(), max_entries, ttl, hits: 0, misses: 0 }
    }

    pub fn key_for(req: &ToolRequest) -> String {
        format!(
            "{}|{}|{}|{}",
            req.tool.name(),
            req.query.to_lowercase(),
            req.from.unwrap_or(0),
            req.to.unwrap_or(0)
        )
    }

    pub fn get(&mut self, key: &str) -> Option<Vec<Retrieved>> {
        if let Some(e) = self.entries.get(key) {
            if e.expires > Instant::now() {
                self.hits += 1;
                return Some(e.value.clone());
            }
        }
        if self.entries.contains_key(key) {
            self.entries.remove(key);
        }
        self.misses += 1;
        None
    }

    pub fn put(&mut self, key: String, value: Vec<Retrieved>) {
        if self.entries.len() >= self.max_entries {
            // Evict the entry expiring soonest; keeps behaviour deterministic.
            if let Some(k) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.expires)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&k);
            }
        }
        let expires = Instant::now() + self.ttl;
        self.entries.insert(key, CacheEntry { value, expires });
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

// ---------------------------------------------------------------- store

/// Append-only external knowledge store.  Facts live here, never in weights.
/// Layout: magic(8) then repeated `len(u32) json-len(u32) crc(u32) bytes(crc)`.
pub struct KnowledgeStore {
    path: PathBuf,
    records: Vec<Retrieved>,
}

const STORE_MAGIC: &[u8; 8] = b"DCAIKNW1";

impl KnowledgeStore {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut records = Vec::new();
        if path.exists() {
            let raw = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
            if raw.len() >= 8 && &raw[0..8] == STORE_MAGIC {
                let mut o = 8usize;
                while o + 12 <= raw.len() {
                    let len = u32::from_le_bytes(raw[o..o + 4].try_into().unwrap()) as usize;
                    let crc = u32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap());
                    o += 8;
                    if o + len > raw.len() {
                        break; // truncated tail: stop rather than misparse
                    }
                    let payload = &raw[o..o + len];
                    o += len;
                    if crate::checkpoint::crc32(payload) != crc {
                        continue; // corrupted record: skip, do not fail the whole store
                    }
                    let line = String::from_utf8_lossy(payload);
                    if let Some(r) = record_from_line(&line) {
                        records.push(r);
                    }
                }
            }
        }
        Ok(KnowledgeStore { path: path.to_path_buf(), records })
    }

    pub fn append(&mut self, items: &[Retrieved]) -> Result<usize, String> {
        if items.is_empty() {
            return Ok(0);
        }
        let mut buf: Vec<u8> = Vec::new();
        if !self.path.exists() {
            buf.extend_from_slice(STORE_MAGIC);
        }
        let mut n = 0;
        for r in items {
            let line = record_to_line(r);
            let payload = line.as_bytes();
            buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            buf.extend_from_slice(&crate::checkpoint::crc32(payload).to_le_bytes());
            buf.extend_from_slice(payload);
            n += 1;
        }
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| format!("open {}: {e}", self.path.display()))?;
        f.write_all(&buf).map_err(|e| format!("append: {e}"))?;
        self.records.extend_from_slice(items);
        Ok(n)
    }

    pub fn search(&self, needle: &str, limit: usize) -> Vec<Retrieved> {
        let q = needle.to_lowercase();
        self.records
            .iter()
            .filter(|r| {
                r.title.to_lowercase().contains(&q) || r.snippet.to_lowercase().contains(&q)
            })
            .take(limit)
            .cloned()
            .collect()
    }

    /// Historical lookup restricted to a date range, excluding undated items.
    pub fn search_in_range(&self, needle: &str, from: i64, to: i64, limit: usize) -> Vec<Retrieved> {
        let q = needle.to_lowercase();
        self.records
            .iter()
            .filter(|r| {
                r.published.map(|p| p >= from && p <= to).unwrap_or(false)
                    && (r.title.to_lowercase().contains(&q)
                        || r.snippet.to_lowercase().contains(&q))
            })
            .take(limit)
            .cloned()
            .collect()
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }
}

fn record_to_line(r: &Retrieved) -> String {
    let esc = crate::openrouter::serde_jsonish::escape;
    format!(
        "{{\"title\":\"{}\",\"url\":\"{}\",\"snippet\":\"{}\",\"published\":{},\"source\":\"{}\"}}",
        esc(&r.title),
        esc(&r.url),
        esc(&r.snippet),
        r.published.map(|p| p.to_string()).unwrap_or_else(|| "null".into()),
        esc(&r.source)
    )
}

fn record_from_line(line: &str) -> Option<Retrieved> {
    let s = |k: &str| read_string_field(line, k);
    let title = s("title")?;
    let url = s("url")?;
    let snippet = s("snippet").unwrap_or_default();
    let source = s("source").unwrap_or_default();
    let published = {
        let key = "\"published\"";
        let i = line.find(key)?;
        let rest = &line[i + key.len()..];
        let colon = rest.find(':')?;
        let v = rest[colon + 1..].trim_start();
        let end = v.find(|c: char| c == ',' || c == '}').unwrap_or(v.len());
        v[..end].trim().parse::<i64>().ok()
    };
    Some(Retrieved { title, url, snippet, published, source })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_unix_time() {
        // 2026-12-28T00:00:00Z
        assert_eq!(format_utc(1_798_416_000), "2026-12-28 00:00:00 UTC");
        assert_eq!(format_utc(0), "1970-01-01 00:00:00 UTC");
    }

    #[test]
    fn parses_dates_and_rejects_impossible_ones() {
        assert!(parse_date("2020-01-01").is_ok());
        assert!(parse_date("2023-02-30").is_err(), "Feb 30 must be rejected");
        assert!(parse_date("2020-13-01").is_err(), "month 13 must be rejected");
        assert!(parse_date("not-a-date").is_err());
        assert!(parse_date("2020-1-1").is_ok());
    }

    #[test]
    fn date_round_trip() {
        for d in ["2020-01-01", "1999-12-31", "2024-02-29", "2026-12-28"] {
            let ts = parse_date(d).unwrap();
            let (y, m, day) = civil_from_days(ts.div_euclid(86_400));
            assert_eq!(format!("{y:04}-{m:02}-{day:02}"), d);
        }
    }

    #[test]
    fn routes_known_tools() {
        let r = parse_request(r#"{"tool":"news_search","query":"ai","from":"2020-01-01","to":"2020-12-31"}"#).unwrap();
        assert_eq!(r.tool, Tool::NewsSearch);
        assert_eq!(r.query, "ai");
        assert!(r.from.is_some() && r.to.is_some());

        let t = parse_request(r#"{"tool":"current_time"}"#).unwrap();
        assert_eq!(t.tool, Tool::CurrentTime);
    }

    #[test]
    fn rejects_invalid_requests() {
        assert!(parse_request("not json").is_err());
        assert!(parse_request(r#"{"tool":"rm_rf","query":"x"}"#).is_err());
        assert!(parse_request(r#"{"tool":"web_search"}"#).is_err(), "missing query");
        assert!(parse_request(r#"{"tool":"news_search","query":"x","from":"2024-01-01","to":"2023-01-01"}"#).is_err());
        assert!(parse_request(r#"{"tool":"news_search","query":"x","from":"2020-99-01"}"#).is_err());
        let long = format!(r#"{{"tool":"web_search","query":"{}"}}"#, "a".repeat(600));
        assert!(parse_request(&long).is_err());
    }

    #[test]
    fn dedups_by_normalised_url() {
        let mk = |u: &str| Retrieved {
            title: "t".into(), url: u.into(), snippet: "s".into(),
            published: None, source: "test".into(),
        };
        let r = rank_and_dedup(vec![
            mk("https://Example.com/a/"),
            mk("http://example.com/a"),
            mk("https://example.com/b"),
        ]);
        assert_eq!(r.len(), 2, "https and http trailing-slash variants must collapse");
    }

    #[test]
    fn cache_expires() {
        let mut c = Cache::new(4, Duration::from_millis(30));
        let item = vec![Retrieved {
            title: "t".into(), url: "u".into(), snippet: "s".into(),
            published: None, source: "test".into(),
        }];
        c.put("k".into(), item.clone());
        assert!(c.get("k").is_some(), "fresh entry must hit");
        std::thread::sleep(Duration::from_millis(60));
        assert!(c.get("k").is_none(), "expired entry must miss");
        assert_eq!(c.stats(), (1, 1));
    }

    #[test]
    fn cache_is_bounded() {
        let mut c = Cache::new(2, Duration::from_secs(60));
        for i in 0..5 {
            c.put(format!("k{i}"), vec![]);
        }
        assert!(c.len() <= 2, "cache must respect max_entries, got {}", c.len());
    }

    #[test]
    fn historical_range_filters_undated() {
        let mk = |title: &str, p: Option<i64>| Retrieved {
            title: title.into(), url: format!("u/{title}"), snippet: "ai".into(),
            published: p, source: "test".into(),
        };
        let dir = std::env::temp_dir().join("dcai_store_test");
        let _ = std::fs::remove_file(&dir);
        let mut st = KnowledgeStore::open(&dir).unwrap();
        st.append(&[
            mk("in-range", Some(parse_date("2020-06-01").unwrap())),
            mk("out-of-range", Some(parse_date("2023-06-01").unwrap())),
            mk("undated", None),
        ]).unwrap();
        // Reopen to prove durability.
        let st = KnowledgeStore::open(&dir).unwrap();
        assert_eq!(st.len(), 3);
        let from = parse_date("2020-01-01").unwrap();
        let to = parse_date("2020-12-31").unwrap();
        let hits = st.search_in_range("ai", from, to, 10);
        assert_eq!(hits.len(), 1, "only the dated in-range item may match");
        assert_eq!(hits[0].title, "in-range");
    }
}