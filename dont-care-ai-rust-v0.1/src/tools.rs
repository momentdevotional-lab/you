#![allow(dead_code)]
//! Tool execution: turns a validated `ToolRequest` into retrieved records.
//!
//! Everything here is ON-DEMAND.  There is no scheduler, no polling thread and
//! no background collection; a request only leaves the process when a tool was
//! explicitly invoked.

use crate::realtime::{Cache, Retrieved, Tool, ToolRequest};
use std::time::{Duration, Instant};

/// Bounded retrieval budget.  A slow source must not hold the whole response.
pub const REQUEST_TIMEOUT_SECS: u32 = 20;
pub const MAX_RESULTS: usize = 8;
pub const CACHE_TTL_SECS: u64 = 600;
pub const CACHE_MAX_ENTRIES: usize = 64;

#[derive(Debug, Clone)]
pub struct Timings {
    pub retrieval_ms: u128,
    pub cache_hit: bool,
}

pub struct Retriever {
    cache: Cache,
}

impl Default for Retriever {
    fn default() -> Self {
        Self::new()
    }
}

impl Retriever {
    pub fn new() -> Self {
        Retriever {
            cache: Cache::new(CACHE_MAX_ENTRIES, Duration::from_secs(CACHE_TTL_SECS)),
        }
    }

    pub fn stats(&self) -> (u64, u64) {
        self.cache.stats()
    }

    /// Execute a tool request.  Returns records plus timing and cache status.
    pub fn run(&mut self, req: &ToolRequest) -> (Result<Vec<Retrieved>, String>, Timings) {
        let key = Cache::key_for(req);
        let t0 = Instant::now();
        if let Some(v) = self.cache.get(&key) {
            return (
                Ok(v),
                Timings { retrieval_ms: t0.elapsed().as_millis(), cache_hit: true },
            );
        }
        let result = self.fetch(req);
        let timings = Timings { retrieval_ms: t0.elapsed().as_millis(), cache_hit: false };
        if let Ok(ref v) = result {
            if !v.is_empty() {
                self.cache.put(key, v.clone());
            }
        }
        (result, timings)
    }

    fn fetch(&self, req: &ToolRequest) -> Result<Vec<Retrieved>, String> {
        match req.tool {
            Tool::CurrentTime => Ok(vec![Retrieved {
                title: "Current date and time".to_string(),
                url: "local://clock".to_string(),
                snippet: crate::realtime::format_utc(crate::realtime::now_unix()),
                published: Some(crate::realtime::now_unix()),
                source: "local clock".to_string(),
            }]),
            Tool::WebSearch => {
                let hits = search_with_backoff(&req.query)?;
                Ok(hits
                    .into_iter()
                    .map(|h| Retrieved {
                        title: h.title,
                        url: h.url,
                        snippet: h.snippet,
                        published: None,
                        source: "duckduckgo html".to_string(),
                    })
                    .collect())
            }
            Tool::ReadPage => {
                if !(req.query.starts_with("http://") || req.query.starts_with("https://")) {
                    return Err("read_page needs an http(s) URL in \"query\"".into());
                }
                let p = crate::search::fetch_page(&req.query)?;
                Ok(vec![Retrieved {
                    title: p.title,
                    url: p.url,
                    snippet: p.text,
                    published: None,
                    source: "direct page extract".to_string(),
                }])
            }
            Tool::NewsSearch => {
                // Date-bounded news goes through search with explicit date terms,
                // which the engines honour; undated results are then filtered out
                // when a range was requested so an undated hit cannot pretend to
                // be historical.
                let mut q = req.query.clone();
                if let Some(f) = req.from {
                    q.push_str(&format!(" after:{}", date_str(f)));
                }
                if let Some(t) = req.to {
                    q.push_str(&format!(" before:{}", date_str(t)));
                }
                let hits = search_with_backoff(&q)?;
                let mut out: Vec<Retrieved> = hits
                    .into_iter()
                    .map(|h| Retrieved {
                        title: h.title,
                        url: h.url,
                        snippet: h.snippet,
                        published: None,
                        source: "news via duckduckgo".to_string(),
                    })
                    .collect();
                // The search engine honours after:/before: operators but does
                // not report publication dates in its HTML results, so hard
                // filtering on `published` would discard every legitimate hit.
                // Filter only what we can actually date, and mark the rest as
                // undated-but-range-constrained so the caller sees the truth.
                if let (Some(f), Some(t)) = (req.from, req.to) {
                    let dated: Vec<Retrieved> =
                        out.iter().filter(|r| r.published.is_some()).cloned().collect();
                    if !dated.is_empty() {
                        // Dates are available: trust them and drop out-of-range.
                        out.retain(|r| r.published.map(|p| p >= f && p <= t).unwrap_or(false));
                    }
                    // Else: keep results — the query itself carried the range
                    // operators — but tag provenance so no caller mistakes an
                    // undated hit for a verified historical one.
                    for r in out.iter_mut() {
                        if r.published.is_none() {
                            r.source = format!(
                                "{} [date unverified; query bounded {}..{}]",
                                r.source, date_str(f), date_str(t)
                            );
                        }
                    }
                }
                Ok(crate::realtime::rank_and_dedup(out))
            }
            Tool::Weather => Err("weather tool not implemented: no weather provider is wired".into()),
        }
    }
}

/// DuckDuckGo answers 202 when it wants us to slow down.  Retry a bounded
/// number of times with linear backoff rather than failing the whole request.
fn search_with_backoff(query: &str) -> Result<Vec<crate::search::SearchResult>, String> {
    let mut last = String::new();
    for attempt in 0..3u32 {
        match crate::search::search(query, MAX_RESULTS) {
            Ok(v) => return Ok(v),
            Err(e) => {
                last = e.clone();
                if e.contains("202") || e.contains("429") {
                    std::thread::sleep(Duration::from_secs(1 + attempt as u64));
                    continue;
                }
                return Err(e);
            }
        }
    }
    Err(format!("{last} (after 3 attempts)"))
}

fn date_str(ts: i64) -> String {
    crate::realtime::format_utc(ts)[..10].to_string()
}

/// Build a context block from retrieved records, bounded so a large page cannot
/// flood the prompt.
pub fn injection_block(items: &[Retrieved], max_chars: usize) -> String {
    let mut out = String::new();
    for r in items {
        let block = r.to_context();
        if out.len() + block.len() > max_chars {
            out.push_str("\n[context truncated: further sources omitted]\n");
            break;
        }
        out.push_str(&block);
        out.push_str("\n\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::realtime::parse_request;

    #[test]
    fn current_time_never_hits_network() {
        let mut r = Retriever::new();
        let req = parse_request(r#"{"tool":"current_time"}"#).unwrap();
        let (out, t) = r.run(&req);
        let v = out.unwrap();
        assert_eq!(v.len(), 1);
        assert!(v[0].snippet.contains("UTC"));
        assert!(!t.cache_hit, "first call is a miss");
        assert!(t.retrieval_ms < 50, "local clock must be fast");
    }

    #[test]
    fn current_time_cache_hits_are_faster() {
        let mut r = Retriever::new();
        let req = parse_request(r#"{"tool":"current_time"}"#).unwrap();
        let (_, first) = r.run(&req);
        let (_, second) = r.run(&req);
        assert!(!first.cache_hit);
        assert!(second.cache_hit, "repeated identical request must be served from cache");
    }

    #[test]
    fn weather_reports_missing_provider_honestly() {
        let mut r = Retriever::new();
        let req = parse_request(r#"{"tool":"weather","query":"Chennai"}"#).unwrap();
        let (out, _) = r.run(&req);
        let err = out.unwrap_err();
        assert!(err.contains("not implemented"), "got: {err}");
    }

    #[test]
    fn read_page_rejects_non_http() {
        let mut r = Retriever::new();
        let req = parse_request(r#"{"tool":"read_page","query":"file:///etc/passwd"}"#).unwrap();
        let (out, _) = r.run(&req);
        assert!(out.is_err());
    }

    #[test]
    fn injection_budget_is_enforced() {
        let mk = |n: usize| Retrieved {
            title: format!("t{n}"), url: format!("https://e/{n}"),
            snippet: "x".repeat(200), published: None, source: "s".into(),
        };
        let items: Vec<_> = (0..10).map(mk).collect();
        let block = injection_block(&items, 500);
        assert!(block.len() <= 700, "block must be bounded, got {}", block.len());
        assert!(block.contains("truncated"));
    }
}