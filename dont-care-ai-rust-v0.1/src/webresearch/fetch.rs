//! HTTP fetching: reqwest with timeouts, a size cap, validated redirects and
//! robots.txt checks. Nothing downloaded is ever executed.

use std::collections::HashMap;
use std::io::Read;
use std::sync::Mutex;
use std::time::Duration;

use reqwest::blocking::Client;
use reqwest::header::{ACCEPT, CONTENT_TYPE};
use reqwest::redirect::Policy;
use url::Url;

use super::robots::{parse_robots, RobotRules};
use super::safety::validate_url;

pub const USER_AGENT: &str =
    "dont-care-ai/0.1 (research tool; +https://github.com/momentdevotional-lab/prototype)";
pub const AGENT_TOKEN: &str = "dont-care-ai";
pub const MAX_REDIRECTS: usize = 5;

#[derive(Debug, Clone)]
pub struct Fetched {
    pub status: u16,
    pub final_url: String,
    pub content_type: String,
    pub body: Vec<u8>,
}

pub struct Fetcher {
    client: Client,
    pub max_bytes: usize,
    robots: Mutex<HashMap<String, RobotRules>>,
}

impl Fetcher {
    pub fn new() -> Result<Self, String> {
        let client = Client::builder()
            .user_agent(USER_AGENT)
            .timeout(Duration::from_secs(15))
            .connect_timeout(Duration::from_secs(8))
            .gzip(true)
            .redirect(Policy::custom(|attempt| {
                if attempt.previous().len() >= MAX_REDIRECTS {
                    attempt.error("too many redirects")
                } else if let Err(e) = validate_url(attempt.url().as_str()) {
                    attempt.error(format!("blocked redirect: {e}"))
                } else {
                    attempt.follow()
                }
            }))
            .build()
            .map_err(|e| format!("http client: {e}"))?;
        Ok(Self {
            client,
            max_bytes: 2_000_000,
            robots: Mutex::new(HashMap::new()),
        })
    }

    /// GET a URL. The URL is validated first; the body is capped at `max_bytes`.
    pub fn get(&self, raw_url: &str) -> Result<Fetched, String> {
        let url = validate_url(raw_url)?;
        let resp = self
            .client
            .get(url)
            .header(
                ACCEPT,
                "text/html,application/xhtml+xml,application/xml,application/rss+xml,application/atom+xml,application/json;q=0.9,*/*;q=0.5",
            )
            .send()
            .map_err(|e| format!("request failed: {e}"))?;
        let status = resp.status().as_u16();
        let final_url = resp.url().to_string();
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        if let Some(len) = resp.content_length() {
            if len as usize > self.max_bytes {
                return Err(format!("response too large ({len} bytes)"));
            }
        }
        let mut body = Vec::new();
        resp.take(self.max_bytes as u64 + 1)
            .read_to_end(&mut body)
            .map_err(|e| format!("read failed: {e}"))?;
        if body.len() > self.max_bytes {
            return Err("response exceeded size limit".into());
        }
        Ok(Fetched { status, final_url, content_type, body })
    }

    /// GET and require HTTP 200, returning the body as lossy UTF-8.
    pub fn get_text(&self, raw_url: &str) -> Result<String, String> {
        let f = self.get(raw_url)?;
        if f.status != 200 {
            return Err(format!("http {}", f.status));
        }
        Ok(String::from_utf8_lossy(&f.body).into_owned())
    }

    /// Check robots.txt for this URL. Conservative: if robots.txt is unreachable
    /// or returns 401/403/5xx, everything on that host is treated as disallowed.
    /// A missing robots.txt (404/410) allows everything.
    pub fn robots_allowed(&self, url: &Url) -> bool {
        let host = match url.host_str() {
            Some(h) => h.to_string(),
            None => return false,
        };
        let key = format!("{}://{}", url.scheme(), host);
        if let Some(rules) = self.robots.lock().ok().and_then(|m| m.get(&key).cloned()) {
            return rules.allows(url.path());
        }
        let rules = match self.get(&format!("{key}/robots.txt")) {
            Err(_) => RobotRules::disallow_all(),
            Ok(f) => match f.status {
                200 => parse_robots(&String::from_utf8_lossy(&f.body), AGENT_TOKEN),
                404 | 410 => RobotRules::allow_all(),
                _ => RobotRules::disallow_all(),
            },
        };
        let allowed = rules.allows(url.path());
        if let Ok(mut m) = self.robots.lock() {
            m.insert(key, rules);
        }
        allowed
    }
}
