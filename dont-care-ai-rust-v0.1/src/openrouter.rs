#![allow(dead_code)]
//! Rust HTTP client for OpenAI-compatible teacher chat-completion APIs.
//! Credentials are read from the environment and never logged.

use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

pub const TEACHER_MODEL: &str = "nvidia/nemotron-3-ultra-550b-a55b:free";
pub const API_URL: &str = "https://openrouter.ai/api/v1/chat/completions";

#[derive(Clone, Debug)]
pub struct TeacherConfig {
    pub model: String,
    pub endpoint: String,
    pub api_key_env: Option<String>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub max_requests: usize,
    pub max_retries: u32,
    pub timeout_secs: u64,
}

impl Default for TeacherConfig {
    fn default() -> Self {
        TeacherConfig {
            model: TEACHER_MODEL.to_string(),
            endpoint: API_URL.to_string(),
            api_key_env: Some("OPENROUTER_API_KEY".to_string()),
            max_tokens: 384,
            temperature: 0.3,
            max_requests: 200,
            max_retries: 3,
            timeout_secs: 90,
        }
    }
}

impl TeacherConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.model.trim().is_empty() {
            return Err("teacher model must not be empty".into());
        }
        if !(self.endpoint.starts_with("https://") || self.endpoint.starts_with("http://"))
            || self.endpoint.bytes().any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
            || self.endpoint.contains(['?', '#'])
        {
            return Err("teacher endpoint must be an http(s) URL without whitespace, query, or fragment".into());
        }
        let authority = self.endpoint
            .split_once("://")
            .map(|(_, rest)| rest.split('/').next().unwrap_or_default())
            .unwrap_or_default();
        if authority.is_empty() || authority.contains('@') {
            return Err("teacher endpoint must have a host and must not embed credentials".into());
        }
        if self.endpoint.starts_with("http://")
            && !["localhost", "127.0.0.1", "[::1]"]
                .iter()
                .any(|host| authority == *host || authority.starts_with(&format!("{host}:")))
        {
            return Err("plain HTTP teacher endpoints are allowed only on loopback".into());
        }
        if self.max_tokens == 0 || self.max_requests == 0 {
            return Err("teacher max_tokens and max_requests must be positive".into());
        }
        if !self.temperature.is_finite() || !(0.0..=2.0).contains(&self.temperature) {
            return Err("teacher temperature must be between 0 and 2".into());
        }
        Ok(())
    }
}

pub struct TeacherClient {
    key: Option<String>,
    cfg: TeacherConfig,
    requests_made: usize,
}

pub type OpenRouterClient = TeacherClient;

impl TeacherClient {
    pub fn from_env(cfg: TeacherConfig) -> Result<Self, String> {
        cfg.validate()?;
        let key = match cfg.api_key_env.as_deref() {
            Some(name) => Some(env::var(name).map_err(|_| format!("{name} is not set"))?),
            None => None,
        };
        if cfg.endpoint == API_URL
            && !key.as_deref().is_some_and(|value| value.starts_with("sk-or-"))
        {
            return Err("OPENROUTER_API_KEY does not look like an OpenRouter key".to_string());
        }
        if key.as_deref().is_some_and(|value| {
            value.is_empty() || value.bytes().any(|b| b.is_ascii_control())
        }) {
            return Err("teacher API key contains invalid characters".into());
        }
        Ok(TeacherClient { key, cfg, requests_made: 0 })
    }

    pub fn requests_made(&self) -> usize {
        self.requests_made
    }

    /// One bounded chat completion request. Returns the assistant text only.
    /// Retries rate-limited requests with backoff; never prints the key.
    pub fn complete(&mut self, system: &str, user: &str) -> Result<String, String> {
        if self.requests_made >= self.cfg.max_requests {
            return Err("request limit reached".to_string());
        }
        let body = serde_jsonish::chat_body(&self.cfg.model, system, user,
                                            self.cfg.max_tokens, self.cfg.temperature);
        for attempt in 0..=self.cfg.max_retries {
            self.requests_made += 1;
            let auth_config = self.key.as_deref().map(write_curl_auth_config).transpose()?;
            let mut command = Command::new("curl");
            command
                .arg("-sS")
                .arg("--max-time").arg(self.cfg.timeout_secs.to_string())
                .arg("-X").arg("POST")
                .arg(&self.cfg.endpoint)
                .arg("-H").arg("Content-Type: application/json")
                .arg("--data-binary").arg("@-")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            if self.cfg.endpoint == API_URL {
                command
                    .arg("-H").arg("HTTP-Referer: https://github.com/momentdevotional-lab/prototype")
                    .arg("-H").arg("X-Title: dont-care-ai");
            }
            if let Some(config) = &auth_config {
                command.arg("--config").arg(&config.0);
            }
            let mut child = command.spawn().map_err(|e| format!("curl spawn failed: {e}"))?;
            let write_result = child.stdin.as_mut()
                .ok_or_else(|| std::io::Error::other("curl stdin unavailable"))
                .and_then(|stdin| stdin.write_all(body.as_bytes()));
            if let Err(error) = write_result {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("curl stdin failed: {error}"));
            }
            let out = child.wait_with_output()
                .map_err(|e| format!("curl wait failed: {e}"))?;
            drop(auth_config);
            let text = String::from_utf8_lossy(&out.stdout).to_string();
            if let Some(content) = serde_jsonish::extract_choice(&text) {
                return Ok(content);
            }

            if serde_jsonish::is_rate_limit(&text) {
                std::thread::sleep(Duration::from_secs(2 + 2 * attempt as u64));
                continue;
            }
            return Err(serde_jsonish::extract_error(&text));
        }
        Err("retries exhausted".to_string())
    }
}

pub(crate) struct TemporaryCurlConfig(PathBuf);

impl Drop for TemporaryCurlConfig {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

impl TemporaryCurlConfig {
    pub(crate) fn path(&self) -> &std::path::Path {
        &self.0
    }
}

static CURL_CONFIG_ID: AtomicU64 = AtomicU64::new(0);

pub(crate) fn write_curl_auth_config(key: &str) -> Result<TemporaryCurlConfig, String> {
    let escaped = key.replace('\\', "\\\\").replace('"', "\\\"");
    let contents = format!("header = \"Authorization: Bearer {escaped}\"\n");
    for _ in 0..8 {
        let id = CURL_CONFIG_ID.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!(
            "dont-care-ai-curl-{}-{id}.conf",
            std::process::id()
        ));
        match OpenOptions::new().write(true).create_new(true).mode(0o600).open(&path) {
            Ok(mut file) => {
                if let Err(error) = file.write_all(contents.as_bytes()) {
                    let _ = fs::remove_file(&path);
                    return Err(format!("write temporary curl config: {error}"));
                }
                return Ok(TemporaryCurlConfig(path));
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(format!("create temporary curl config: {error}")),
        }
    }
    Err("could not allocate a unique temporary curl config".into())
}

/// Minimal JSON construction/parsing for the chat-completions envelope.
/// Avoids any external crate dependency.
pub mod serde_jsonish {
    pub fn escape(s: &str) -> String {
        let mut o = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '"' => o.push_str("\\\""),
                '\\' => o.push_str("\\\\"),
                '\n' => o.push_str("\\n"),
                '\r' => o.push_str("\\r"),
                '\t' => o.push_str("\\t"),
                c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
                c => o.push(c),
            }
        }
        o
    }

    pub fn unescape(s: &str) -> String {
        let mut o = String::with_capacity(s.len());
        let mut it = s.chars().peekable();
        while let Some(c) = it.next() {
            if c != '\\' { o.push(c); continue; }
            match it.next() {
                Some('n') => o.push('\n'),
                Some('r') => o.push('\r'),
                Some('t') => o.push('\t'),
                Some('"') => o.push('"'),
                Some('\\') => o.push('\\'),
                Some('u') => {
                    let hex: String = it.by_ref().take(4).collect();
                    if let Ok(v) = u32::from_str_radix(&hex, 16) {
                        if let Some(ch) = char::from_u32(v) { o.push(ch); }
                    }
                }
                Some(other) => o.push(other),
                None => {}
            }
        }
        o
    }

    pub fn chat_body(model: &str, system: &str, user: &str, max_tokens: u32, temp: f32) -> String {
        format!(
            "{{\"model\":\"{}\",\"messages\":[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}}],\"max_tokens\":{},\"temperature\":{}}}",
            escape(model), escape(system), escape(user), max_tokens, temp
        )
    }

    /// Extract `choices[0].message.content` from a chat-completions response.
    pub fn extract_choice(body: &str) -> Option<String> {
        let msg = body.find("\"message\"")?;
        let tail = &body[msg..];
        let c = tail.find("\"content\"")?;
        let tail = &tail[c..];
        let colon = tail.find(':')?;
        let tail = tail[colon + 1..].trim_start();
        if !tail.starts_with('"') { return None; }
        let mut out = String::new();
        let mut esc = false;
        for ch in tail[1..].chars() {
            if esc { out.push('\\'); out.push(ch); esc = false; continue; }
            if ch == '\\' { esc = true; continue; }
            if ch == '"' { break; }
            out.push(ch);
        }
        let s = unescape(&out);
        if s.trim().is_empty() { None } else { Some(s) }
    }

    pub fn is_rate_limit(body: &str) -> bool {
        body.contains("429") || body.contains("rate_limit") || body.contains("Rate limit")
    }

    pub fn extract_error(body: &str) -> String {
        let mut msg = "Teacher API error".to_string();
        if let Some(i) = body.find("\"message\"") {
            let t = &body[i..];
            if let Some(c) = t.find(':') {
                let t = t[c + 1..].trim_start();
                if t.starts_with('"') {
                    let mut o = String::new();
                    for ch in t[1..].chars() {
                        if ch == '"' { break; }
                        o.push(ch);
                    }
                    msg = unescape(&o);
                }
            }
        }
        // Never include the request body or key in the error string.
        msg
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn teacher_config_accepts_openai_compatible_endpoints() {
        let mut cfg = TeacherConfig::default();
        cfg.endpoint = "http://127.0.0.1:8000/v1/chat/completions".into();
        cfg.api_key_env = None;
        assert!(cfg.validate().is_ok());
        cfg.endpoint = "http://teacher.example/v1/chat/completions".into();
        assert!(cfg.validate().is_err());
        cfg.endpoint = "file:///tmp/teacher".into();
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn curl_auth_config_is_private_and_removed() {
        let config = write_curl_auth_config("test-key").unwrap();
        let metadata = fs::metadata(&config.0).unwrap();
        assert_eq!(metadata.permissions().mode() & 0o777, 0o600);
        assert!(fs::read_to_string(&config.0).unwrap().contains("Bearer test-key"));
        let path = config.0.clone();
        drop(config);
        assert!(!path.exists());
    }

    #[test]
    fn json_escape_round_trip() {
        let s = "say \"hi\"\n\\ path\tend";
        assert_eq!(serde_jsonish::unescape(&serde_jsonish::escape(s)), s);
    }
    #[test]
    fn extract_choice_works() {
        let body = r#"{"id":"x","choices":[{"message":{"role":"assistant","content":"Hello \"world\"\nline2"},"finish_reason":"stop"}]}"#;
        assert_eq!(serde_jsonish::extract_choice(body).unwrap(), "Hello \"world\"\nline2");
    }
    #[test]
    fn never_exposes_key_in_error() {
        let e = serde_jsonish::extract_error(r#"{"error":{"message":"Invalid API key","code":401}}"#);
        assert_eq!(e, "Invalid API key");
        assert!(!e.contains("sk-or-"));
    }
}
