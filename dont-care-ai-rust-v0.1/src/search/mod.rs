#![allow(dead_code)]
//! Web search, page retrieval and evidence extraction.
//!
//! Model weights do not provide internet access. This module is the separate
//! Rust tool layer that does; the model can select it and use its output.
//!
//! No API keys are required: search goes through DuckDuckGo's HTML endpoint,
//! which needs no account and serves public results.  Every request sets a
//! descriptive User-Agent and a bounded timeout, and the tool refuses to follow
//! redirects to non-HTTP schemes.
//!
//! Safety: `fetch_page` returns extracted text only.  It never executes
//! anything a page contains, and it caps both bytes downloaded and characters
//! returned so a malicious or enormous page cannot exhaust memory.

/// One search hit, with the URL it came from so answers can be cited.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// Text retrieved from a page, plus provenance for citation.
#[derive(Debug, Clone)]
pub struct PageText {
    pub url: String,
    pub title: String,
    pub text: String,
    pub truncated: bool,
}

pub const MAX_PAGE_BYTES: usize = 2_000_000;
pub const MAX_PAGE_CHARS: usize = 40_000;

fn curl_agent() -> &'static str {
    "dont-care-ai/0.1 (offline-training-research-tool)"
}

/// Run curl and return (body, http_status).  Never follows to non-http(s):
/// curl's default already restricts to http/https/https-all-proxy.
fn curl_get(url: &str, max_time: u32) -> Result<(String, u16), String> {
    let out = std::process::Command::new("curl")
        .arg("-sSL")
        .arg("--max-time").arg(max_time.to_string())
        .arg("--max-filesize").arg(MAX_PAGE_BYTES.to_string())
        .arg("-A").arg(curl_agent())
        .arg("-w").arg("\n%{http_code}")
        .arg(url)
        .output()
        .map_err(|e| format!("curl spawn: {e}"))?;
    if !out.status.success() {
        return Err(format!("curl failed for {url}"));
    }
    // Pages are almost always UTF-8; from_utf8_lossy on the raw bytes avoids
    // the double-decoding that turns ’ into â€™ when bytes are reinterpreted.
    let raw = String::from_utf8_lossy(&out.stdout).to_string();
    let (body, status) = match raw.rfind('\n') {
        Some(i) => (raw[..i].to_string(), raw[i + 1..].trim().to_string()),
        None => (raw.clone(), "000".to_string()),
    };
    let code: u16 = status.parse().unwrap_or(0);
    Ok((body, code))
}

/// Strip HTML to plain text.  Reuses the harvester's extractor semantics:
/// script/style/nav/head/svg are dropped entirely, block tags become breaks.
pub fn html_to_text(html: &str) -> String {
    crate::harvest_docs::html_to_text(html)
}

/// Pull results out of DuckDuckGo's HTML endpoint.
///
/// The markup is `<a class="result__a" href="...">title</a>` followed by
/// `<a class="result__snippet" ...>snippet</a>`.  DuckDuckGo wraps destinations
/// in a redirect (`/l/?uddg=<percent-encoded>`), which is decoded here so
/// citations point at the real source rather than the redirector.
pub fn parse_ddg(html: &str) -> Vec<SearchResult> {
    let mut out = Vec::new();
    let mut rest = html;
    while let Some(i) = rest.find("result__a") {
        let tail = &rest[i..];
        let href = match tail.find("href=\"") {
            Some(h) => {
                let s = &tail[h + 6..];
                match s.find('"') {
                    Some(e) => s[..e].to_string(),
                    None => break,
                }
            }
            None => break,
        };
        let title = {
            let s = tail.find('>').map(|t| &tail[t + 1..]).unwrap_or("");
            let end = s.find("</a>").unwrap_or(0);
            html_to_text(&s[..end])
        };
        // Snippet follows in the same block.
        let snippet = match tail.find("result__snippet") {
            Some(sp) => {
                let s = &tail[sp..];
                let s = s.find('>').map(|t| &s[t + 1..]).unwrap_or("");
                let end = s.find("</a>").or_else(|| s.find("</div>")).unwrap_or(0);
                html_to_text(&s[..end])
            }
            None => String::new(),
        };
        let url = unwrap_ddg_redirect(&href);
        if !title.trim().is_empty() && url.starts_with("http") {
            out.push(SearchResult { title, url, snippet });
        }
        // Advance past this result to avoid an infinite loop on repeated hits.
        let advance = tail.find("result__a").map(|_| 1).unwrap_or(tail.len());
        rest = &tail[advance.max(1)..];
        if out.len() >= 20 {
            break;
        }
    }
    out
}

/// Decode DuckDuckGo's `/l/?uddg=<pct-encoded>` wrapper.
pub fn unwrap_ddg_redirect(href: &str) -> String {
    let target = match href.find("uddg=") {
        Some(i) => &href[i + 5..],
        None => return href.to_string(),
    };
    let end = target.find('&').unwrap_or(target.len());
    percent_decode(&target[..end])
}

pub fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hex = std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("");
            if let Ok(v) = u8::from_str_radix(hex, 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

/// Search the web.  Returns up to `limit` results, or an error explaining why.
pub fn search(query: &str, limit: usize) -> Result<Vec<SearchResult>, String> {
    let q = percent_encode(query);
    let url = format!("https://html.duckduckgo.com/html/?q={q}");
    let (body, code) = curl_get(&url, 20)?;
    if code != 200 {
        return Err(format!("search http {code}"));
    }
    let mut r = parse_ddg(&body);
    r.truncate(limit);
    if r.is_empty() {
        return Err("no results parsed (endpoint may have changed markup)".to_string());
    }
    Ok(r)
}

pub fn percent_encode(s: &str) -> String {
    let mut o = String::with_capacity(s.len() * 3);
    for b in s.bytes() {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => o.push(b as char),
            b' ' => o.push('+'),
            _ => o.push_str(&format!("%{b:02X}")),
        }
    }
    o
}

/// Fetch a page and return its readable text, never its raw HTML.
pub fn fetch_page(url: &str) -> Result<PageText, String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err(format!("refusing non-http url: {url}"));
    }
    let (body, code) = curl_get(url, 30)?;
    if code != 200 {
        return Err(format!("http {code} for {url}"));
    }
    let title = {
        let lower = body.to_lowercase();
        match (lower.find("<title>"), lower.find("</title>")) {
            (Some(a), Some(b)) if b > a => html_to_text(&body[a + 7..b]),
            _ => String::new(),
        }
    };
    // mdBook/Sphinx and many blogs emit a markdown-help/nav block before the
    // real content.  Prefer the main article region when one is marked up.
    let mut text = {
        let lower = body.to_lowercase();
        let region = ["<main", "<article", "id=\"content\"", "class=\"markdown-body\""]
            .iter()
            .filter_map(|m| lower.find(m))
            .min();
        match region {
            // Cut at the matching close so trailing nav/footer does not flood
            // the text, but keep everything inside the article.
            Some(i) => {
                let rest = &body[i..];
                let end = ["</main>", "</article>"].iter()
                    .filter_map(|c| rest.find(c))
                    .max()
                    .unwrap_or(rest.len());
                html_to_text(&rest[..end])
            }
            None => html_to_text(&body),
        }
    };
    let truncated = text.len() > MAX_PAGE_CHARS;
    if truncated {
        let mut cut = MAX_PAGE_CHARS;
        while cut > 0 && !text.is_char_boundary(cut) { cut -= 1; }
        text.truncate(cut);
        text.push_str("\n[truncated]");
    }
    if text.trim().len() < 20 {
        return Err(format!("no readable text extracted from {url}"));
    }
    Ok(PageText { url: url.to_string(), title, text, truncated })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_decoding_round_trip() {
        assert_eq!(percent_decode("a%20b%2Fc"), "a b/c");
        assert_eq!(percent_encode("a b/c"), "a+b%2Fc");
    }

    #[test]
    fn unwraps_ddg_redirect() {
        let href = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fdoc.rust-lang.org%2Fstd%2F&rut=x";
        assert_eq!(unwrap_ddg_redirect(href), "https://doc.rust-lang.org/std/");
        // A plain URL passes through untouched.
        assert_eq!(unwrap_ddg_redirect("https://example.com"), "https://example.com");
    }

    #[test]
    fn parses_results() {
        let html = r##"
        <div class="result">
          <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdoc.rust-lang.org%2F">Rust std docs</a>
          <a class="result__snippet" href="#">The Rust standard library reference.</a>
        </div>"##;
        let r = parse_ddg(html);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].url, "https://doc.rust-lang.org/");
        assert!(r[0].title.contains("Rust std docs"));
        assert!(r[0].snippet.contains("standard library"));
    }

    #[test]
    fn strips_script_from_pages() {
        let t = html_to_text("<script>evil()</script><p>visible text here</p>");
        assert!(t.contains("visible text"));
        assert!(!t.contains("evil"));
    }

    #[test]
    fn refuses_non_http_urls() {
        assert!(fetch_page("file:///etc/passwd").is_err());
        assert!(fetch_page("javascript:alert(1)").is_err());
    }
}