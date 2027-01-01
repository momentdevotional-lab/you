//! Research pipeline: decide whether to search, query every free source,
//! fetch and extract pages, drop duplicates, rank, and return cited evidence.
//!
//! Failure policy: a failing source, blocked page or unreadable page is recorded
//! in the report and skipped. Nothing is invented. When a page cannot be read but
//! the source supplied a real abstract or snippet, that is kept and labelled as a
//! snippet, not as full text.

use std::collections::{HashMap, HashSet};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use url::Url;

use super::extract::{extract, Extracted};
use super::fetch::Fetcher;
use super::safety::validate_url;
use super::sources::{Candidate, Source};

#[derive(Debug, Clone)]
pub struct Config {
    /// Results requested from each source.
    pub per_source: usize,
    /// Maximum evidence items returned.
    pub max_pages: usize,
    /// Minimum readable characters for a page to count as full text.
    pub min_chars: usize,
    /// Maximum candidate URLs to attempt.
    pub max_attempts: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self { per_source: 5, max_pages: 4, min_chars: 300, max_attempts: 12 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    /// Text extracted from the fetched page.
    FullText,
    /// Abstract or snippet supplied by the source, because the page was unavailable.
    Snippet,
}

#[derive(Debug, Clone)]
pub struct Evidence {
    pub title: String,
    pub url: String,
    pub source: String,
    pub published: Option<String>,
    pub excerpt: String,
    pub score: f32,
    pub basis: Basis,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Skip {
    pub url: String,
    pub reason: String,
}

#[derive(Debug, Clone, Default)]
pub struct Report {
    pub query: String,
    pub sources_ok: Vec<(String, usize)>,
    pub sources_failed: Vec<(String, String)>,
    pub candidates: usize,
    pub evidence: Vec<Evidence>,
    pub skipped: Vec<Skip>,
}

const STOP: &[&str] = &[
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "how", "what", "when",
    "where", "which", "who", "why", "with", "this", "that", "from", "about", "into", "its", "has",
    "have", "was", "were", "will", "does", "did", "tell", "me", "please", "explain", "give",
];

/// Lower-case alphanumeric tokens, without short words and stop words.
pub fn query_terms(query: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for t in tokens(query) {
        if t.len() >= 3 && !STOP.contains(&t.as_str()) && !out.contains(&t) {
            out.push(t);
        }
    }
    out
}

fn tokens(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_lowercase())
        .collect()
}

/// Does this question need current or external information?
pub fn needs_research(question: &str) -> bool {
    let q = format!(" {} ", question.to_lowercase());
    const CUES: &[&str] = &[
        " latest ", " current ", " currently ", " today ", " tonight ", " right now ", " now ",
        " recent ", " recently ", " news ", " this year ", " this week ", " this month ",
        " yesterday ", " price ", " prices ", " released ", " release date ", " version ",
        " who is the ", " who won ", " score ", " weather ", " trending ", " live ", " 2026 ",
        " 2027 ", " president ", " ceo ", " stock ", " exchange rate ",
    ];
    CUES.iter().any(|c| q.contains(c))
}

/// Count hits of each term in a token list.
fn term_counts(toks: &[String], terms: &[String]) -> Vec<usize> {
    let mut m: HashMap<&str, usize> = HashMap::new();
    for t in toks {
        *m.entry(t.as_str()).or_insert(0) += 1;
    }
    terms.iter().map(|t| m.get(t.as_str()).copied().unwrap_or(0)).collect()
}

/// Relevance in 0..=1: query-term frequency in the body, with title hits weighted up.
pub fn score_text(terms: &[String], title: &str, text: &str) -> f32 {
    if terms.is_empty() {
        return 0.0;
    }
    let body = term_counts(&tokens(text), terms);
    let head = term_counts(&tokens(title), terms);
    let mut got = 0.0f32;
    for i in 0..terms.len() {
        got += body[i].min(8) as f32 + 3.0 * head[i].min(2) as f32;
    }
    let max = terms.len() as f32 * (8.0 + 6.0);
    (got / max).min(1.0)
}

/// Best paragraph (most query-term hits), trimmed to `max_chars` at a word boundary.
pub fn excerpt_for(terms: &[String], text: &str, max_chars: usize) -> String {
    let paras: Vec<&str> = text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()).collect();
    if paras.is_empty() {
        return String::new();
    }
    let mut best = 0usize;
    let mut best_hits = 0usize;
    for (i, p) in paras.iter().enumerate() {
        let hits: usize = term_counts(&tokens(p), terms).iter().sum();
        if hits > best_hits {
            best_hits = hits;
            best = i;
        }
    }
    let mut out = paras[best].to_string();
    if out.chars().count() < 200 && best + 1 < paras.len() {
        out.push_str("\n\n");
        out.push_str(paras[best + 1]);
    }
    trim_words(&out, max_chars)
}

fn trim_words(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let cut: String = s.chars().take(max_chars).collect();
    match cut.rfind(char::is_whitespace) {
        Some(i) if i > max_chars / 2 => format!("{}...", cut[..i].trim_end()),
        _ => format!("{cut}..."),
    }
}

/// Stable hash of normalised page text, used to drop duplicate documents.
pub fn content_hash(text: &str) -> u64 {
    let norm: String = text
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(4000)
        .collect();
    let mut h = DefaultHasher::new();
    norm.hash(&mut h);
    h.finish()
}

/// Remove candidates that point at the same normalised URL, keeping the first.
pub fn dedupe_urls(cands: Vec<Candidate>) -> Vec<Candidate> {
    let mut seen = HashSet::new();
    cands
        .into_iter()
        .filter(|c| seen.insert(crate::realtime::normalise_url(&c.url)))
        .collect()
}

/// Round-robin across sources so one source cannot crowd out the others.
fn interleave(per_source: Vec<Vec<Candidate>>) -> Vec<Candidate> {
    let mut out = Vec::new();
    let mut iters: Vec<std::vec::IntoIter<Candidate>> = per_source.into_iter().map(Vec::into_iter).collect();
    loop {
        let mut any = false;
        for it in iters.iter_mut() {
            if let Some(c) = it.next() {
                out.push(c);
                any = true;
            }
        }
        if !any {
            break;
        }
    }
    out
}

/// Query every source. Returns candidates plus per-source success and failure records.
pub fn collect(
    sources: &[Box<dyn Source>],
    f: &Fetcher,
    query: &str,
    per_source: usize,
) -> (Vec<Candidate>, Vec<(String, usize)>, Vec<(String, String)>) {
    let mut ok = Vec::new();
    let mut failed = Vec::new();
    let mut lists = Vec::new();
    for s in sources {
        match s.search(f, query, per_source) {
            Ok(v) if !v.is_empty() => {
                ok.push((s.name().to_string(), v.len()));
                lists.push(v);
            }
            Ok(_) => failed.push((s.name().to_string(), "no results".to_string())),
            Err(e) => failed.push((s.name().to_string(), e)),
        }
    }
    (interleave(lists), ok, failed)
}

/// Fetch and extract one candidate. Returns the extraction and the URL actually read.
fn read_candidate(f: &Fetcher, c: &Candidate) -> Result<(String, Extracted), String> {
    let url = validate_url(&c.url)?;
    if !f.robots_allowed(&url) {
        return Err("robots.txt disallows this page".into());
    }
    let page = f.get(url.as_str())?;
    if page.status != 200 {
        return Err(format!("http {}", page.status));
    }
    let ct = page.content_type.to_ascii_lowercase();
    if !(ct.contains("html") || ct.contains("xml") || ct.contains("text/plain")) {
        return Err(format!("not a readable page ({ct})"));
    }
    let base = Url::parse(&page.final_url).map_err(|e| format!("final url: {e}"))?;
    let html = String::from_utf8_lossy(&page.body).into_owned();
    Ok((page.final_url, extract(&html, &base)))
}

/// Run the whole pipeline for one query.
pub fn research(query: &str, sources: &[Box<dyn Source>], f: &Fetcher, cfg: &Config) -> Report {
    let (cands, ok, failed) = collect(sources, f, query, cfg.per_source);
    let cands = dedupe_urls(cands);
    let mut report = Report {
        query: query.to_string(),
        sources_ok: ok,
        sources_failed: failed,
        candidates: cands.len(),
        ..Default::default()
    };
    let terms = query_terms(query);
    let mut hashes: HashSet<u64> = HashSet::new();

    for c in cands.iter().take(cfg.max_attempts) {
        if report.evidence.len() >= cfg.max_pages {
            break;
        }
        match read_candidate(f, c) {
            Ok((final_url, ex)) if ex.text.chars().count() >= cfg.min_chars => {
                if !hashes.insert(content_hash(&ex.text)) {
                    report.skipped.push(Skip { url: c.url.clone(), reason: "duplicate content".into() });
                    continue;
                }
                let title = if ex.title.is_empty() { c.title.clone() } else { ex.title.clone() };
                report.evidence.push(Evidence {
                    score: score_text(&terms, &title, &ex.text),
                    excerpt: excerpt_for(&terms, &ex.text, 700),
                    title,
                    url: final_url,
                    source: c.source.clone(),
                    published: ex.published.or_else(|| c.published.clone()),
                    basis: Basis::FullText,
                });
            }
            Ok(_) => {
                report.skipped.push(Skip { url: c.url.clone(), reason: "too little readable text".into() });
                snippet_fallback(&mut report, &terms, c);
            }
            Err(reason) => {
                report.skipped.push(Skip { url: c.url.clone(), reason });
                snippet_fallback(&mut report, &terms, c);
            }
        }
    }

    report.evidence.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then((a.basis == Basis::Snippet).cmp(&(b.basis == Basis::Snippet)))
    });
    report.evidence.truncate(cfg.max_pages);
    report
}

/// Keep a source's own abstract when the page itself could not be read.
fn snippet_fallback(report: &mut Report, terms: &[String], c: &Candidate) {
    if c.snippet.chars().count() < 80 {
        return;
    }
    if report.evidence.iter().any(|e| e.url == c.url) {
        return;
    }
    report.evidence.push(Evidence {
        title: c.title.clone(),
        url: c.url.clone(),
        source: c.source.clone(),
        published: c.published.clone(),
        excerpt: trim_words(&c.snippet, 700),
        score: score_text(terms, &c.title, &c.snippet),
        basis: Basis::Snippet,
    });
}

/// Fetch one page directly (for `research --url`).
pub fn read_url(f: &Fetcher, raw: &str) -> Result<(String, Extracted), String> {
    read_candidate(
        f,
        &Candidate { title: String::new(), url: raw.to_string(), snippet: String::new(), published: None, source: "direct".into() },
    )
}

/// Render a report as a context block for the model, with citations.
pub fn to_context(report: &Report) -> String {
    let mut s = String::new();
    if report.evidence.is_empty() {
        s.push_str("No usable sources were found for this question.\n");
    }
    for (i, e) in report.evidence.iter().enumerate() {
        let date = e.published.clone().unwrap_or_else(|| "undated".into());
        let basis = match e.basis {
            Basis::FullText => "page text",
            Basis::Snippet => "source abstract only",
        };
        s.push_str(&format!("[{}] {} ({}; {}; {})\n{}\n\n", i + 1, e.title, e.url, date, basis, e.excerpt));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::webresearch::sources::Candidate;

    struct Fake {
        name: &'static str,
        result: Result<Vec<Candidate>, String>,
    }
    impl Source for Fake {
        fn name(&self) -> &'static str { self.name }
        fn search(&self, _f: &Fetcher, _q: &str, _l: usize) -> Result<Vec<Candidate>, String> {
            self.result.clone()
        }
    }

    fn cand(src: &str, url: &str, title: &str) -> Candidate {
        Candidate { title: title.into(), url: url.into(), snippet: String::new(), published: None, source: src.into() }
    }

    #[test]
    fn a_failing_source_does_not_stop_the_others() {
        let f = Fetcher::new().unwrap();
        let sources: Vec<Box<dyn Source>> = vec![
            Box::new(Fake { name: "broken", result: Err("http 503".into()) }),
            Box::new(Fake { name: "good", result: Ok(vec![cand("good", "https://example.com/a", "A")]) }),
            Box::new(Fake { name: "empty", result: Ok(vec![]) }),
        ];
        let (cands, ok, failed) = collect(&sources, &f, "q", 5);
        assert_eq!(cands.len(), 1);
        assert_eq!(ok, vec![("good".to_string(), 1)]);
        assert!(failed.contains(&("broken".to_string(), "http 503".to_string())));
        assert!(failed.contains(&("empty".to_string(), "no results".to_string())));
    }

    #[test]
    fn sources_are_interleaved_not_concatenated() {
        let f = Fetcher::new().unwrap();
        let sources: Vec<Box<dyn Source>> = vec![
            Box::new(Fake { name: "a", result: Ok(vec![cand("a", "https://a.example/1", "1"), cand("a", "https://a.example/2", "2")]) }),
            Box::new(Fake { name: "b", result: Ok(vec![cand("b", "https://b.example/1", "1")]) }),
        ];
        let (cands, _, _) = collect(&sources, &f, "q", 5);
        let order: Vec<&str> = cands.iter().map(|c| c.source.as_str()).collect();
        assert_eq!(order, vec!["a", "b", "a"]);
    }

    #[test]
    fn duplicate_urls_are_removed_after_normalisation() {
        let v = vec![
            cand("x", "https://Example.com/Page/", "one"),
            cand("y", "https://example.com/page", "two"),
            cand("z", "https://example.com/other", "three"),
        ];
        let d = dedupe_urls(v);
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].title, "one");
    }

    #[test]
    fn duplicate_content_hashes_match_despite_whitespace_and_case() {
        assert_eq!(content_hash("Hello   World\n\nagain"), content_hash("hello world again"));
        assert_ne!(content_hash("hello world"), content_hash("hello there"));
    }

    #[test]
    fn scoring_prefers_pages_that_mention_the_terms() {
        let terms = query_terms("rust async runtime");
        let relevant = score_text(&terms, "Async runtimes in Rust", "A runtime for async tasks in rust. Rust async runtime details.");
        let irrelevant = score_text(&terms, "Gardening", "Tomatoes need sun and water every day.");
        assert!(relevant > irrelevant);
        assert!(relevant <= 1.0 && irrelevant >= 0.0);
    }

    #[test]
    fn excerpt_picks_the_paragraph_with_the_terms() {
        let terms = query_terms("sitemap discovery");
        let text = "Intro about nothing much at all here.\n\nSitemap discovery reads the sitemap file and lists every URL it finds.\n\nFooter about contact.";
        let e = excerpt_for(&terms, text, 700);
        assert!(e.starts_with("Sitemap discovery"));
    }

    #[test]
    fn excerpt_is_trimmed_to_limit() {
        let terms = query_terms("word");
        let text = "word ".repeat(400);
        let e = excerpt_for(&terms, &text, 100);
        assert!(e.chars().count() <= 103);
        assert!(e.ends_with("..."));
    }

    #[test]
    fn needs_research_detects_current_information_questions() {
        assert!(needs_research("What is the latest stable Rust version?"));
        assert!(needs_research("who is the current CEO of Microsoft"));
        assert!(needs_research("news about chip exports today"));
        assert!(!needs_research("Explain how a hash map works."));
        assert!(!needs_research("Write a function that reverses a string."));
    }

    #[test]
    fn blocked_urls_are_recorded_as_skips_not_fetched() {
        let f = Fetcher::new().unwrap();
        let sources: Vec<Box<dyn Source>> = vec![Box::new(Fake {
            name: "s",
            result: Ok(vec![cand("s", "http://169.254.169.254/latest/meta-data", "metadata")]),
        })];
        let cfg = Config { per_source: 5, max_pages: 4, min_chars: 300, max_attempts: 5 };
        let r = research("metadata", &sources, &f, &cfg);
        assert!(r.evidence.is_empty());
        assert_eq!(r.skipped.len(), 1);
        assert!(r.skipped[0].reason.contains("not public"));
    }

    #[test]
    fn context_block_cites_urls_and_dates() {
        let r = Report {
            query: "q".into(),
            evidence: vec![Evidence {
                title: "T".into(),
                url: "https://example.com/t".into(),
                source: "s".into(),
                published: Some("2026-02-01".into()),
                excerpt: "Body.".into(),
                score: 0.5,
                basis: Basis::FullText,
            }],
            ..Default::default()
        };
        let c = to_context(&r);
        assert!(c.contains("[1] T (https://example.com/t; 2026-02-01; page text)"));
    }
}

/// Live checks against real public sites. Skipped by default; run with:
/// `cargo test live_ -- --ignored --nocapture`
#[cfg(test)]
mod live {
    use super::*;

    #[test]
    #[ignore]
    fn live_fetch_public_wikipedia_page() {
        let f = Fetcher::new().unwrap();
        let (final_url, ex) = read_url(&f, "https://en.wikipedia.org/wiki/Rust_(programming_language)")
            .expect("public page should be readable");
        println!("final url: {final_url}");
        println!("title: {}", ex.title);
        println!("published: {:?}", ex.published);
        println!("canonical: {:?}", ex.canonical);
        println!("chars: {} links: {}", ex.text.chars().count(), ex.links.len());
        println!("--- excerpt ---\n{}", excerpt_for(&query_terms("rust programming language"), &ex.text, 600));
        assert!(ex.title.to_lowercase().contains("rust"));
        assert!(ex.text.chars().count() > 2000);
    }

    #[test]
    #[ignore]
    fn live_research_across_sources() {
        let f = Fetcher::new().unwrap();
        let sources = crate::webresearch::default_sources();
        let report = research("Rust programming language", &sources, &f, &Config::default());
        println!("{}", "=".repeat(60));
        for (n, c) in &report.sources_ok { println!("ok:     {n} ({c} candidates)"); }
        for (n, why) in &report.sources_failed { println!("failed: {n}: {why}"); }
        println!("candidates after dedupe: {}", report.candidates);
        for s in &report.skipped { println!("skipped: {} ({})", s.url, s.reason); }
        println!("{}", to_context(&report));
        assert!(!report.sources_ok.is_empty(), "at least one public source must answer");
        assert!(!report.evidence.is_empty(), "at least one usable source must be returned");
    }
}
