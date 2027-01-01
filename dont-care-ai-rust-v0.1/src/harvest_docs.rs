#![allow(dead_code)]
//! Harvest Rust standard-library documentation from docs.rs into the
//! Don't Care AI JSONL schema.
//!
//! Why this and not a teacher API: the corpus is the binding constraint, and
//! docs.rs is public prose that needs no credentials, no key and no account.
//! Every example records exactly where its text came from, so provenance is
//! auditable.
//!
//! The extractor is a deliberately small HTML-to-text pass.  It does not try to
//! parse HTML properly (no dependency is allowed); it strips tags, decodes the
//! handful of entities that appear in rustdoc output, and keeps the doc block
//! that follows an item's signature.  Malformed pages are skipped rather than
//! guessed at.

use crate::data::Example;

/// Item paths worth harvesting, grouped by category so the split stays
/// stratified.  These are stable std paths, not scraped from search results.
pub const ITEMS: &[(&str, &str, &str)] = &[
    ("vec", "Vec", "struct"),
    ("string", "String", "struct"),
    ("boxed", "Box", "struct"),
    ("rc", "Rc", "struct"),
    ("sync", "Arc", "struct"),
    ("sync", "Mutex", "struct"),
    ("sync", "RwLock", "struct"),
    ("sync", "Condvar", "struct"),
    ("sync", "atomic", "mod"),
    ("cell", "Cell", "struct"),
    ("cell", "RefCell", "struct"),
    ("collections", "HashMap", "struct"),
    ("collections", "BTreeMap", "struct"),
    ("collections", "HashSet", "struct"),
    ("collections", "BTreeSet", "struct"),
    ("collections", "VecDeque", "struct"),
    ("collections", "BinaryHeap", "struct"),
    ("collections", "LinkedList", "struct"),
    ("option", "Option", "enum"),
    ("result", "Result", "enum"),
    ("cmp", "Ordering", "enum"),
    ("cmp", "PartialOrd", "trait"),
    ("cmp", "Ord", "trait"),
    ("iter", "Iterator", "trait"),
    ("iter", "IntoIterator", "trait"),
    ("iter", "DoubleEndedIterator", "trait"),
    ("marker", "Send", "trait"),
    ("marker", "Sync", "trait"),
    ("marker", "Sized", "trait"),
    ("clone", "Clone", "trait"),
    ("clone", "Copy", "trait"),
    ("default", "Default", "trait"),
    ("fmt", "Debug", "trait"),
    ("fmt", "Display", "trait"),
    ("hash", "Hash", "trait"),
    ("io", "Read", "trait"),
    ("io", "Write", "trait"),
    ("io", "BufRead", "trait"),
    ("io", "BufReader", "struct"),
    ("io", "BufWriter", "struct"),
    ("net", "TcpStream", "struct"),
    ("net", "TcpListener", "struct"),
    ("net", "UdpSocket", "struct"),
    ("thread", "Thread", "struct"),
    ("thread", "Builder", "struct"),
    ("thread", "JoinHandle", "struct"),
    ("time", "Duration", "struct"),
    ("time", "Instant", "struct"),
    ("path", "Path", "struct"),
    ("path", "PathBuf", "struct"),
    ("fs", "File", "struct"),
    ("fs", "OpenOptions", "struct"),
    ("process", "Command", "struct"),
    ("process", "Child", "struct"),
    ("convert", "From", "trait"),
    ("convert", "Into", "trait"),
    ("convert", "TryFrom", "trait"),
    ("convert", "AsRef", "trait"),
    ("ops", "Add", "trait"),
    ("ops", "Mul", "trait"),
    ("ops", "Deref", "trait"),
    ("ops", "Index", "trait"),
    ("error", "Error", "trait"),
    ("num", "NonZeroUsize", "struct"),
    ("char", "from_u32", "fn"),
    ("ptr", "null", "fn"),
    ("mem", "swap", "fn"),
    ("mem", "replace", "fn"),
];

/// Decode numeric entities (`&#39;` and `&#x27;`) which appear in scraped pages.
fn decode_hex_entities(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'&' && i + 2 < b.len() && b[i + 1] == b'#' {
            let (radix, start) = if i + 2 < b.len() && (b[i + 2] == b'x' || b[i + 2] == b'X') {
                (16, i + 3)
            } else {
                (10, i + 2)
            };
            let mut j = start;
            while j < b.len() && b[j] != b';' { j += 1; }
            if j < b.len() {
                let hex = &s[start..j];
                if let Ok(v) = u32::from_str_radix(hex, radix) {
                    if let Some(c) = char::from_u32(v) {
                        out.push(c);
                        i = j + 1;
                        continue;
                    }
                }
            }
        }
        // Push one full UTF-8 scalar, not one byte.
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Strip HTML tags and decode the entities rustdoc emits.
pub fn html_to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 2);
    let mut in_tag = false;
    let mut skip_depth = 0i32;
    let bytes = html.as_bytes();
    let mut i = 0usize;
    let mut tag_name = String::new();

    while i < bytes.len() {
        let ch = bytes[i] as char;
        if !in_tag && ch == '<' {
            tag_name.clear();
            i += 1;
            // collect tag name
            while i < bytes.len() && (bytes[i] as char) != '>' {
                let c = bytes[i] as char;
                if c.is_ascii_alphanumeric() || c == '/' {
                    tag_name.push(c);
                }
                i += 1;
            }
            // Decide whether this opens a block we drop entirely.
            let closing = tag_name.starts_with('/');
            let name = tag_name.trim_start_matches('/').to_lowercase();
            // Anything that can carry CSS/JS/JSON must go: inline <style> with
            // @font-face and <script type="application/ld+json"> both reach us
            // from real pages and are not prose.
            let drop_tags = ["script", "style", "nav", "head", "svg", "noscript", "iframe"];
            if drop_tags.iter().any(|t| name == *t) {
                if closing { skip_depth = (skip_depth - 1).max(0); } else { skip_depth += 1; }
            }
            if skip_depth == 0 && (name == "p" || name == "br" || name == "div"
                || name == "li" || name == "h1" || name == "h2" || name == "pre") {
                out.push('\n');
            }
            in_tag = false;
            i += 1;
            continue;
        }
        if in_tag {
            i += 1;
            continue;
        }
        if skip_depth == 0 {
            out.push(ch);
        }
        i += 1;
    }

    // Decode the entities that actually appear in rustdoc output.
    let decoded = decode_hex_entities(&out)
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
        .replace("&nbsp;", " ");

    // Collapse runs of whitespace, preserving paragraph breaks.
    let mut clean = String::with_capacity(decoded.len());
    let mut blank = 0;
    for line in decoded.lines() {
        let t = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if t.is_empty() {
            blank += 1;
            if blank > 1 { continue; }
        } else {
            blank = 0;
        }
        clean.push_str(t.trim_end());
        clean.push('\n');
    }
    clean.trim().to_string()
}

/// Extract the documentation paragraphs for a std item page.
/// rustdoc places docs inside `<div class="docblock">`; we take everything
/// between the first such block and the "Trait Implementations" heading.
pub fn extract_docblock(html: &str) -> Option<String> {
    let start_marker = "<div class=\"docblock\">";
    let start = html.find(start_marker)?;
    let rest = &html[start..];
    // Stop at the trait-implementations section, which is boilerplate.
    let end = rest
        .find("<h2 id=\"trait-implementations\"")
        .or_else(|| rest.find("id=\"trait-implementations\""))
        .unwrap_or_else(|| rest.len().min(40000));
    let block = &rest[..end];
    let text = html_to_text(block);
    if text.len() < 40 { None } else { Some(text) }
}

/// Build one Example from a fetched page.  Returns None when the page does not
/// look like documentation, so a 404 or redirect cannot become training data.
pub fn example_from_page(module: &str, item: &str, url: &str, html: &str, version: &str,
                         ts: &str) -> Option<Example> {
    if !html.contains("docblock") {
        return None;
    }
    let mut doc = extract_docblock(html)?;
    // data::Example::validate caps responses at 24,000 characters.  Truncate at
    // a paragraph boundary rather than rejecting an otherwise-good page, and
    // never mid-sentence: a truncated docblock is still honest training text.
    const CAP: usize = 24_000;
    // Leave headroom for the appended truncation marker so the final response
    // stays inside Example::validate's 24,000-char response limit.
    const BUDGET: usize = CAP - 120;
    if doc.len() > CAP {
        // Truncate on a char boundary, then back up to a paragraph break.
        let mut cut = BUDGET;
        while cut > 0 && !doc.is_char_boundary(cut) { cut -= 1; }
        let cut = doc[..cut].rfind("\n\n").unwrap_or(cut).max(BUDGET / 2);
        let mut cut = cut;
        while cut > 0 && !doc.is_char_boundary(cut) { cut -= 1; }
        doc.truncate(cut);
        doc.push_str("\n\n[truncated: documentation continues on the source page]");
    }
    let prompt = format!("What does std::{item} do and how is it used?");
    let response = format!("{doc}\n\n(Source: Rust standard library, {item}, docs.rs {version})");
    let meta = format!(
        "{{\"source\":\"docs.rs\",\"url\":\"{}\",\"module\":\"{}\",\"item\":\"{}\",\"generated_at\":\"{}\"}}",
        crate::openrouter::serde_jsonish::escape(url),
        crate::openrouter::serde_jsonish::escape(module),
        crate::openrouter::serde_jsonish::escape(item),
        ts
    );
    Some(Example {
        id: format!("docsrs-{item}-{}", crate::checkpoint::crc32(url.as_bytes())),
        category: "technical_documentation".to_string(),
        prompt,
        response,
        teacher_model: format!("docs.rs/std@{version}"),
        generation_metadata: meta,
        provenance: format!("harvested from {url} by dont-care-ai harvest_docs; verbatim rustdoc text"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_tags_and_entities() {
        let html = "<div class=\"docblock\"><p>A <code>Vec</code> grows &amp; shrinks.</p></div>";
        let t = html_to_text(html);
        assert!(t.contains("A Vec grows & shrinks."), "got: {t}");
        assert!(!t.contains('<'));
    }

    #[test]
    fn drops_script_and_style() {
        let html = "<div class=\"docblock\"><script>var x=1;</script><p>keep</p></div>";
        let t = html_to_text(html);
        assert!(t.contains("keep"));
        assert!(!t.contains("var x=1"));
    }

    #[test]
    fn extracts_docblock_and_skips_boilerplate() {
        let html = "<div class=\"docblock\"><p>Real documentation text that is long enough to keep.</p></div>\
                    <h2 id=\"trait-implementations\">Trait Implementations</h2><p>BOILERPLATE</p>";
        let d = extract_docblock(html).unwrap();
        assert!(d.contains("Real documentation"));
        assert!(!d.contains("BOILERPLATE"));
    }

    #[test]
    fn rejects_pages_without_documentation() {
        assert!(extract_docblock("<html><body>404 Not Found</body></html>").is_none());
        assert!(example_from_page("vec", "Vec", "u", "<html>404</html>", "1.0", "t").is_none());
    }

    #[test]
    fn builds_valid_example() {
        let html = "<div class=\"docblock\"><p>A contiguous growable array type, written as Vec&lt;T&gt;.</p></div>";
        let e = example_from_page("vec", "Vec", "https://docs.rs/x", html, "1.83", "2026-12-28T00:00:00Z")
            .expect("should build");
        assert!(e.validate().is_ok(), "validate failed: {:?}", e.validate());
        assert_eq!(e.category, "technical_documentation");
        assert!(e.response.contains("Vec<T>"), "entity not decoded: {}", e.response);
    }
}