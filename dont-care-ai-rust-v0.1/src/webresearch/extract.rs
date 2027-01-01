//! Readable-content extraction from HTML: title, description, canonical URL,
//! publication date, links and main body text. Raw HTML never leaves this module.

use scraper::{ElementRef, Html, Node, Selector};
use serde_json::Value;
use url::Url;

pub const MAX_TEXT_CHARS: usize = 40_000;
const MAX_LINKS: usize = 200;

/// Elements whose subtree is never part of readable text.
const SKIP: &[&str] = &[
    "script", "style", "noscript", "template", "nav", "header", "footer", "aside", "form",
    "svg", "iframe", "button", "select", "option", "dialog",
];
const BLOCK: &[&str] = &[
    "p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section",
    "article", "blockquote", "pre", "table", "dt", "dd",
];

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Extracted {
    pub title: String,
    pub description: String,
    pub canonical: Option<String>,
    /// Publication date as `YYYY-MM-DD` when the page declares one.
    pub published: Option<String>,
    pub text: String,
    pub truncated: bool,
    pub links: Vec<String>,
}

pub fn extract(html: &str, base: &Url) -> Extracted {
    let doc = Html::parse_document(html);
    let title = first_meta(&doc, &["meta[property='og:title']"])
        .or_else(|| element_text(&doc, "title"))
        .or_else(|| element_text(&doc, "h1"))
        .unwrap_or_default();
    let description = first_meta(
        &doc,
        &["meta[name='description']", "meta[property='og:description']"],
    )
    .unwrap_or_default();
    let canonical = select_first(&doc, "link[rel='canonical']")
        .and_then(|e| e.value().attr("href").map(str::to_string))
        .and_then(|h| base.join(&h).ok())
        .filter(|u| matches!(u.scheme(), "http" | "https"))
        .map(|u| u.to_string());
    let published = find_published(&doc);
    let (text, truncated) = body_text(&doc);
    let links = collect_links(&doc, base);
    Extracted { title: clean_line(&title), description: clean_line(&description), canonical, published, text, truncated, links }
}

fn select_first<'a>(doc: &'a Html, css: &str) -> Option<ElementRef<'a>> {
    let sel = Selector::parse(css).ok()?;
    doc.select(&sel).next()
}

fn element_text(doc: &Html, css: &str) -> Option<String> {
    let el = select_first(doc, css)?;
    let t: String = el.text().collect::<Vec<_>>().join(" ");
    let t = clean_line(&t);
    if t.is_empty() { None } else { Some(t) }
}

fn first_meta(doc: &Html, selectors: &[&str]) -> Option<String> {
    for css in selectors {
        if let Some(el) = select_first(doc, css) {
            if let Some(c) = el.value().attr("content") {
                let c = clean_line(c);
                if !c.is_empty() {
                    return Some(c);
                }
            }
        }
    }
    None
}

fn find_published(doc: &Html) -> Option<String> {
    let meta = [
        "meta[property='article:published_time']",
        "meta[itemprop='datePublished']",
        "meta[name='pubdate']",
        "meta[name='publish-date']",
        "meta[name='date']",
        "meta[name='DC.date.issued']",
    ];
    for css in meta {
        if let Some(el) = select_first(doc, css) {
            if let Some(d) = el.value().attr("content").and_then(normalise_date) {
                return Some(d);
            }
        }
    }
    if let Some(el) = select_first(doc, "time[datetime]") {
        if let Some(d) = el.value().attr("datetime").and_then(normalise_date) {
            return Some(d);
        }
    }
    // JSON-LD structured data: look for "datePublished" anywhere in the document.
    if let Ok(sel) = Selector::parse("script[type='application/ld+json']") {
        for script in doc.select(&sel) {
            let raw: String = script.text().collect();
            if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                if let Some(s) = find_key(&v, "datePublished").and_then(|s| normalise_date(&s)) {
                    return Some(s);
                }
            }
        }
    }
    None
}

fn find_key(v: &Value, key: &str) -> Option<String> {
    match v {
        Value::Object(map) => {
            if let Some(Value::String(s)) = map.get(key) {
                return Some(s.clone());
            }
            map.values().find_map(|x| find_key(x, key))
        }
        Value::Array(items) => items.iter().find_map(|x| find_key(x, key)),
        _ => None,
    }
}

/// Accept only dates that start with a plausible `YYYY-MM-DD` (or `YYYY`/`YYYY-MM`).
pub fn normalise_date(raw: &str) -> Option<String> {
    let s = raw.trim();
    let b = s.as_bytes();
    if b.len() < 4 || !b[..4].iter().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let year: u32 = s[..4].parse().ok()?;
    if !(1990..=2100).contains(&year) {
        return None;
    }
    if b.len() >= 10 && b[4] == b'-' && b[7] == b'-' && b[..4].iter().chain(&b[5..7]).chain(&b[8..10]).all(|c| c.is_ascii_digit()) {
        return Some(s[..10].to_string());
    }
    Some(s[..4].to_string())
}

/// Pick the main content element and extract readable text from it.
fn body_text(doc: &Html) -> (String, bool) {
    let mut raw = String::new();
    for css in ["article", "main", "[role='main']", "body"] {
        if let Some(el) = select_first(doc, css) {
            let mut t = String::new();
            walk(el, &mut t);
            if t.trim().len() >= 200 || css == "body" {
                raw = t;
                break;
            }
        }
    }
    let cleaned = clean_body(&raw);
    if cleaned.chars().count() > MAX_TEXT_CHARS {
        (cleaned.chars().take(MAX_TEXT_CHARS).collect(), true)
    } else {
        (cleaned, false)
    }
}

fn walk(el: ElementRef, out: &mut String) {
    let name = el.value().name();
    if SKIP.contains(&name) {
        return;
    }
    let block = BLOCK.contains(&name);
    if block {
        out.push('\n');
    }
    for child in el.children() {
        match child.value() {
            Node::Text(t) => out.push_str(t),
            Node::Element(_) => {
                if let Some(e) = ElementRef::wrap(child) {
                    walk(e, out);
                }
            }
            _ => {}
        }
    }
    if block {
        out.push('\n');
    }
}

/// Normalise whitespace, drop boilerplate-looking lines and consecutive duplicates.
pub fn clean_body(raw: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    for line in raw.lines() {
        let l = clean_line(line);
        if l.is_empty() {
            continue;
        }
        let words = l.split_whitespace().count();
        let sentence = l.ends_with(['.', '!', '?', ':', ';', ')', '"', '\'']);
        // Short fragments are menus, labels and buttons unless they read as text.
        if words < 4 && !sentence {
            continue;
        }
        if lines.last().map(|p| p == &l).unwrap_or(false) {
            continue;
        }
        lines.push(l);
    }
    lines.join("\n\n")
}

fn clean_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn collect_links(doc: &Html, base: &Url) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Ok(sel) = Selector::parse("a[href]") {
        for a in doc.select(&sel) {
            let Some(h) = a.value().attr("href") else { continue };
            let Ok(u) = base.join(h.trim()) else { continue };
            if !matches!(u.scheme(), "http" | "https") {
                continue;
            }
            let s = u.to_string();
            if !out.contains(&s) {
                out.push(s);
            }
            if out.len() >= MAX_LINKS {
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Url {
        Url::parse("https://example.com/blog/post").unwrap()
    }

    const PAGE: &str = r#"<!doctype html><html><head>
        <title>Ignored title</title>
        <meta property="og:title" content="  Real   Title  ">
        <meta name="description" content="A short summary.">
        <link rel="canonical" href="/blog/canonical-post">
        <meta property="article:published_time" content="2026-03-14T09:00:00Z">
        <script>var x = "should not appear";</script>
        </head><body>
        <nav><a href="/home">Home</a><a href="/about">About</a></nav>
        <header>Site header banner text here</header>
        <article>
          <h1>Heading</h1>
          <p>This is the first real paragraph of the article, with enough words to count.</p>
          <p>Second paragraph explains the important detail in full sentences for readers.</p>
          <div style="display:none">hidden banner</div>
          <p>Related: <a href="https://other.example.org/x">read more</a> and <a href="mailto:a@b.c">mail</a>.</p>
        </article>
        <footer>Copyright footer text should be removed.</footer>
        </body></html>"#;

    #[test]
    fn extracts_title_description_canonical_and_date() {
        let e = extract(PAGE, &base());
        assert_eq!(e.title, "Real Title");
        assert_eq!(e.description, "A short summary.");
        assert_eq!(e.canonical.as_deref(), Some("https://example.com/blog/canonical-post"));
        assert_eq!(e.published.as_deref(), Some("2026-03-14"));
    }

    #[test]
    fn body_drops_navigation_scripts_and_footer() {
        let e = extract(PAGE, &base());
        assert!(e.text.contains("first real paragraph"));
        assert!(e.text.contains("Second paragraph"));
        assert!(!e.text.contains("should not appear"));
        assert!(!e.text.contains("Copyright footer"));
        assert!(!e.text.contains("Site header"));
        assert!(!e.text.contains("About"));
    }

    #[test]
    fn links_are_absolute_and_http_only() {
        let e = extract(PAGE, &base());
        assert!(e.links.contains(&"https://example.com/home".to_string()));
        assert!(e.links.contains(&"https://other.example.org/x".to_string()));
        assert!(!e.links.iter().any(|l| l.starts_with("mailto:")));
    }

    #[test]
    fn json_ld_date_is_found() {
        let html = r#"<html><head><script type="application/ld+json">
            {"@type":"NewsArticle","headline":"x","datePublished":"2025-11-02T10:00:00+05:30"}
            </script></head><body><p>Body text that is long enough to be kept as content here.</p></body></html>"#;
        assert_eq!(extract(html, &base()).published.as_deref(), Some("2025-11-02"));
    }

    #[test]
    fn no_date_means_none_not_guess() {
        let html = "<html><body><p>Undated page with a single long enough sentence for the test.</p></body></html>";
        assert_eq!(extract(html, &base()).published, None);
    }

    #[test]
    fn normalise_date_rejects_junk() {
        assert_eq!(normalise_date("not a date"), None);
        assert_eq!(normalise_date("1066-01-01"), None);
        assert_eq!(normalise_date("2024-07-09T10:00:00Z").as_deref(), Some("2024-07-09"));
        assert_eq!(normalise_date("2024").as_deref(), Some("2024"));
    }

    #[test]
    fn clean_body_removes_menu_fragments_and_repeats() {
        let raw = "Home\nLogin\nThis is a sentence that is long enough to keep.\nThis is a sentence that is long enough to keep.\nA real line of prose with several words in it.";
        let c = clean_body(raw);
        assert!(!c.contains("Home"));
        assert_eq!(c.matches("long enough to keep").count(), 1);
        assert!(c.contains("several words"));
    }
}
