//! RSS / Atom feed parsing (feed-rs) and XML sitemap parsing.

use scraper::{Html, Selector};

#[derive(Debug, Clone, PartialEq)]
pub struct FeedItem {
    pub title: String,
    pub link: String,
    pub published: Option<String>,
    pub summary: String,
}

/// Parse RSS 0.9x/2.x, Atom or JSON feeds from raw bytes.
pub fn parse_feed(bytes: &[u8]) -> Result<Vec<FeedItem>, String> {
    let feed = feed_rs::parser::parse(bytes).map_err(|e| format!("feed parse: {e}"))?;
    Ok(feed
        .entries
        .into_iter()
        .map(|e| FeedItem {
            title: e.title.map(|t| t.content.trim().to_string()).unwrap_or_default(),
            link: e
                .links
                .iter()
                .find(|l| l.rel.as_deref().unwrap_or("alternate") == "alternate")
                .or_else(|| e.links.first())
                .map(|l| l.href.clone())
                .unwrap_or_default(),
            published: e.published.or(e.updated).map(|d| d.format("%Y-%m-%d").to_string()),
            summary: e.summary.map(|s| s.content.trim().to_string()).unwrap_or_default(),
        })
        .filter(|i| !i.link.is_empty())
        .collect())
}

/// Every `<loc>` URL in a sitemap or sitemap index. Sitemap indexes return
/// child-sitemap URLs; callers fetch those in turn.
pub fn parse_sitemap(xml: &str) -> Vec<String> {
    let doc = Html::parse_document(xml);
    let sel = match Selector::parse("loc") {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    let mut out: Vec<String> = Vec::new();
    for el in doc.select(&sel) {
        let u: String = el.text().collect::<String>().trim().to_string();
        if (u.starts_with("http://") || u.starts_with("https://")) && !out.contains(&u) {
            out.push(u);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const RSS: &str = r#"<?xml version="1.0"?>
    <rss version="2.0"><channel><title>T</title><link>https://example.com/</link>
      <item>
        <title>First post</title>
        <link>https://example.com/first</link>
        <pubDate>Tue, 03 Feb 2026 10:00:00 GMT</pubDate>
        <description>Summary one</description>
      </item>
      <item>
        <title>Second post</title>
        <link>https://example.com/second</link>
        <pubDate>Mon, 09 Mar 2026 08:30:00 GMT</pubDate>
      </item>
    </channel></rss>"#;

    const ATOM: &str = r#"<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>A</title><id>urn:a</id><updated>2026-01-01T00:00:00Z</updated>
      <entry>
        <title>Atom entry</title>
        <id>urn:e1</id>
        <link rel="alternate" href="https://example.org/entry-1"/>
        <updated>2026-04-20T12:00:00Z</updated>
        <summary>Atom summary</summary>
      </entry>
    </feed>"#;

    #[test]
    fn parses_rss_items_with_dates() {
        let items = parse_feed(RSS.as_bytes()).unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].title, "First post");
        assert_eq!(items[0].link, "https://example.com/first");
        assert_eq!(items[0].published.as_deref(), Some("2026-02-03"));
        assert_eq!(items[0].summary, "Summary one");
        assert_eq!(items[1].published.as_deref(), Some("2026-03-09"));
    }

    #[test]
    fn parses_atom_entries() {
        let items = parse_feed(ATOM.as_bytes()).unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].link, "https://example.org/entry-1");
        assert_eq!(items[0].published.as_deref(), Some("2026-04-20"));
    }

    #[test]
    fn rejects_non_feed_bytes() {
        assert!(parse_feed(b"<html><body>not a feed</body></html>").is_err());
    }

    #[test]
    fn sitemap_locs_are_extracted_and_deduped() {
        let xml = r#"<?xml version="1.0"?>
        <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
          <url><loc>https://example.com/a</loc><lastmod>2026-01-01</lastmod></url>
          <url><loc> https://example.com/b </loc></url>
          <url><loc>https://example.com/a</loc></url>
          <url><loc>javascript:alert(1)</loc></url>
        </urlset>"#;
        assert_eq!(
            parse_sitemap(xml),
            vec!["https://example.com/a".to_string(), "https://example.com/b".to_string()]
        );
    }

    #[test]
    fn sitemap_index_children_are_returned() {
        let xml = "<sitemapindex><sitemap><loc>https://example.com/s1.xml</loc></sitemap></sitemapindex>";
        assert_eq!(parse_sitemap(xml), vec!["https://example.com/s1.xml".to_string()]);
    }
}
