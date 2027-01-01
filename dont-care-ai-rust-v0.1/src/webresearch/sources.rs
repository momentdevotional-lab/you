//! Free, keyless discovery sources. Each source turns a query into candidate
//! URLs. A source that is down, rate-limited or blocked returns an error that the
//! pipeline records; the other sources still run.
//!
//! Sources: DuckDuckGo HTML, Wikipedia opensearch, Wikidata entity search,
//! OpenAlex works, Crossref works, arXiv (Atom).

use serde_json::Value;

use super::fetch::Fetcher;
use super::feeds::parse_feed;

#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub title: String,
    pub url: String,
    pub snippet: String,
    pub published: Option<String>,
    pub source: String,
}

pub trait Source: Send + Sync {
    fn name(&self) -> &'static str;
    fn search(&self, f: &Fetcher, query: &str, limit: usize) -> Result<Vec<Candidate>, String>;
}

fn enc(q: &str) -> String {
    crate::search::percent_encode(q)
}

/// Remove HTML/JATS tags from a short abstract.
fn strip_tags(s: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub struct DuckDuckGo;
impl Source for DuckDuckGo {
    fn name(&self) -> &'static str { "duckduckgo" }
    fn search(&self, f: &Fetcher, query: &str, limit: usize) -> Result<Vec<Candidate>, String> {
        let html = f.get_text(&format!("https://html.duckduckgo.com/html/?q={}", enc(query)))?;
        parse_ddg_candidates(&html, limit)
    }
}

pub fn parse_ddg_candidates(html: &str, limit: usize) -> Result<Vec<Candidate>, String> {
    let rs = crate::search::parse_ddg(html);
    if rs.is_empty() {
        return Err("no results parsed (markup may have changed or the request was blocked)".into());
    }
    Ok(rs
        .into_iter()
        .take(limit)
        .map(|r| Candidate { title: r.title, url: r.url, snippet: r.snippet, published: None, source: "duckduckgo".into() })
        .collect())
}

pub struct Wikipedia;
impl Source for Wikipedia {
    fn name(&self) -> &'static str { "wikipedia" }
    fn search(&self, f: &Fetcher, query: &str, limit: usize) -> Result<Vec<Candidate>, String> {
        let body = f.get_text(&format!(
            "https://en.wikipedia.org/w/api.php?action=opensearch&search={}&limit={}&namespace=0&format=json",
            enc(query), limit
        ))?;
        parse_wikipedia(&body)
    }
}

/// opensearch format: `[query, [titles], [descriptions], [urls]]`.
pub fn parse_wikipedia(body: &str) -> Result<Vec<Candidate>, String> {
    let v: Value = serde_json::from_str(body).map_err(|e| format!("wikipedia json: {e}"))?;
    let titles = v.get(1).and_then(Value::as_array).ok_or("wikipedia: no titles")?;
    let descs = v.get(2).and_then(Value::as_array);
    let urls = v.get(3).and_then(Value::as_array).ok_or("wikipedia: no urls")?;
    Ok(titles
        .iter()
        .zip(urls.iter())
        .enumerate()
        .filter_map(|(i, (t, u))| {
            Some(Candidate {
                title: t.as_str()?.to_string(),
                url: u.as_str()?.to_string(),
                snippet: descs.and_then(|d| d.get(i)).and_then(Value::as_str).unwrap_or("").to_string(),
                published: None,
                source: "wikipedia".into(),
            })
        })
        .collect())
}

pub struct Wikidata;
impl Source for Wikidata {
    fn name(&self) -> &'static str { "wikidata" }
    fn search(&self, f: &Fetcher, query: &str, limit: usize) -> Result<Vec<Candidate>, String> {
        let body = f.get_text(&format!(
            "https://www.wikidata.org/w/api.php?action=wbsearchentities&search={}&language=en&format=json&limit={}",
            enc(query), limit
        ))?;
        parse_wikidata(&body)
    }
}

pub fn parse_wikidata(body: &str) -> Result<Vec<Candidate>, String> {
    let v: Value = serde_json::from_str(body).map_err(|e| format!("wikidata json: {e}"))?;
    let items = v.get("search").and_then(Value::as_array).ok_or("wikidata: no search array")?;
    Ok(items
        .iter()
        .filter_map(|it| {
            Some(Candidate {
                title: it.get("label")?.as_str()?.to_string(),
                url: it.get("concepturi")?.as_str()?.to_string(),
                snippet: it.get("description").and_then(Value::as_str).unwrap_or("").to_string(),
                published: None,
                source: "wikidata".into(),
            })
        })
        .collect())
}

pub struct OpenAlex;
impl Source for OpenAlex {
    fn name(&self) -> &'static str { "openalex" }
    fn search(&self, f: &Fetcher, query: &str, limit: usize) -> Result<Vec<Candidate>, String> {
        let body = f.get_text(&format!(
            "https://api.openalex.org/works?search={}&per-page={}",
            enc(query), limit
        ))?;
        parse_openalex(&body)
    }
}

pub fn parse_openalex(body: &str) -> Result<Vec<Candidate>, String> {
    let v: Value = serde_json::from_str(body).map_err(|e| format!("openalex json: {e}"))?;
    let items = v.get("results").and_then(Value::as_array).ok_or("openalex: no results")?;
    Ok(items
        .iter()
        .filter_map(|it| {
            let url = it
                .pointer("/primary_location/landing_page_url")
                .and_then(Value::as_str)
                .or_else(|| it.get("doi").and_then(Value::as_str))
                .or_else(|| it.get("id").and_then(Value::as_str))?
                .to_string();
            Some(Candidate {
                title: it.get("title").and_then(Value::as_str).unwrap_or("(untitled)").to_string(),
                url,
                snippet: String::new(),
                published: it.get("publication_date").and_then(Value::as_str).map(str::to_string),
                source: "openalex".into(),
            })
        })
        .collect())
}

pub struct Crossref;
impl Source for Crossref {
    fn name(&self) -> &'static str { "crossref" }
    fn search(&self, f: &Fetcher, query: &str, limit: usize) -> Result<Vec<Candidate>, String> {
        let body = f.get_text(&format!(
            "https://api.crossref.org/works?query={}&rows={}",
            enc(query), limit
        ))?;
        parse_crossref(&body)
    }
}

pub fn parse_crossref(body: &str) -> Result<Vec<Candidate>, String> {
    let v: Value = serde_json::from_str(body).map_err(|e| format!("crossref json: {e}"))?;
    let items = v.pointer("/message/items").and_then(Value::as_array).ok_or("crossref: no items")?;
    Ok(items
        .iter()
        .filter_map(|it| {
            let url = it.get("URL")?.as_str()?.to_string();
            let title = it.get("title").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str).unwrap_or("(untitled)");
            let date = it
                .pointer("/issued/date-parts/0")
                .and_then(Value::as_array)
                .map(|p| {
                    let y = p.first().and_then(Value::as_i64).unwrap_or(0);
                    let m = p.get(1).and_then(Value::as_i64).unwrap_or(1);
                    let d = p.get(2).and_then(Value::as_i64).unwrap_or(1);
                    if y == 0 {
                        String::new()
                    } else if p.len() >= 3 {
                        format!("{y:04}-{m:02}-{d:02}")
                    } else if p.len() == 2 {
                        format!("{y:04}-{m:02}")
                    } else {
                        format!("{y:04}")
                    }
                })
                .filter(|s| !s.is_empty());
            Some(Candidate {
                title: title.to_string(),
                url,
                snippet: it.get("abstract").and_then(Value::as_str).map(strip_tags).unwrap_or_default(),
                published: date,
                source: "crossref".into(),
            })
        })
        .collect())
}

pub struct Arxiv;
impl Source for Arxiv {
    fn name(&self) -> &'static str { "arxiv" }
    fn search(&self, f: &Fetcher, query: &str, limit: usize) -> Result<Vec<Candidate>, String> {
        let body = f.get(&format!(
            "https://export.arxiv.org/api/query?search_query=all:{}&start=0&max_results={}&sortBy=relevance",
            enc(query), limit
        ))?;
        if body.status != 200 {
            return Err(format!("http {}", body.status));
        }
        parse_arxiv(&body.body)
    }
}

pub fn parse_arxiv(atom: &[u8]) -> Result<Vec<Candidate>, String> {
    Ok(parse_feed(atom)?
        .into_iter()
        .map(|i| Candidate {
            title: i.title,
            url: i.link,
            snippet: i.summary,
            published: i.published,
            source: "arxiv".into(),
        })
        .collect())
}

/// All keyless sources, in the order the pipeline tries them.
pub fn default_sources() -> Vec<Box<dyn Source>> {
    vec![
        Box::new(Wikipedia),
        Box::new(OpenAlex),
        Box::new(Crossref),
        Box::new(Arxiv),
        Box::new(Wikidata),
        Box::new(DuckDuckGo),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wikipedia_opensearch_parses() {
        let body = r#"["rust",["Rust (programming language)","Rust (fungus)"],["A language","A fungus"],["https://en.wikipedia.org/wiki/Rust_(programming_language)","https://en.wikipedia.org/wiki/Rust_(fungus)"]]"#;
        let c = parse_wikipedia(body).unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].title, "Rust (programming language)");
        assert_eq!(c[0].snippet, "A language");
        assert_eq!(c[1].source, "wikipedia");
    }

    #[test]
    fn openalex_prefers_landing_page() {
        let body = r#"{"results":[{"id":"https://openalex.org/W1","title":"Paper A","doi":"https://doi.org/10.1/x","publication_date":"2024-05-02","primary_location":{"landing_page_url":"https://journal.example/a"}},{"id":"https://openalex.org/W2","title":"Paper B","doi":"https://doi.org/10.1/y"}]}"#;
        let c = parse_openalex(body).unwrap();
        assert_eq!(c[0].url, "https://journal.example/a");
        assert_eq!(c[0].published.as_deref(), Some("2024-05-02"));
        assert_eq!(c[1].url, "https://doi.org/10.1/y");
        assert_eq!(c[1].published, None);
    }

    #[test]
    fn crossref_parses_date_parts_and_strips_abstract_tags() {
        let body = r#"{"message":{"items":[{"URL":"https://doi.org/10.2/z","title":["A study"],"issued":{"date-parts":[[2023,11]]},"abstract":"<jats:p>Useful <jats:italic>result</jats:italic>.</jats:p>"}]}}"#;
        let c = parse_crossref(body).unwrap();
        assert_eq!(c[0].title, "A study");
        assert_eq!(c[0].published.as_deref(), Some("2023-11"));
        assert_eq!(c[0].snippet, "Useful result.");
    }

    #[test]
    fn wikidata_parses() {
        let body = r#"{"search":[{"label":"Rust","description":"programming language","concepturi":"http://www.wikidata.org/entity/Q575650"}]}"#;
        let c = parse_wikidata(body).unwrap();
        assert_eq!(c[0].title, "Rust");
        assert_eq!(c[0].snippet, "programming language");
    }

    #[test]
    fn arxiv_atom_parses() {
        let atom = br#"<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom"><title>q</title><id>x</id><updated>2026-01-01T00:00:00Z</updated>
          <entry><id>http://arxiv.org/abs/2601.00001v1</id><title>A preprint</title>
          <link href="http://arxiv.org/abs/2601.00001v1" rel="alternate"/>
          <published>2026-01-02T00:00:00Z</published><summary>Abstract text.</summary></entry>
        </feed>"#;
        let c = parse_arxiv(atom).unwrap();
        assert_eq!(c[0].title, "A preprint");
        assert_eq!(c[0].published.as_deref(), Some("2026-01-02"));
    }

    #[test]
    fn garbage_responses_are_errors_not_panics() {
        assert!(parse_wikipedia("<html>blocked</html>").is_err());
        assert!(parse_openalex("{}").is_err());
        assert!(parse_crossref("nope").is_err());
        assert!(parse_ddg_candidates("<html></html>", 5).is_err());
    }

    #[test]
    fn default_sources_are_all_keyless_names() {
        let names: Vec<&str> = default_sources().iter().map(|s| s.name()).collect();
        assert_eq!(names, vec!["wikipedia", "openalex", "crossref", "arxiv", "wikidata", "duckduckgo"]);
    }
}
