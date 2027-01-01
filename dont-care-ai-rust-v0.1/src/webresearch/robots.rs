//! robots.txt parsing (RFC 9309 subset): user-agent groups, Allow/Disallow with
//! `*` and `$` wildcards, longest-match wins, Allow wins ties.

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RobotRules {
    allow: Vec<String>,
    disallow: Vec<String>,
}

impl RobotRules {
    pub fn allow_all() -> Self {
        Self::default()
    }

    pub fn disallow_all() -> Self {
        Self { allow: vec![], disallow: vec!["/".into()] }
    }

    pub fn allows(&self, path: &str) -> bool {
        let path = if path.is_empty() { "/" } else { path };
        let longest = |rules: &[String]| -> Option<usize> {
            rules
                .iter()
                .filter(|r| !r.is_empty() && glob_prefix_match(r, path))
                .map(|r| r.len())
                .max()
        };
        match (longest(&self.disallow), longest(&self.allow)) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(d), Some(a)) => a >= d,
        }
    }
}

/// Parse robots.txt for the given agent token. Uses the group naming this
/// agent if one exists, otherwise the `*` group.
pub fn parse_robots(text: &str, agent: &str) -> RobotRules {
    let agent = agent.to_ascii_lowercase();
    // (agents in group, rules)
    let mut groups: Vec<(Vec<String>, RobotRules)> = Vec::new();
    let mut current_agents: Vec<String> = Vec::new();
    let mut in_rules = false;

    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let Some((key, value)) = line.split_once(':') else { continue };
        let key = key.trim().to_ascii_lowercase();
        let value = value.trim().to_string();
        match key.as_str() {
            "user-agent" => {
                if in_rules {
                    current_agents.clear();
                    groups.push((Vec::new(), RobotRules::default()));
                    in_rules = false;
                }
                current_agents.push(value.to_ascii_lowercase());
                if let Some(last) = groups.last_mut() {
                    last.0 = current_agents.clone();
                } else {
                    groups.push((current_agents.clone(), RobotRules::default()));
                }
            }
            "allow" | "disallow" => {
                in_rules = true;
                if let Some(last) = groups.last_mut() {
                    if value.is_empty() {
                        continue; // empty Disallow means "allow everything"
                    }
                    if key == "allow" {
                        last.1.allow.push(value);
                    } else {
                        last.1.disallow.push(value);
                    }
                }
            }
            _ => {}
        }
    }

    let matches = |g: &(Vec<String>, RobotRules), name: &str| g.0.iter().any(|a| a == name);
    if let Some(g) = groups.iter().find(|g| matches(g, &agent)) {
        return g.1.clone();
    }
    if let Some(g) = groups.iter().find(|g| matches(g, "*")) {
        return g.1.clone();
    }
    RobotRules::default()
}

/// Sitemap URLs declared in robots.txt (these apply to all agents).
pub fn sitemaps_from_robots(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.trim().eq_ignore_ascii_case("sitemap") {
                let v = v.trim();
                if v.starts_with("http://") || v.starts_with("https://") {
                    return Some(v.to_string());
                }
            }
            None
        })
        .collect()
}

/// Does `pattern` (with `*` wildcards and optional trailing `$`) match a prefix of `path`?
fn glob_prefix_match(pattern: &str, path: &str) -> bool {
    let (pat, anchored) = match pattern.strip_suffix('$') {
        Some(p) => (p, true),
        None => (pattern, false),
    };
    let parts: Vec<&str> = pat.split('*').collect();
    let mut pos = 0usize;
    for (i, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if i == 0 {
            if !path.starts_with(part) {
                return false;
            }
            pos = part.len();
        } else {
            match path[pos..].find(part) {
                Some(found) => pos += found + part.len(),
                None => return false,
            }
        }
    }
    if anchored {
        // Anchored: the match must reach the end of the path.
        if parts.len() == 1 {
            return path == pat;
        }
        return pos == path.len();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disallow_applies_to_star_group() {
        let r = parse_robots("User-agent: *\nDisallow: /private/\n", "dont-care-ai");
        assert!(!r.allows("/private/x"));
        assert!(r.allows("/public/x"));
    }

    #[test]
    fn specific_group_overrides_star() {
        let txt = "User-agent: *\nDisallow: /\n\nUser-agent: dont-care-ai\nDisallow:\n";
        let r = parse_robots(txt, "dont-care-ai");
        assert!(r.allows("/anything"));
    }

    #[test]
    fn allow_longer_than_disallow_wins() {
        let txt = "User-agent: *\nDisallow: /docs\nAllow: /docs/public\n";
        let r = parse_robots(txt, "dont-care-ai");
        assert!(r.allows("/docs/public/page"));
        assert!(!r.allows("/docs/secret"));
    }

    #[test]
    fn wildcard_and_end_anchor() {
        let txt = "User-agent: *\nDisallow: /*.pdf$\nDisallow: /tmp/*/cache\n";
        let r = parse_robots(txt, "x");
        assert!(!r.allows("/files/a.pdf"));
        assert!(r.allows("/files/a.pdf.html"));
        assert!(!r.allows("/tmp/abc/cache"));
    }

    #[test]
    fn comments_and_sitemaps() {
        let txt = "# hi\nSitemap: https://example.com/s.xml\nUser-agent: * # all\nDisallow: /x # no\n";
        assert!(!parse_robots(txt, "y").allows("/x/1"));
        assert_eq!(sitemaps_from_robots(txt), vec!["https://example.com/s.xml"]);
    }

    #[test]
    fn disallow_all_helper() {
        assert!(!RobotRules::disallow_all().allows("/"));
        assert!(RobotRules::allow_all().allows("/"));
    }
}
