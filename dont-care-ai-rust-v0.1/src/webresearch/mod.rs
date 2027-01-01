//! Keyless web research: discovery, safe fetching, extraction and citation.
//!
//! No API key, account or paid service is required. Retrieval is on demand and
//! never feeds model training; training-data ingestion is a separate path.

pub mod extract;
pub mod feeds;
pub mod fetch;
pub mod pipeline;
pub mod robots;
pub mod safety;
pub mod sources;

pub use pipeline::{needs_research, research, to_context, Config, Report};
pub use sources::default_sources;
