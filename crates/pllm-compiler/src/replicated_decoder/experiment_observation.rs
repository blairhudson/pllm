//! Fixed facts from a final C9 tree. Invalid facts are data, not early refusal.

use crate::plan_input::json::{ExperimentProjection, Projection};
use crate::replicated_decoder::sdk::{SourceStorage, SourceStorageError};
use crate::replicated_decoder::experiment_observation_lookup_quote as lookup_quote;
use serde_json::Value;

#[allow(dead_code)]
#[path = "experiment_observation_tail_quote.rs"]
mod tail_quote;

impl ExperimentProjection {
    /// Dormant arithmetic bridge across private module owners. Returns the 17
    /// lookup rows and [lookup, selector, facts, semantic-tail] subtotals. The
    /// caller must justify m; no Value, observer call or authority is supplied.
    pub(crate) const fn extraction_observation_parts(m: u128)
        -> Result<([u128; 17], [u64; 4]), crate::logical_quote::QuoteError>
    {
        let lookup = match lookup_quote::quote_lookup_only(m) {
            Ok(q) => q, Err(e) => return Err(e),
        };
        let tail = match tail_quote::FIXED_OBSERVER_TAIL_ONLY {
            Ok(q) => q, Err(e) => return Err(e),
        };
        Ok((lookup.key_rows, [lookup.total, tail.selector, tail.facts, tail.total]))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Activation {
    Absent,
    Invalid,
    Explicit(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExperimentFacts {
    pub(super) storage: Result<SourceStorage, SourceStorageError>,
    pub(super) public_weights: bool,
    pub(super) checked_range: bool,
    pub(super) activation: Activation,
    pub(super) max_input_tokens: Option<u64>,
    pub(super) max_new_tokens: Option<u64>,
}

#[cfg(test)]
impl ExperimentProjection {
    /// Test-witness DTO bridge only; the final-tree oracle still uses `observe`.
    pub(crate) fn scalar_facts_for_test(
        storage: Result<SourceStorage, SourceStorageError>,
        public_weights: bool,
        checked_range: bool,
        activation: Option<Option<u32>>,
        max_input_tokens: Option<u64>,
        max_new_tokens: Option<u64>,
    ) -> ExperimentFacts {
        ExperimentFacts {
            storage,
            public_weights,
            checked_range,
            activation: match activation {
                None => Activation::Absent,
                Some(None) => Activation::Invalid,
                Some(Some(n)) => Activation::Explicit(n),
            },
            max_input_tokens,
            max_new_tokens,
        }
    }
}

impl Projection for ExperimentProjection {
    type Facts = ExperimentFacts;
    // Logical controls: borrowed path/selector/optional lookup values and literal
    // comparisons; scalar conversion/selector/assembly controls. No owned backing.
    type Controls = (
        [&'static Value; 8],
        [Option<&'static Value>; 4],
        [Option<&'static str>; 4],
        [&'static str; 8],
        [bool; 8],
        [Option<u64>; 4],
        Option<u32>,
        Result<u32, std::num::TryFromIntError>,
        Activation,
        Result<SourceStorage, SourceStorageError>,
    );

    fn observe(value: &Value) -> Self::Facts {
        let params = &value["pipeline"]["components"]["linear"]["params"];
        let budget = &value["budget"];
        let storage = SourceStorage::from_params_bounded(params);
        #[cfg(test)]
        crate::plan_input::json::first_field_for_test();
        ExperimentFacts {
            storage,
            public_weights: params["weights"].as_str() == Some("public"),
            checked_range: params["range_policy"].as_str() == Some("checked"),
            activation: match params.get("max_abs_activation") {
                None => Activation::Absent,
                Some(value) => match value.as_u64().and_then(|n| u32::try_from(n).ok()) {
                    Some(n) => Activation::Explicit(n),
                    None => Activation::Invalid,
                },
            },
            max_input_tokens: budget["max_input_tokens"].as_u64(),
            max_new_tokens: budget["max_new_tokens"].as_u64(),
        }
    }
}

#[cfg(test)]
#[path = "experiment_observation_tests.rs"]
mod tests;
