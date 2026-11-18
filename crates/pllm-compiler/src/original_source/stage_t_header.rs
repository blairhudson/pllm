use super::{FundedRequestSource, SourceAdmission};
use crate::plan_input::json;
use crate::replicated_decoder::{RawHeaderStage, stage_t_header};
use pllm_core::puma::Error;
use pllm_garble::shared_allocation::{OwnedBudget, OwnedCharged, OwnedExternalCharge};
use std::sync::Arc;

// Inactive accounting only. No bridge expression or call edge uses this module.
#[path = "stage_t_header/census.rs"]
#[allow(dead_code)]
mod census;
pub(crate) use census::{HEADER_ORIGINAL_ABI, HEADER_ORIGINAL_CAPACITY,
    HEADER_ORIGINAL_IMPORTS, HEADER_ORIGINAL_TABLES, HEADER_ORIGINAL_POISON};
#[cfg(test)]
pub(crate) use census::independent as header_census_oracle;

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_stage_t_header(
    admission: &SourceAdmission,
    source: &FundedRequestSource,
    experiment: &OwnedCharged<json::ImportedValue>,
    budget: &OwnedBudget,
    rows: usize,
    outputs: usize,
    session: [u8; 32],
    identity: [u8; 32],
    composition: [u8; 32],
    manifest_charge: OwnedExternalCharge,
    collection_charge: OwnedExternalCharge,
) -> Result<RawHeaderStage, Error> {
    if !Arc::ptr_eq(&admission.root, &source.original.inner) {
        return Err(Error::Binding);
    }
    if !std::ptr::eq(admission.root.budget(), experiment.budget()) {
        return Err(Error::Binding);
    }
    if !std::ptr::eq(admission.root.budget(), budget.budget()) {
        return Err(Error::Binding);
    }
    if !manifest_charge.is_for(admission.root.budget()) {
        return Err(Error::Binding);
    }
    if !collection_charge.is_for(admission.root.budget()) {
        return Err(Error::Binding);
    }
    stage_t_header(
        &source.original, experiment, budget, rows, outputs,
        session, identity, composition, manifest_charge, collection_charge,
    )
}
