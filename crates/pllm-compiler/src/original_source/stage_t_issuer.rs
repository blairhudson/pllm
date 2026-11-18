//! Dormant consuming issuer. Only the private Stage T producer selects this
//! entry. Row-derived candidates are not prior sponsorship, backing or fit.
use super::*;

define_stage_consume!(consume_stage_t, [mut],
    (admission,prepared,working,limits,request,cover,destination,bootstrap,quote,resources,budget,
     used,replacement,without_bootstrap,phase,source),
    [successor: &mut Option<PrepaidSuccessor>,], [|| successor.is_some()], [
        admission.check_prepared(&prepared)?;
        if !working.is_for(admission.root.budget()) { return Err(Error::Counter); }
        prepared.prepay_policy_stage_t(crate::replicated_decoder::T_SUCCESSOR_COMPLETE)?;
        let mut token_charge: Option<OwnedExternalCharge> = None;
        working.split_owned_into(crate::replicated_decoder::T_TOKEN_PAYLOAD, &mut token_charge)
            .map_err(Error::Native)?;
    ], [], [
        let phase = phase.checked_add(crate::replicated_decoder::COPY_WINDOW).ok_or(Error::Overflow)?;
    ], [
        let token_charge = match token_charge.take() {
            Some(charge) => charge, None => return Err(Error::Counter),
        };
        let source = match destination.as_ref() {
            Some(source) => source, None => return Err(Error::Counter),
        };
        let grant = match source.original.request.as_ref() {
            Some(grant) => grant, None => return Err(Error::Counter),
        };
        if !Arc::ptr_eq(&grant.root, &source.original.inner)
            || !Arc::ptr_eq(&source.original.inner, &admission.root)
            || !Arc::ptr_eq(&grant.root, &admission.root)
        { return Err(Error::Counter); }
        if !token_charge.is_for(source.original.inner.budget()) { return Err(Error::Counter); }
        if grant.next_epoch != 0 { return Err(Error::Counter); }
        let token = PrepaidSuccessor {
            root: Arc::clone(&source.original.inner), spent: false, charge: token_charge,
        };
        *successor = Some(token);
    ]);

#[path = "stage_t_issuer/census.rs"]
mod census;

// Component data only. Not a callable issuer, a seed fee, or a closed seed.
pub(super) use census::{SeedHelperComponent, SEED_HELPER_COMPONENT};
pub(super) use census::{EnvelopeBodyAndLocalAdmissionDrop, SEED_ADMISSION_COMPONENT};
pub(crate) use census::STAGE_T_ISSUER_SOURCE;
pub(crate) use census::IssuerSite as StageTSourceSite;

#[cfg(test)]
#[path = "stage_t_issuer/tests.rs"]
mod tests;
#[cfg(test)]
pub(crate) use tests::issuer_oracle_rows;
