use super::{Error, FundedRequestSource, Ledger, PrepaidSuccessor, SourceAdmission};
use std::sync::{Arc, MutexGuard, PoisonError};

fn poisoned_ledger(_: PoisonError<MutexGuard<'_, Ledger>>) -> Error {
    Error::Burned
}

impl PrepaidSuccessor {
    pub(crate) fn spend(
        &mut self,
        admission: &SourceAdmission,
        source: &FundedRequestSource,
    ) -> Result<(), Error> {
        if std::mem::replace(&mut self.spent, true) {
            return Err(Error::Counter);
        }
        let grant = match source.original.request.as_ref() {
            Some(grant) => grant,
            None => return Err(Error::Counter),
        };
        if !Arc::ptr_eq(&self.root, &source.original.inner) {
            return Err(Error::Counter);
        }
        if !Arc::ptr_eq(&grant.root, &source.original.inner) {
            return Err(Error::Counter);
        }
        if !Arc::ptr_eq(&admission.root, &source.original.inner) {
            return Err(Error::Counter);
        }
        if !self.charge.is_for(self.root.budget()) {
            return Err(Error::Counter);
        }
        if grant.next_epoch != 0 {
            return Err(Error::Counter);
        }
        if !self.root.payload().configured.get().is_some() {
            return Err(Error::Counter);
        }
        let ledger = self.root.payload().ledger.as_ref().ok_or(Error::Burned)?
            .lock().map_err(poisoned_ledger)?;
        if ledger.burned {
            return Err(Error::Burned);
        }
        drop(ledger);
        Ok(())
    }
}

#[path = "stage_t_spend/census.rs"]
mod census;
#[cfg(test)]
pub(crate) use census::tests::spend_oracle;

pub(super) const DESCRIPTOR_ROWS: [(u64, u64, u64, usize); 12] =
    census::DESCRIPTOR_ROWS;
