//! Request-transcript source domain, prior to any execution or receipt. Use
//! the original semantic plan's canonical identity; catalog order or a list
//! of projection names would leave state edges and feedback outside the pin.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super::super) struct DecoderSchedulePin([u8; 32]);

impl DecoderSchedulePin {
    pub(in super::super::super) fn digest(self) -> [u8; 32] {
        self.0
    }

    pub(in super::super::super) fn bind(
        reader: &RawReader,
        approved_lock: [u8; 32],
    ) -> Result<Self, Error> {
        let controls = [
            PROJECTION_BYTES,
            canonical::resources::<std::io::Sink>(16)
                .map_err(|_| Error::Bounds)?
                .hash_workspace_bytes,
            2 * size_of::<[StreamFrame<'static>; 16]>(),
        ]
        .into_iter()
        .try_fold(0, plus)?;
        reader.prepay_bootstrap(layout_work(2 * PROJECTION_BYTES))?;
        let inspection = reader.inspect_idle()?;
        let parts = inspection.parts();
        let _charge = admit_reader(
            &parts,
            controls,
            layout_work(plus(CANONICAL_WORK, 2 * controls)?),
        )?;
        let inventory = &parts.physical.inventory;
        if approved_lock == [0; 32] || approved_lock != inventory.approved_lock() {
            return Err(Error::Binding);
        }
        let plan = parts.final_custody.original.plan();
        if !plan.token_feedback
            || plan.prefill.batch != 1
            || plan.decode.batch != 1
            || plan.decode.query_sequence != 1
        {
            return Err(Error::Binding);
        }
        let mut hash = Sha256::new();
        hash.update(b"pllm/maverick/original-feedback-schedule/v1\0");
        hash.update(approved_lock);
        hash.update(semantic_identity(plan)?);
        Ok(Self(hash.finalize().into()))
    }
}
