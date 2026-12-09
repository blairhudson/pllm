//! Fixed controls on authenticated dealer/evaluator links. The binding is
//! derived from locally admitted public context and the preceding issuance;
//! neither the masked word nor its evaluator-only completion digest is used.
use super::*;

const READY: &[u8; 8] = b"PLLMMR01";
const PERMIT: &[u8; 8] = b"PLLMMP01";
pub const CONTROL_BYTES: usize = 41;
pub type ControlFrame = [u8; CONTROL_BYTES];

fn frame(kind: &[u8; 8], binding: Binding, role: u8) -> ControlFrame {
    let mut frame = [0; CONTROL_BYTES];
    frame[..8].copy_from_slice(kind);
    frame[8] = role;
    frame[9..].copy_from_slice(&binding.digest);
    frame
}

fn receive(
    kind: &[u8; 8],
    binding: Binding,
    role: u8,
    read: impl FnOnce(&mut ControlFrame) -> Result<(), Error>,
) -> Result<(), Error> {
    let mut incoming = [0; CONTROL_BYTES];
    read(&mut incoming)?;
    if incoming != frame(kind, binding, role) {
        return Err(Error::Context);
    }
    Ok(())
}

/// The local Ready has been sent once. Keeps its lease until Permit settles.
pub struct AwaitingPermit<'b>(Ready<'b>);

impl<'b> Ready<'b> {
    pub fn send_on_channel(
        self,
        send: impl FnOnce(&ControlFrame) -> Result<(), Error>,
    ) -> Result<AwaitingPermit<'b>, Error> {
        if !self.binding.managed {
            return Err(Error::Context);
        }
        send(&frame(READY, self.binding, self.role))?;
        Ok(AwaitingPermit(self))
    }
}

impl<'b> Completed<'b> {
    /// Consume both local owners before reading one exact, authenticated record.
    pub fn into_channel_input(
        self,
        waiting: AwaitingPermit<'_>,
        read: impl FnOnce(&mut ControlFrame) -> Result<(), Error>,
    ) -> Result<EvaluatorInput<'b>, Error> {
        if self.0.binding != waiting.0.binding || self.0.role != waiting.0.role {
            return Err(Error::Context);
        }
        receive(PERMIT, self.0.binding, self.0.role, read)?;
        Ok(self.0)
    }
}

impl<'b> DealerPending<'b> {
    /// Consume the pending row before reading. `read` must take one complete
    /// record from the locally selected authenticated role, rejecting excess
    /// bytes inside the record. No permit is emitted until both roles pass.
    pub fn into_channel_input(
        self,
        mut read: impl FnMut(u8, &mut ControlFrame) -> Result<(), Error>,
        send: impl FnOnce([ControlFrame; 2]) -> Result<(), Error>,
    ) -> Result<DealerInput<'b>, Error> {
        let binding = self.0.binding;
        if !binding.managed {
            return Err(Error::Context);
        }
        for role in [0, 1] {
            receive(READY, binding, role, |record| read(role, record))?;
        }
        send([0, 1].map(|role| frame(PERMIT, binding, role)))?;
        Ok(self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_rejects_foreign_binding_role_and_phase() {
        let expected = Binding {
            digest: [3; 32],
            managed: true,
        };
        for foreign in [
            frame(PERMIT, expected, 0),
            frame(READY, expected, 1),
            frame(
                READY,
                Binding {
                    digest: [4; 32],
                    ..expected
                },
                0,
            ),
        ] {
            assert_eq!(
                receive(READY, expected, 0, |bytes| {
                    *bytes = foreign;
                    Ok(())
                }),
                Err(Error::Context)
            );
        }
    }
}
