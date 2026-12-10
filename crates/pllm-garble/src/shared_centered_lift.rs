//! Dealer-aided odd-modulus share conversion. Canonical BFV residues are an
//! honest-input contract. No Ferret setup or BFV circuit privacy is provided.
use crate::shared_circuit::{issue_widths, Party, Progress, Resources, RoleMaterial, MAX_WIRES};
use crate::shared_rescale_reference::{Context, Error};
use sha2::{Digest, Sha256};

pub struct CenteredLiftParty {
    modulus: u32,
    party: Party,
}

/// Public cohort identity. The caller authenticates identities and supplies
/// current time in the same clock domain as `expires_at`.
pub struct LiftCohort {
    pub context: Context,
    pub request: [u8; 32],
    pub dealer: [u8; 32],
    pub peers: [[u8; 32]; 2],
    pub expires_at: u64,
}

impl LiftCohort {
    fn bound_context(&self) -> Result<Context, Error> {
        if self.peers[0] == self.peers[1]
            || self.peers.contains(&self.dealer)
            || self.expires_at == 0
        {
            return Err(Error::Context);
        }
        let mut hash = Sha256::new();
        hash.update(b"pllm.shared_centered_lift.cohort.v1\0");
        hash.update(self.context.operation);
        hash.update(self.request);
        hash.update(self.dealer);
        hash.update(self.peers[0]);
        hash.update(self.peers[1]);
        hash.update(self.expires_at.to_le_bytes());
        Ok(Context {
            plan: self.context.plan,
            session: self.context.session,
            operation: hash.finalize().into(),
            first_tensor_index: self.context.first_tensor_index,
        })
    }
}

/// Opaque local role transfer. This type has no serialization surface.
pub struct CenteredLiftMaterial {
    material: RoleMaterial,
    modulus: u32,
}

/// One admitted receive attempt, including failed delivery. The caller
/// must allocate at most one slot per request/lane/role.
pub struct CenteredLiftImport {
    claim: Option<ImportClaim>,
}

struct ImportClaim {
    recipient: [u8; 32],
    dealer: [u8; 32],
    expires_at: u64,
    role: u8,
}

impl CenteredLiftImport {
    pub fn admit(
        cohort: &LiftCohort,
        modulus: u32,
        factor: u32,
        shift: usize,
        local: [u8; 32],
        authenticated_peer: [u8; 32],
    ) -> Result<Self, Error> {
        let role = cohort
            .peers
            .iter()
            .position(|id| *id == local)
            .ok_or(Error::Context)?;
        if cohort.peers[1 - role] != authenticated_peer {
            return Err(Error::Context);
        }
        let context = numeric_context(modulus, factor, shift, cohort.bound_context()?)?;
        Ok(Self {
            claim: Some(ImportClaim {
                recipient: recipient(&context, role as u8),
                dealer: cohort.dealer,
                expires_at: cohort.expires_at,
                role: role as u8,
            }),
        })
    }

    pub fn receive(
        &mut self,
        authenticated_dealer: [u8; 32],
        now: impl Fn() -> u64,
        read: impl FnOnce() -> Result<CenteredLiftMaterial, Error>,
    ) -> Result<CenteredLiftParty, Error> {
        let ImportClaim {
            recipient,
            dealer,
            expires_at,
            role,
        } = self.claim.take().ok_or(Error::Consumed)?;
        if authenticated_dealer != dealer || now() >= expires_at {
            return Err(Error::Context);
        }
        let capsule = read()?;
        if now() >= expires_at {
            return Err(Error::Context);
        }
        Ok(CenteredLiftParty {
            modulus: capsule.modulus,
            party: capsule.material.import(role, recipient)?,
        })
    }
}

fn recipient(context: &Context, role: u8) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"pllm.shared_centered_lift.recipient.v1\0");
    hash.update(context.plan);
    hash.update(context.session);
    hash.update(context.operation);
    hash.update(context.first_tensor_index.to_le_bytes());
    hash.update([role]);
    hash.finalize().into()
}

pub fn issue_centered_lift_material(
    modulus: u32,
    factor: u32,
    shift: usize,
    cohort: &LiftCohort,
) -> Result<([CenteredLiftMaterial; 2], Resources), Error> {
    let binding = numeric_context(modulus, factor, shift, cohort.bound_context()?)?;
    let ([sender, receiver], resources) = issue_bound_lift(modulus, factor, shift, &binding)?;
    Ok((
        [
            CenteredLiftMaterial {
                material: sender.party.into_role_material(recipient(&binding, 0))?,
                modulus,
            },
            CenteredLiftMaterial {
                material: receiver.party.into_role_material(recipient(&binding, 1))?,
                modulus,
            },
        ],
        resources,
    ))
}

impl CenteredLiftParty {
    /// The local owner supplies only its canonical share. Rejecting invalid
    /// local input retires the one-use material.
    pub fn start(&mut self, residue: u32) -> Result<Vec<u8>, Error> {
        if residue >= self.modulus {
            self.cancel();
            return Err(Error::Domain);
        }
        self.party.start(&[residue.into()])
    }

    pub fn advance(&mut self, frame: &[u8]) -> Result<Progress, Error> {
        self.party.advance(frame)
    }

    pub fn cancel(&mut self) {
        self.party.cancel();
    }
}

/// Recover the centered residue under opaque labels and apply the public
/// fixed-point ratio `factor / 2^shift` with signed ties-to-even rounding.
/// Both outputs are fresh additive shares modulo 2^64.
fn numeric_context(
    modulus: u32,
    factor: u32,
    shift: usize,
    mut context: Context,
) -> Result<Context, Error> {
    if modulus < 3
        || modulus % 2 == 0
        || !(1..=1 << 27).contains(&factor)
        || !(1..=30).contains(&shift)
    {
        return Err(Error::Domain);
    }
    let mut binding = Sha256::new();
    binding.update(b"pllm.shared_centered_lift.v1\0");
    binding.update(context.operation);
    binding.update(modulus.to_le_bytes());
    binding.update(factor.to_le_bytes());
    binding.update([shift as u8]);
    context.operation = binding.finalize().into();
    Ok(context)
}

pub fn issue_centered_lift(
    modulus: u32,
    factor: u32,
    shift: usize,
    context: Context,
) -> Result<([CenteredLiftParty; 2], Resources), Error> {
    let context = numeric_context(modulus, factor, shift, context)?;
    issue_bound_lift(modulus, factor, shift, &context)
}

fn issue_bound_lift(
    modulus: u32,
    factor: u32,
    shift: usize,
    context: &Context,
) -> Result<([CenteredLiftParty; 2], Resources), Error> {
    let bits = (u32::BITS - modulus.leading_zeros()) as usize;
    // The extra input bit retains the carry until reduction by the odd modulus.
    let (parties, resources) =
        issue_widths(&[bits + 1], 64, 1, MAX_WIRES, *context, |builder, words| {
            let sum = &words[0];
            let modulus_word = builder.constant_word(modulus.into(), sum.len())?;
            let (reduced, borrow) = builder.subtract_unsigned(sum, &modulus_word)?;
            let residue = builder.select_word(borrow, &reduced, sum)?;
            let (nonnegative, _) =
                builder.compare_unsigned_to_constant(&residue, u128::from(modulus / 2 + 1))?;
            let (negative, _) = builder.subtract_unsigned(&residue, &modulus_word)?;
            let centered = builder.select_word(nonnegative, &negative, &residue)?;
            Ok(vec![builder.multiply_signed_by_public_round_ties_even(
                &centered[..bits],
                factor.into(),
                shift,
                64,
            )?])
        })?;
    Ok((
        parties.map(|party| CenteredLiftParty { modulus, party }),
        resources,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared_circuit::Progress;

    fn cohort() -> LiftCohort {
        LiftCohort {
            context: Context {
                plan: [1; 32],
                session: [2; 32],
                operation: [3; 32],
                first_tensor_index: 8,
            },
            request: [4; 32],
            dealer: [5; 32],
            peers: [[6; 32], [7; 32]],
            expires_at: 100,
        }
    }

    fn slot(cohort: &LiftCohort, role: usize) -> CenteredLiftImport {
        CenteredLiftImport::admit(
            cohort,
            127,
            3,
            2,
            cohort.peers[role],
            cohort.peers[1 - role],
        )
        .unwrap()
    }

    #[test]
    fn role_import_matches_centered_lift_and_burns_slot() {
        let cohort = cohort();
        let ([sender, receiver], _) = issue_centered_lift_material(127, 3, 2, &cohort).unwrap();
        let mut a_slot = slot(&cohort, 0);
        let mut b_slot = slot(&cohort, 1);
        let mut a = a_slot.receive(cohort.dealer, || 50, || Ok(sender)).unwrap();
        let mut b = b_slot
            .receive(cohort.dealer, || 50, || Ok(receiver))
            .unwrap();
        assert!(matches!(
            a_slot.receive(cohort.dealer, || 50, || panic!("replay read")),
            Err(Error::Consumed)
        ));
        let (f, g) = (a.start(125).unwrap(), b.start(5).unwrap());
        let (Progress::Open(f), Progress::Open(g)) =
            (a.advance(&g).unwrap(), b.advance(&f).unwrap())
        else {
            panic!("expected masked exchange")
        };
        let (Progress::Complete(x), Progress::Complete(y)) =
            (a.advance(&g).unwrap(), b.advance(&f).unwrap())
        else {
            panic!("expected local output shares")
        };
        assert!(matches!(a.start(0), Err(Error::Consumed)));
        assert!(matches!(b.start(0), Err(Error::Consumed)));
        assert_eq!(x[0].wrapping_add(y[0]), 2);
    }

    #[test]
    fn role_import_rejects_misbinding_and_burns_before_read_or_on_partial_delivery() {
        let original = cohort();
        assert!(matches!(
            CenteredLiftImport::admit(&original, 127, 3, 2, [6; 32], [0; 32]),
            Err(Error::Context)
        ));
        for fault in 0..8 {
            let ([sender, _], _) = issue_centered_lift_material(127, 3, 2, &original).unwrap();
            let mut expected = cohort();
            match fault {
                1 => expected.context.plan[0] ^= 1,
                2 => expected.context.session[0] ^= 1,
                3 => expected.context.first_tensor_index += 1,
                4 => expected.request[0] ^= 1,
                5 => expected.context.operation[0] ^= 1,
                6 => expected.expires_at += 1,
                7 => expected.peers[1][0] ^= 1,
                _ => {}
            }
            let mut owner = slot(&expected, if fault == 0 { 1 } else { 0 });
            assert!(matches!(
                owner.receive(expected.dealer, || 50, || Ok(sender)),
                Err(Error::Context)
            ));
            assert!(matches!(
                owner.receive(expected.dealer, || 50, || panic!("burned slot read")),
                Err(Error::Consumed)
            ));
        }
        let mut wrong_dealer = slot(&original, 0);
        assert!(matches!(
            wrong_dealer.receive([0; 32], || 50, || panic!("wrong dealer read")),
            Err(Error::Context)
        ));
        let mut expired = slot(&original, 0);
        assert!(matches!(
            expired.receive(original.dealer, || 100, || panic!("expired slot read")),
            Err(Error::Context)
        ));
        let mut partial = slot(&original, 0);
        assert!(matches!(
            partial.receive(original.dealer, || 50, || Err(Error::Resource)),
            Err(Error::Resource)
        ));
        assert!(matches!(
            partial.receive(original.dealer, || 50, || panic!("partial delivery replay")),
            Err(Error::Consumed)
        ));
    }

    #[test]
    fn role_import_rejects_numeric_substitution_and_expiry_during_delivery() {
        let cohort = cohort();
        let ([sender, receiver], _) = issue_centered_lift_material(127, 3, 2, &cohort).unwrap();
        let mut different_ratio =
            CenteredLiftImport::admit(&cohort, 127, 4, 2, cohort.peers[0], cohort.peers[1])
                .unwrap();
        assert!(matches!(
            different_ratio.receive(cohort.dealer, || 50, || Ok(sender)),
            Err(Error::Context)
        ));
        let mut expiring = slot(&cohort, 1);
        let time = std::cell::Cell::new(99);
        assert!(matches!(
            expiring.receive(
                cohort.dealer,
                || time.get(),
                || {
                    time.set(100);
                    Ok(receiver)
                }
            ),
            Err(Error::Context)
        ));
        assert!(matches!(
            expiring.receive(cohort.dealer, || 99, || panic!("expired delivery replay")),
            Err(Error::Consumed)
        ));
    }

    #[test]
    fn role_import_late_peer_frame_refusal_burns_local_material() {
        let cohort = cohort();
        let ([sender, receiver], _) = issue_centered_lift_material(127, 3, 2, &cohort).unwrap();
        let mut a = slot(&cohort, 0)
            .receive(cohort.dealer, || 50, || Ok(sender))
            .unwrap();
        let mut b = slot(&cohort, 1)
            .receive(cohort.dealer, || 50, || Ok(receiver))
            .unwrap();
        let (f, g) = (a.start(125).unwrap(), b.start(5).unwrap());
        let (Progress::Open(_), Progress::Open(mut g)) =
            (a.advance(&g).unwrap(), b.advance(&f).unwrap())
        else {
            panic!("expected masked exchange")
        };
        g.pop(); // Truncated final peer frame; withhold all output.
        assert!(matches!(a.advance(&g), Err(Error::Context)));
        b.cancel(); // Admitted transport must propagate the refusal.
        assert!(matches!(a.start(0), Err(Error::Consumed)));
        assert!(matches!(b.start(0), Err(Error::Consumed)));
    }

    #[test]
    fn odd_modulus_lift_wraps_centers_and_rounds_into_fresh_shares() {
        const MODULUS: u32 = 1_073_692_673;
        let half = i64::from(MODULUS / 2);
        for (index, (factor, shift, code, expected)) in [
            (1, 1, 0, 0),
            (1, 1, half, half / 2),
            (1, 1, -half, -half / 2),
            (1, 1, -3, -2),
            (1, 1, -1, 0),
            (1, 1, 1, 0),
            (1, 1, 3, 2),
            (1, 1, 5, 2),
            (12, 4, -6, -4),
            (12, 4, 7, 5),
        ]
        .into_iter()
        .enumerate()
        {
            let context = Context {
                plan: [1; 32],
                session: [2; 32],
                operation: [3; 32],
                first_tensor_index: index as u64,
            };
            let ([mut a, mut b], resources) =
                issue_centered_lift(MODULUS, factor, shift, context).unwrap();
            let mask = MODULUS - 2;
            let other = (code - i64::from(mask)).rem_euclid(i64::from(MODULUS)) as u32;
            let (f, g) = (a.start(mask).unwrap(), b.start(other).unwrap());
            assert_eq!([f.len(), g.len()], resources.phase_bytes[0]);
            let (Progress::Open(f), Progress::Open(g)) =
                (a.advance(&g).unwrap(), b.advance(&f).unwrap())
            else {
                panic!()
            };
            assert_eq!([f.len(), g.len()], resources.phase_bytes[1]);
            let (Progress::Complete(x), Progress::Complete(y)) =
                (a.advance(&g).unwrap(), b.advance(&f).unwrap())
            else {
                panic!()
            };
            assert_eq!(x[0].wrapping_add(y[0]) as i64, expected);
            assert!(a.advance(&g).is_err());
        }
    }

    #[test]
    fn rejects_noncanonical_local_inputs_and_burns_material() {
        let context = Context {
            plan: [1; 32],
            session: [2; 32],
            operation: [3; 32],
            first_tensor_index: 0,
        };
        let ([mut party, _peer], _) = issue_centered_lift(127, 3, 2, context).unwrap();
        assert_eq!(party.start(127).unwrap_err(), Error::Domain);
        assert!(party.start(0).is_err());
    }
}
