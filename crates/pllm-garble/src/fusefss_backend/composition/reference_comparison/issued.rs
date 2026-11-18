//! Inactive private issuer boundary. Logical typed slots, not physical storage,
//! SourceWork, source authority, authentication, or a Compiler admission bridge.
use super::*;

struct IssuedBinding {
    request: PreparationRequest,
    step: Context,
}
struct IssuedRecord<'a> {
    // Declaration order retires native packet before binding and metadata cover.
    packet: MaterialPacket<'a>,
    binding: IssuedBinding,
    cover: Lease<'a>,
}
struct RecordQuote { record: usize, staging: usize, total: usize }
type RR<'a> = Result<IssuedRecord<'a>, Error>;
type PairR<'a> = Result<[IssuedRecord<'a>; 2], Error>;

// Caller must already hold entry_quote() on this original budget through the
// returned Result's cleanup. Only cfg(test) callers exist in this first cut.
fn issue_records<'a>(plan: &Plan<'a>, request: &PreparationRequest,
    budget: &'a Budget) -> PairR<'a> {
    let qr = record_quote();
    let q = match qr { Ok(value) => value, Err(error) => return Err(error) };
    let admission = budget.reserve(q.total);
    let cover = match admission { Ok(value) => value, Err(error) => return Err(error) };
    let mut stage = cover;
    let ls = stage.split(q.record);
    let left_cover = match ls { Ok(value) => value, Err(error) => return Err(error) };
    let rs = stage.split(q.record);
    let right_cover = match rs { Ok(value) => value, Err(error) => return Err(error) };
    let issued = issue_reference(plan, request, budget);
    let pair = match issued { Ok(value) => value, Err(error) => return Err(error) };
    let [left_material, right_material] = pair;
    let lr = make_record(left_material, request, left_cover);
    let left = match lr { Ok(value) => value, Err(error) => return Err(error) };
    let rr = make_record(right_material, request, right_cover);
    let right = match rr { Ok(value) => value, Err(error) => return Err(error) };
    let result = Ok([left, right]);
    drop(stage);
    result
}

fn make_record<'a>(material: Material<'a>, template: &PreparationRequest,
    cover: Lease<'a>) -> RR<'a> {
    let step = Context { plan: material.plan, operation: material.operation,
        ..template.base };
    let pc = material.pc;
    let role = material.role;
    let exported = material.export_packet();
    let packet = match exported { Ok(value) => value, Err(error) => return Err(error) };
    let nonce = packet.nonce();
    let request = PreparationRequest { base: template.base,
        provenance: template.provenance, pc, role, nonce };
    let binding = IssuedBinding { request, step };
    let result = Ok(IssuedRecord { packet, binding, cover });
    result
}

// Pure checked layout queries: locals excluded, production receives NOT excluded.
// Actual whole Rust types include padding; no ABI constants or field-size sums.
fn record_quote() -> Res<RecordQuote> {
    let record = size_of::<IssuedRecord<'_>>();
    let factory = rows(&[
        r!(1, Lease<'_>), // stage
        r!(4, &mut Lease<'_>), r!(4, usize), r!(4, Res<Lease<'_>>),
        r!(4, Lease<'_>), r!(2, Error), // split call/receive/match rows
        r!(2, Option<usize>), r!(2, Res<usize>),
        r!(4, &&Budget), r!(4, &Budget), r!(2, Lease<'_>), // concrete split/share
        r!(1, &Plan<'_>), r!(1, &PreparationRequest), r!(1, &Budget),
        r!(1, Res<[Material<'_>; 2]>), r!(2, [Material<'_>; 2]),
        r!(2, Material<'_>), r!(1, Error), // issue_reference Rx and extraction
        r!(2, &PreparationRequest), r!(2, Material<'_>), r!(2, Lease<'_>),
        r!(2, RR<'_>), r!(4, IssuedRecord<'_>), r!(2, Error),
        r!(1, PairR<'_>), // intentional named-result duplicate while D lives
    ])?;
    let helper = rows(&[
        r!(1, Material<'_>), r!(1, &PreparationRequest), r!(1, Lease<'_>),
        r!(1, Context), r!(1, usize), r!(1, u8),
        r!(1, Material<'_>), // export receiver; existing A still pays export Tx/body
        r!(1, Res<MaterialPacket<'_>>), r!(2, MaterialPacket<'_>), r!(1, Error),
        r!(2, &MaterialPacket<'_>), r!(3, [u8; 32]),
        r!(1, Result<[u8; 32], core::array::TryFromSliceError>),
        r!(2, &[u8]), r!(1, core::ops::Range<usize>),
        r!(1, PreparationRequest), r!(1, IssuedBinding),
        r!(2, RR<'_>), r!(1, IssuedRecord<'_>),
    ])?;
    let staging = add(factory, row(2, helper)?)?;
    let total = rows(&[(2, record), (1, staging)])?;
    Ok(RecordQuote { record, staging, total })
}

fn entry_quote() -> Res<usize> {
    rows(&[
        r!(2, &Plan<'_>), r!(2, &PreparationRequest), r!(2, &Budget),
        r!(2, Res<RecordQuote>), r!(2, RecordQuote),
        r!(2, &Budget), r!(2, usize),
        r!(2, Res<Lease<'_>>), r!(2, Lease<'_>), r!(2, Error),
        r!(2, PairR<'_>), // entry Tx/caller Rx, including pre-stage refusal
        r!(1, PairR<'_>), // E-prime: named result survives explicit drop(stage)
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    // All fixture/guard bootstrap, request construction and extra test forwarding
    // below are TEST SCAFFOLDING, not production entry or Compiler caller proof.
    fn plan(budget: &Budget) -> Plan<'_> {
        let mut b = Builder::new([7; 32], b"issued-record", &[5], budget).unwrap();
        b.constant(5, 0).unwrap();
        let bit = b.reference_comparison(0, false, 7).unwrap();
        b.finish(&[bit.0]).unwrap()
    }
    fn request() -> PreparationRequest {
        PreparationRequest {
            base: Context { plan: [11; 32], session: [12; 32],
                operation: [13; 32], first_tensor_index: 7 },
            provenance: tc::Provenance { source_digest: [71; 32], profile_digest: [72; 32] },
            pc: 1, role: 1, nonce: [99; 32],
        }
    }
    fn assert_context(actual: Context, expected: Context) {
        assert_eq!(actual.plan, expected.plan);
        assert_eq!(actual.operation, expected.operation);
        assert_eq!(actual.session, expected.session);
        assert_eq!(actual.first_tensor_index, expected.first_tensor_index);
    }

    // Independent source-site oracle: enumerate identities per invocation, not
    // production row coefficients. No r!, rows(), or production quote inputs.
    macro_rules! census {
        ($($t:ty),* $(,)?) => {
            [$(size_of::<$t>()),*].into_iter()
                .try_fold(0usize, usize::checked_add).unwrap()
        };
    }
    fn oracle() -> (usize, usize, usize, usize) {
        let split = census![
            &mut Lease<'_>, &mut Lease<'_>, usize, usize, // call/callee
            Res<Lease<'_>>, Res<Lease<'_>>, Lease<'_>, Lease<'_>, Error,
            Option<usize>, Res<usize>, // checked_sub / ok_or
            &&Budget, &&Budget, &Budget, &Budget, Lease<'_>, // share + constructed return
        ];
        let issue = census![
            &Plan<'_>, &PreparationRequest, &Budget, // forwarding into existing I
            Res<[Material<'_>; 2]>, [Material<'_>; 2], [Material<'_>; 2], Error,
            Material<'_>, Material<'_>, // destructured pair
        ];
        let make_call = census![
            Material<'_>, &PreparationRequest, Lease<'_>, // forwarding
            RR<'_>, IssuedRecord<'_>, IssuedRecord<'_>, Error, // Rx / named / value
        ];
        let factory = census![Lease<'_>, PairR<'_>]
            .checked_add(split.checked_add(split).unwrap()).unwrap()
            .checked_add(issue).unwrap()
            .checked_add(make_call.checked_add(make_call).unwrap()).unwrap();
        let helper = census![
            Material<'_>, &PreparationRequest, Lease<'_>, // parameters
            Context, usize, u8, Material<'_>, // step/pc/role/export forwarding
            Res<MaterialPacket<'_>>, MaterialPacket<'_>, MaterialPacket<'_>, Error,
            &MaterialPacket<'_>, &MaterialPacket<'_>, // nonce receiver/callee
            [u8; 32], [u8; 32], [u8; 32], // nonce Tx/Rx/named
            Result<[u8; 32], core::array::TryFromSliceError>,
            &[u8], &[u8], core::ops::Range<usize>, // imported nonce body controls
            PreparationRequest, IssuedBinding, // immutable metadata assembly
            RR<'_>, RR<'_>, IssuedRecord<'_>, // named result / Tx / construction
        ];
        let entry = census![
            &Plan<'_>, &PreparationRequest, &Budget, // caller forwarding
            &Plan<'_>, &PreparationRequest, &Budget, // callee parameters
            Res<RecordQuote>, Res<RecordQuote>, RecordQuote, RecordQuote,
            &Budget, &Budget, usize, usize, // reserve receiver/amount
            Res<Lease<'_>>, Res<Lease<'_>>, Lease<'_>, Lease<'_>, Error, Error,
            PairR<'_>, PairR<'_>, // factory return / caller Rx
            PairR<'_>, // post-stage named result, NOT subtracted from F
        ];
        (size_of::<IssuedRecord<'_>>(), factory, helper, entry)
    }

    // Separate worker Bi prepayment of this test bridge's caller/control rows;
    // existing layout_quote().retained independently funds prepare/import bodies.
    // No credit from issuer Bd or its record cover. Test-only, not a public fee.
    fn worker_scope() -> usize {
        census![
            PreparationRequest, &PreparationRequest, &Plan<'_>, &Budget,
            Res<PreparedImporter<'_>>, PreparedImporter<'_>, Error,
            &mut ImportGuard<'_>, &[u8], Res<Material<'_>>, Material<'_>, Error,
        ]
    }

    #[test]
    fn issued_record_actual_pair_nonce() {
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let p = plan(&budget);
        let baseline = budget.used_bytes();
        let entry = budget.reserve(entry_quote().unwrap()).unwrap();
        let req = request();
        let result = issue_records(&p, &req, &budget);
        match result {
            Ok(pair) => {
                assert_eq!(pair[0].binding.request.nonce, pair[1].binding.request.nonce);
                assert_ne!(pair[0].binding.request.nonce, req.nonce);
                for (role, record) in pair.iter().enumerate() {
                    assert_eq!(record.binding.request.role, role as u8);
                    assert_eq!(record.binding.request.pc, req.pc);
                    assert_eq!(record.binding.request.provenance, req.provenance);
                    assert_eq!(record.binding.request.nonce, record.packet.nonce());
                    assert_eq!(record.packet.as_bytes()[8], 6);
                    assert_eq!(record.packet.as_bytes()[9], role as u8);
                    assert_context(record.binding.request.base, req.base);
                    assert_context(record.binding.step, p.step_context(req.base, req.pc));
                    assert_eq!(record.cover.bytes, size_of::<IssuedRecord<'_>>());
                    assert!(std::ptr::eq(record.cover.budget, &budget));
                }
                drop(pair);
            }
            Err(error) => panic!("fresh issuance: {error:?}"),
        }
        assert_eq!(budget.used_bytes(), baseline + entry.bytes);
        drop(entry);
        drop(p);
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn issued_record_derived_context_once() {
        let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let guards = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let dp = plan(&dealer);
        let wp = plan(&worker);
        assert_eq!(dp.digest(), wp.digest());
        let mut correct = ImportGuard::new(1, &guards).unwrap();
        let mut doubled = ImportGuard::new(1, &guards).unwrap();
        let bridge = worker.reserve(worker_scope()).unwrap();
        let worker_baseline = worker.used_bytes();
        let entry = dealer.reserve(entry_quote().unwrap()).unwrap();
        let req = request();
        match issue_records(&dp, &req, &dealer) {
            Ok(pair) => {
                let record = &pair[0];
                let prepared = prepare_import(&wp, &record.binding.request, &worker).unwrap();
                assert_context(prepared.binding.context, record.binding.step);
                drop(prepared.import_bytes(record.packet.as_bytes(), &mut correct).unwrap());
                let wrong = PreparationRequest { base: record.binding.step,
                    provenance: record.binding.request.provenance,
                    pc: record.binding.request.pc, role: record.binding.request.role,
                    nonce: record.binding.request.nonce };
                // Preparation has no packet: it derives once but cannot detect
                // this wrong base. Separate native context validation rejects it.
                let prepared = prepare_import(&wp, &wrong, &worker).unwrap();
                assert_ne!(prepared.binding.context.operation, record.binding.step.operation);
                assert!(matches!(prepared.import_bytes(record.packet.as_bytes(), &mut doubled),
                    Err(Error::Context)));
                let prepared = prepare_import(&wp, &record.binding.request, &worker).unwrap();
                assert!(matches!(prepared.import_bytes(record.packet.as_bytes(), &mut doubled),
                    Err(Error::Consumed)));
                assert_eq!(worker.used_bytes(), worker_baseline);
                drop(pair);
            }
            Err(error) => panic!("fresh issuance: {error:?}"),
        }
        drop(entry);
        drop((bridge, correct, doubled, dp, wp));
        assert_eq!((dealer.used_bytes(), worker.used_bytes(), guards.used_bytes()), (0, 0, 0));
    }

    #[test]
    fn issued_record_metadata_exact_short_live() {
        let (r, f, h, e_prime) = oracle();
        let q = record_quote().unwrap();
        let d = f.checked_add(h.checked_add(h).unwrap()).unwrap();
        assert_eq!((q.record, q.staging, q.total),
            (r, d, r.checked_add(r).unwrap().checked_add(d).unwrap()));
        assert_eq!(entry_quote().unwrap(), e_prime);
        for short in [true, false] {
            let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let p = plan(&budget);
            let other = budget.reserve(123).unwrap();
            let baseline = budget.used_bytes(); // Plan AND unrelated live owner
            let entry = budget.reserve(e_prime).unwrap();
            let req = request();
            let headroom = q.total - usize::from(short);
            let held = budget.reserve(MAX_ALLOCATION_BYTES - budget.used_bytes() - headroom).unwrap();
            let before = budget.used_bytes();
            let updates = budget.test_accounting_updates();
            budget.fail_after.store(1, Ordering::SeqCst);
            match issue_records(&p, &req, &budget) {
                Err(error) => assert_eq!(error, Error::Resource),
                Ok(pair) => { drop(pair); panic!("metadata alone cannot pay native issuance"); }
            }
            // One-short refuses outer metadata; exact admits/splits it, then
            // existing 2A+I refuses. Neither reaches native allocation/entropy.
            assert_eq!(budget.fail_after.load(Ordering::SeqCst), 1);
            budget.fail_after.store(-1, Ordering::SeqCst);
            assert_eq!(budget.used_bytes(), before);
            assert_eq!(budget.test_accounting_updates() - updates, if short { 0 } else { 4 });
            drop(held);
            assert_eq!(budget.used_bytes(), baseline + entry.bytes);
            drop(entry);
            drop((other, p));
            assert_eq!(budget.used_bytes(), 0);
        }
    }

    #[test]
    fn issued_record_second_export_failure_retires_first() {
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let p = plan(&budget);
        let baseline = budget.used_bytes();
        let entry = budget.reserve(entry_quote().unwrap()).unwrap();
        let req = request();
        let before = budget.used_bytes();
        // SOURCE-DERIVED, NOT EXECUTED: empty heap owners (2), Work buffers
        // (4), compact issuance admissions (2), first wire packet (1). The next
        // allocation is second wire packet. reserve/split/upgrade don't call
        // allocation(). Existing wire/adapter export preserves Error::Allocation.
        budget.fail_after.store(9, Ordering::SeqCst);
        let result = issue_records(&p, &req, &budget);
        assert_eq!(budget.fail_after.load(Ordering::SeqCst), 0);
        budget.fail_after.store(-1, Ordering::SeqCst);
        match result {
            Err(error) => assert_eq!(error, Error::Allocation),
            Ok(pair) => { drop(pair); panic!("second export must fail; diagnose counter trace"); }
        }
        // Budget/source-cleanup observation ONLY; not physical drop/wipe probes.
        assert_eq!(budget.used_bytes(), before);
        assert_eq!(before, baseline + entry.bytes);
        drop(entry);
        drop(p);
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn issued_record_outlives_factory() {
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let p = plan(&budget);
        let baseline = budget.used_bytes();
        let q = record_quote().unwrap();
        let (left, right) = {
            let entry = budget.reserve(entry_quote().unwrap()).unwrap();
            let req = request();
            let result = issue_records(&p, &req, &budget);
            let pair = match result {
                Ok(pair) => pair,
                Err(error) => panic!("fresh issuance: {error:?}"),
            };
            // Result match/staging retired before E-prime. Extra pair/tuple
            // forwarding is test scaffolding; each record retains its own R.
            drop(entry);
            let [left, right] = pair;
            (left, right)
        };
        let left_packet = MaterialPacket::owned_reservation_bytes(left.packet.capacity_bytes()).unwrap();
        let right_packet = MaterialPacket::owned_reservation_bytes(right.packet.capacity_bytes()).unwrap();
        assert_eq!(budget.used_bytes(), baseline + 2 * q.record + left_packet + right_packet);
        assert_eq!((left.cover.bytes, right.cover.bytes), (q.record, q.record));
        assert_ne!(&left.cover as *const _, &right.cover as *const _);
        // Actual existing export geometry, not a pair-issue-only peak assertion.
        let transport = p.step_transport_resources(1).unwrap();
        let n = tc::native_heap_safe_resources(tc::Spec {
            input_bits: 5, signed: false, threshold: 7 }).unwrap();
        assert_eq!(transport.export_overlap_bytes, layout_quote().unwrap().retained + n.export_bytes);
        assert_eq!(left.packet.capacity_bytes(), n.native.packet_bytes);
        assert_eq!(right.packet.capacity_bytes(), n.native.packet_bytes);
        drop(left);
        assert_eq!(budget.used_bytes(), baseline + q.record + right_packet);
        assert_eq!(right.binding.request.role, 1);
        drop(p); // records also do not borrow immutable Plan storage
        assert_eq!(budget.used_bytes(), q.record + right_packet);
        drop(right);
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn issued_record_native_claim_boundary() {
        let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let guards = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let dp = plan(&dealer);
        let wp = plan(&worker);
        assert_eq!(dp.digest(), wp.digest());
        let mut guard = ImportGuard::new(2, &guards).unwrap();
        let bridge = worker.reserve(worker_scope()).unwrap();
        let worker_baseline = worker.used_bytes();
        let entry = dealer.reserve(entry_quote().unwrap()).unwrap();
        let req = request();
        match issue_records(&dp, &req, &dealer) {
            Ok(pair) => {
                let record = &pair[0];
                // Pre-input selection refusal cannot claim. Request copy is
                // separately prepaid on Bi, never charged to issuer's R.
                let bad = PreparationRequest { base: record.binding.request.base,
                    provenance: record.binding.request.provenance, pc: 0,
                    role: record.binding.request.role, nonce: record.binding.request.nonce };
                assert!(matches!(prepare_import(&wp, &bad, &worker), Err(Error::Domain)));
                let prepared = prepare_import(&wp, &record.binding.request, &worker).unwrap();
                assert_context(prepared.binding.context, record.binding.step);
                let bytes = record.packet.as_bytes();
                // Borrow malformed slice; no extra secret byte clone or fake guard.
                assert!(matches!(prepared.import_bytes(&bytes[..bytes.len() - 1], &mut guard),
                    Err(Error::Context)));
                assert_eq!(worker.used_bytes(), worker_baseline);
                let prepared = prepare_import(&wp, &record.binding.request, &worker).unwrap();
                assert!(matches!(prepared.import_bytes(bytes, &mut guard), Err(Error::Consumed)));
                // Same pair nonce, OTHER selected role: distinct native claim.
                let record = &pair[1];
                let prepared = prepare_import(&wp, &record.binding.request, &worker).unwrap();
                drop(prepared.import_bytes(record.packet.as_bytes(), &mut guard).unwrap());
                let prepared = prepare_import(&wp, &record.binding.request, &worker).unwrap();
                assert!(matches!(prepared.import_bytes(record.packet.as_bytes(), &mut guard),
                    Err(Error::Consumed)));
                assert_eq!(worker.used_bytes(), worker_baseline);
                drop(pair);
            }
            Err(error) => panic!("fresh issuance: {error:?}"),
        }
        drop(entry);
        drop((bridge, guard, dp, wp));
        assert_eq!((dealer.used_bytes(), worker.used_bytes(), guards.used_bytes()), (0, 0, 0));
    }

    #[test]
    fn issued_record_legacy_isolation() {
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let p = plan(&budget);
        let old_layout = layout_quote().unwrap();
        let old_step = p.step_transport_resources(1).unwrap();
        let old_digest = p.digest();
        let mut b = Builder::new([7; 32], b"issued-record-legacy", &[5], &budget).unwrap();
        let bit = b.lt_unsigned_xor(0, 7).unwrap();
        let legacy = b.finish(&[bit.0]).unwrap();
        assert_eq!(legacy.stored_lookup_chunks(), 0);
        let legacy_digest = legacy.digest();
        let legacy_step = legacy.step_transport_resources(0).unwrap();
        let entry = budget.reserve(entry_quote().unwrap()).unwrap();
        let req = request();
        assert!(matches!(p.issue_step(req.pc, req.base), Err(Error::Domain)));
        match issue_records(&p, &req, &budget) {
            Ok(pair) => drop(pair),
            Err(error) => panic!("fresh issuance: {error:?}"),
        }
        drop(entry);
        assert_eq!(p.digest(), old_digest);
        assert_eq!(p.step_transport_resources(1).unwrap(), old_step);
        let now = layout_quote().unwrap();
        assert_eq!((now.retained, now.dealer, now.runtime, now.frame, now.output),
            (old_layout.retained, old_layout.dealer, old_layout.runtime, old_layout.frame, old_layout.output));
        assert_eq!(legacy.digest(), legacy_digest);
        assert_eq!(legacy.step_transport_resources(0).unwrap(), legacy_step);
        let [left, right] = legacy.issue_step(0, req.base).unwrap();
        let left = left.export_packet().unwrap();
        let right = right.export_packet().unwrap();
        assert_ne!(left.as_bytes()[8], 6);
        assert_eq!(left.nonce(), right.nonce());
        drop((left, right, legacy, p));
        assert_eq!(budget.used_bytes(), 0);
        // Existing adapter's eighteen tests/goldens remain separate evidence.
        // No public registration, wire, quote identifier or source cap changed.
    }
}
