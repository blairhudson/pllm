use super::*;
use std::sync::atomic::Ordering;

fn context() -> Context {
    Context { plan: [1; 32], session: [2; 32], operation: [3; 32], first_tensor_index: 7 }
}
fn request(pc: usize, role: u8, nonce: [u8; 32]) -> PreparationRequest {
    PreparationRequest { base: context(), provenance: tc::Provenance {
        source_digest: [7; 32], profile_digest: [8; 32],
    }, pc, role, nonce }
}
fn plan(budget: &Budget) -> Plan<'_> {
    let mut b = Builder::new([7; 32], b"reference-adapter", &[5], budget).unwrap();
    b.constant(5, 0).unwrap();
    let q = b.reference_comparison(0, false, 7).unwrap();
    b.finish(&[q.0]).unwrap()
}
fn packet<'a>(p: &Plan<'a>, budget: &'a Budget) -> MaterialPacket<'a> {
    let issued = issue_reference(p, &request(1, 0, [99; 32]), budget);
    let [a, b] = issued.unwrap();
    drop(b);
    a.export_packet().unwrap()
}
fn filler(budget: &Budget, headroom: usize) -> Lease<'_> {
    budget.reserve(MAX_ALLOCATION_BYTES - budget.used_bytes() - headroom).unwrap()
}

// Independent test-only instruction census; never used by production dispatch.
fn assert_census(code: &[Instruction], tables: &[TableOwner<'_>], raw: usize) -> usize {
    let reference = code.iter().any(|i| matches!(i, Instruction::ReferenceComparison(..)));
    let chunks = code.iter().map(|i| match i {
        Instruction::Lookup(_, table) => tables[*table].resources(1).unwrap().chunks_per_lane,
        _ => 0,
    }).sum::<usize>();
    assert!(chunks < MAX_WORK);
    assert_eq!(raw, if reference { REFERENCE_MODE_TAG | chunks } else { chunks });
    chunks
}

// Test oracle uses actual types, independent of production r!/rows/query helpers.
macro_rules! slots {
    ($($n:literal => $t:ty),* $(,)?) => {
        [$(($n as usize, size_of::<$t>())),*].into_iter().fold(0usize,
            |sum, (count, bytes)| sum.checked_add(count.checked_mul(bytes).unwrap()).unwrap())
    };
}

#[test]
fn reference_adapter_domains_and_legacy_endpoint_unchanged() {
    for k in [1, 5, 50] {
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let half = 1i64 << (k - 1);
        let mut b = Builder::new([7; 32], b"reference-domain", &[k], &budget).unwrap();
        assert!(b.lt_signed_xor(0, half).is_err());
        assert_census(&b.code, &b.tables, b.lookup_chunks);
        let q = b.reference_comparison(0, true, half).unwrap();
        assert_census(&b.code, &b.tables, b.lookup_chunks);
        assert_eq!(b.registers[q.0].bits, 1);
        assert_eq!(b.registers[q.0].domain, Domain::Xor);
        assert!(b.reference_comparison(q.0, false, 1).is_err());
        assert!(b.reference_comparison(0, true, half + 1).is_err());
        assert!(b.reference_comparison(0, true, -half - 1).is_err());
        assert!(b.reference_comparison(0, false, 1i64 << k).is_ok());
        assert!(b.reference_comparison(0, false, (1i64 << k) + 1).is_err());
        assert!(b.reference_comparison(0, false, -1).is_err());
        assert_census(&b.code, &b.tables, b.lookup_chunks);
        let yes = b.constant(50, 17).unwrap();
        let no = b.constant(50, 23).unwrap();
        assert!(matches!(b.select(q.0, yes, no), Err(Error::Domain)));
        let bit5 = b.b2a(q, 5).unwrap();
        assert!(matches!(b.select(bit5, yes, no), Err(Error::Domain)));
        let bit50 = b.b2a(q, 50).unwrap();
        assert!(b.select(bit50, yes, no).is_ok());
        drop(b);
        assert_eq!(budget.used_bytes(), 0);
    }
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    for k in [0, 51] {
        assert!(Builder::new([7; 32], b"reference-domain", &[k], &budget).is_err());
    }
    // V1 typed encoding selects exactly the private key/mask census, not legacy.
    assert_eq!(format!("{:?}", Instruction::ReferenceComparison(0, false, 7)),
        "ReferenceComparison(0, false, 7)");
    let spec = tc::Spec { input_bits: 50, signed: true, threshold: 1i64 << 49 };
    let cost = reference_cost(spec).unwrap();
    assert_eq!((cost.private_bytes_total, cost.frame_bytes, cost.work), (2664, 88, 100));
    let p = plan(&budget);
    assert_eq!(p.stored_lookup_chunks(), assert_census(&p.code, &p.tables, p.lookup_chunks));
    let mut expected = Sha256::new();
    expected.update(b"pllm.fusefss.scalar-composition.typed-debug.v1\0");
    expected.update([7; 32]);
    expected.update((b"reference-adapter".len() as u64).to_le_bytes());
    expected.update(b"reference-adapter");
    expected.update(1u64.to_le_bytes());
    expected.update([5]);
    expected.update(b"Constant(0)Register { bits: 5, domain: Bit }");
    expected.update(b"ReferenceComparison(0, false, 7)Register { bits: 1, domain: Xor }");
    expected.update(b"outputs\0");
    expected.update(1u64.to_le_bytes());
    expected.update(2u64.to_le_bytes());
    let digest: [u8; 32] = expected.finalize().into();
    assert_eq!(p.digest(), digest);
    drop(p);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn reference_prepare_admission_precedes_binding_and_claim() {
    let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let guards = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let dp = plan(&dealer);
    let wp = plan(&worker);
    let q = layout_quote().unwrap();
    let unrelated = worker.reserve(123).unwrap();
    let u0 = worker.used_bytes();
    let source = packet(&dp, &dealer);
    let bad = request(usize::MAX, 2, source.nonce());
    let held = filler(&worker, q.retained - 1);
    let used = worker.used_bytes();
    assert!(matches!(prepare_import(&wp, &bad, &worker), Err(Error::Resource)));
    assert_eq!(worker.used_bytes(), used);
    drop(held);
    let req = request(1, 0, source.nonce());
    let held = filler(&worker, q.retained);
    let before = worker.used_bytes();
    let prepared = prepare_import(&wp, &req, &worker).unwrap();
    assert_eq!(worker.used_bytes(), before + q.retained);
    drop(prepared);
    assert_eq!(worker.used_bytes(), before);
    drop(held);
    assert_eq!(worker.used_bytes(), u0);
    let mut guard = ImportGuard::new(1, &guards).unwrap();
    drop(prepare_import(&wp, &req, &worker).unwrap().import_packet(source, &mut guard).unwrap());
    drop(guard);
    assert_eq!(worker.used_bytes(), u0);
    // Invalid public preparation cannot touch a packet or claim.
    for kind in 0..4 {
        let source = packet(&dp, &dealer);
        let mut req = request(1, 0, source.nonce());
        if kind == 0 { req.role = 2; }
        if kind == 1 { req.pc = 0; }
        if kind == 2 { req.base.first_tensor_index = u64::MAX; }
        let other = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let destination = if kind == 3 { &other } else { &worker };
        assert!(prepare_import(&wp, &req, destination).is_err());
        assert_eq!(worker.used_bytes(), u0);
        assert_eq!(other.used_bytes(), 0);
        let mut guard = ImportGuard::new(1, &guards).unwrap();
        let prepared = prepare_import(&wp, &request(1, 0, source.nonce()), &worker).unwrap();
        let imported = prepared.import_bytes(source.as_bytes(), &mut guard).unwrap();
        drop(imported);
        assert_eq!(worker.used_bytes(), u0);
    }
    for lanes in [1, 2] {
        let source = packet(&dp, &dealer);
        let mut b = Builder::new([7; 32], b"legacy-tensor-refusal", &[5], &worker).unwrap();
        let c = b.constant(5, 1).unwrap();
        let tensor = b.finish(&[c]).unwrap().repeat_tensor(lanes).unwrap();
        assert!(tensor.lanes > 0);
        let baseline = worker.used_bytes();
        let mut guard = ImportGuard::new(1, &guards).unwrap();
        let req = request(0, 0, source.nonce());
        assert!(matches!(prepare_import(&tensor, &req, &worker), Err(Error::Unsupported)));
        assert_eq!(worker.used_bytes(), baseline);
        assert!(matches!(issue_reference(&tensor, &req, &worker), Err(Error::Unsupported)));
        assert_eq!(worker.used_bytes(), baseline);
        let prepared = prepare_import(&wp, &request(1, 0, source.nonce()), &worker).unwrap();
        drop(prepared.import_bytes(source.as_bytes(), &mut guard).unwrap());
        assert_eq!(worker.used_bytes(), baseline);
    }
    drop((unrelated, dp, wp));
    assert_eq!(dealer.used_bytes(), 0);
    assert_eq!(worker.used_bytes(), 0);
    assert_eq!(guards.used_bytes(), 0);
}

#[test]
fn reference_native_one_claim_postclaim_failures_and_replay() {
    for bytes in [false, true] {
        for kind in 0..7 {
            let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let guards = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            {
            let dp = plan(&dealer);
            let wp = plan(&worker);
            let mut guard = ImportGuard::new(1, &guards).unwrap();
            let mut req = request(1, 0, [0; 32]);
            let source = if kind == 5 {
                let mut b = Builder::new([7; 32], b"legacy-kind", &[5], &dealer).unwrap();
                let bit = b.lt_unsigned_xor(0, 7).unwrap();
                let legacy = b.finish(&[bit.0]).unwrap();
                let [a, b] = legacy.issue_step(0, context()).unwrap();
                drop(b);
                a.export_packet().unwrap()
            } else { packet(&dp, &dealer) };
            req.nonce = source.nonce();
            if kind == 1 { req.role = 1; }
            if kind == 2 { req.base.session[0] ^= 1; }
            if kind == 3 { req.nonce[0] ^= 1; }
            let original: Vec<_> = source.as_bytes().to_vec();
            let nonce = req.nonce;
            let prepared = prepare_import(&wp, &req, &worker).unwrap();
            let held = if kind == 6 { Some(filler(&worker, 0)) } else { None };
            let imported = if bytes {
                let slice = if kind == 4 { &original[..original.len() - 1] } else { &original };
                prepared.import_bytes(slice, &mut guard)
            } else {
                let input = if kind == 4 {
                    MaterialPacket::from_bytes(&original[..original.len() - 1], &dealer).unwrap()
                } else { source };
                prepared.import_packet(input, &mut guard)
            };
            drop(held);
            if kind == 0 {
                drop(imported.unwrap()); // capacity-one guard proves a single native claim
            } else {
                assert!(imported.is_err());
                let mut engine = wp.runtime(req.role, context(), &[0]).unwrap();
                assert!(matches!(engine.poll().unwrap(), Event::NeedMaterial { pc: 1 }));
                assert!(engine.feed_result(imported).is_err());
                assert!(engine.is_consumed());
                assert!(engine.poll().is_err());
                assert!(engine.advance(&[]).is_err());
                assert!(engine.feed_result(Err(Error::Context)).is_err());
            }
            // SAME selected role/nonce, even when the packet's true nonce differed.
            req.nonce = nonce;
            let prepared = prepare_import(&wp, &req, &worker).unwrap();
            assert!(matches!(prepared.import_bytes(&original, &mut guard), Err(Error::Consumed)));
            assert_eq!(worker.used_bytes(), wp.resources.plan_reservation_bytes);
            }
            assert_eq!((dealer.used_bytes(), worker.used_bytes(), guards.used_bytes()), (0, 0, 0));
        }
    }
    // Owned packet on separate Bp; set index 3 ONLY immediately before packet import.
    let bp = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let bi = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let gb = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let dp = plan(&bp);
    let wp = plan(&bi);
    let source = packet(&dp, &bp);
    let copy = source.as_bytes().to_vec();
    let req = request(1, 0, source.nonce());
    let mut guard = ImportGuard::new(1, &gb).unwrap();
    let prepared = prepare_import(&wp, &req, &bi).unwrap();
    bi.fail_after.store(3, Ordering::SeqCst);
    let imported = prepared.import_packet(source, &mut guard);
    bi.fail_after.store(-1, Ordering::SeqCst);
    assert!(matches!(imported, Err(Error::Allocation)));
    assert_eq!(bi.used_bytes(), wp.resources.plan_reservation_bytes);
    let prepared = prepare_import(&wp, &req, &bi).unwrap();
    assert!(matches!(prepared.import_bytes(&copy, &mut guard), Err(Error::Consumed)));
    drop((dp, wp, guard));
    assert_eq!((bp.used_bytes(), bi.used_bytes(), gb.used_bytes()), (0, 0, 0));
}

#[test]
fn reference_actual_admission_boundaries_and_live_headroom() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let p = plan(&budget);
    let q = layout_quote().unwrap();
    let preparation = slots![1 => &Plan<'_>, 1 => &PreparationRequest, 1 => &Budget,
        1 => LayoutQuote, 1 => Result<LayoutQuote, Error>, 2 => Result<Lease<'_>, Error>,
        1 => Lease<'_>, 1 => PreparationStage<'_>, 1 => Binding,
        1 => PreparedImporter<'_>, 2 => Error, 2 => Result<PreparedImporter<'_>, Error>,
        1 => Lease<'_>, 1 => Binding, 1 => Error];
    let selection = slots![1 => &Plan<'_>, 1 => &PreparationRequest, 1 => &Budget,
        2 => &Budget, 1 => bool, 2 => Result<Instruction, Error>, 1 => Instruction,
        1 => Value, 1 => bool, 1 => i64, 2 => Result<Register, Error>, 1 => Register,
        1 => tc::Spec, 1 => Result<tc::NativeHeapSafeResources, Error>,
        1 => tc::NativeHeapSafeResources, 1 => Option<u64>, 1 => Binding,
        3 => Error, 2 => Result<Binding, Error>, 1 => Instruction, 1 => Register,
        1 => tc::NativeHeapSafeResources,
        // Actual semantic instruction/register accessor receiver + self slots.
        4 => &Plan<'_>, 2 => usize, 1 => Option<&Instruction>,
        1 => Option<Instruction>, 1 => Option<&Register>, 1 => Option<Register>];
    // Hctx: caller receiver AND callee self, not one normalized projection.
    let hctx = slots![2 => &Plan<'_>, 1 => Context, 1 => usize, 2 => Context,
        8 => Sha256, 1 => sha2::digest::Output<Sha256>, 1 => [u8; 32],
        2 => [u8; 8], 1 => u64];
    let import = slots![1 => PreparedImporter<'_>, 1 => &mut ImportGuard<'_>,
        1 => Result<H<'_>, Error>, 1 => H<'_>, 1 => Error, 1 => Adapter<'_>,
        1 => Primitive<'_>, 1 => Material<'_>, 2 => Result<Material<'_>, Error>, 1 => H<'_>];
    let integration = slots![1 => &mut Runtime<'_, '_>, 1 => Result<Event<'_>, Error>,
        1 => PreparedImporter<'_>, 1 => Error];
    let export = slots![2 => Adapter<'_>, 1 => ExportStage<'_>, 1 => &mut H<'_>,
        1 => Result<tc::Material<'_>, Error>, 1 => tc::Material<'_>,
        1 => Result<MaterialPacket<'_>, Error>, 1 => MaterialPacket<'_>,
        1 => Result<MaterialPacket<'_>, Error>, 2 => Result<MaterialPacket<'_>, Error>,
        2 => Error, 1 => tc::Material<'_>, 1 => MaterialPacket<'_>];
    let online = slots![4 => &mut Adapter<'_>, 2 => &mut H<'_>, 1 => u64,
        1 => &[u8], 1 => Result<Frame<'_>, Error>, 2 => Result<Frame<'_>, Error>,
        1 => Result<Output<'_>, Error>, 1 => Output<'_>, 1 => Error,
        1 => PrimitiveEvent<'_>, 2 => Result<PrimitiveEvent<'_>, Error>, 1 => Output<'_>];
    let retained = preparation + selection + hctx + import
        + size_of::<MaterialPacket<'_>>().max(size_of::<&[u8]>()) + integration + export + online;
    let issue = slots![1 => &Plan<'_>, 1 => &PreparationRequest, 1 => &Budget,
        1 => LayoutQuote, 1 => Result<LayoutQuote, Error>, 1 => usize, 1 => Result<usize, Error>,
        2 => Result<Lease<'_>, Error>, 1 => Lease<'_>, 1 => PreparationStage<'_>,
        1 => Binding, 4 => Result<Lease<'_>, Error>, 2 => &mut Lease<'_>, 2 => Lease<'_>,
        1 => Result<[H<'_>; 2], Error>, 1 => [H<'_>; 2], 2 => H<'_>,
        2 => Adapter<'_>, 2 => Primitive<'_>, 2 => Material<'_>,
        1 => Result<[Material<'_>; 2], Error>, 2 => Result<[Material<'_>; 2], Error>,
        7 => Error, 3 => Lease<'_>, 1 => Binding, 1 => [H<'_>; 2]];
    assert_eq!((q.retained, q.dealer, q.runtime), (retained, issue + selection + hctx, 0));
    let n = tc::native_heap_safe_resources(tc::Spec {
        input_bits: 5, signed: false, threshold: 7 }).unwrap();
    let stage = dealer_admission_bytes(q).unwrap();
    assert_eq!(stage, 2 * retained + issue + selection + hctx);
    assert_eq!(reference_cost(tc::Spec { input_bits: 5, signed: false, threshold: 7 }).unwrap().peak,
        stage + n.pair_issue_bytes);
    let u0 = budget.used_bytes();
    let held = filler(&budget, stage - 1);
    let before = budget.used_bytes();
    assert!(matches!(issue_reference(&p, &request(1, 0, [9; 32]), &budget), Err(Error::Resource)));
    assert_eq!(budget.used_bytes(), before);
    drop(held);
    let held = filler(&budget, stage + n.pair_issue_bytes);
    let baseline = budget.used_bytes();
    let [a, b] = issue_reference(&p, &request(1, 0, [9; 32]), &budget).unwrap();
    assert_eq!(budget.used_bytes(), baseline + 2 * (q.retained + n.resident_bytes));
    drop(a);
    assert_eq!(budget.used_bytes(), baseline + q.retained + n.resident_bytes);
    drop(held); // export has its own admission; no resident credit substituted
    let exported = b.export_packet().unwrap();
    drop(exported);
    assert_eq!(budget.used_bytes(), u0);
    for bytes in [false, true] {
        for scenario in 0..3 {
            let short = scenario == 0;
            let bp = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let bi = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let gb = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            {
            let dp = plan(&bp);
            let wp = plan(&bi);
            let packet = packet(&dp, &bp);
            let copy = packet.as_bytes().to_vec();
            let req = request(1, 0, packet.nonce());
            let mut guard = ImportGuard::new(1, &gb).unwrap();
            let prepared = prepare_import(&wp, &req, &bi).unwrap();
            let owned = MaterialPacket::owned_reservation_bytes(packet.capacity_bytes()).unwrap();
            let packet_peak = (n.native.import_reservation_bytes + owned)
                .max(owned + MaterialPacket::ownership_transition_bytes().unwrap());
            let peak = n.resident_bytes.max(if bytes { packet_peak }
                else { n.native.import_reservation_bytes });
            assert_eq!(peak, n.resident_bytes); // independently checked width-5 premise
            // Third fresh epoch checks the conservative native import envelope
            // separately; never call envelope-minus-one an actual tight peak.
            let headroom = if scenario == 2 { n.import_bytes } else { peak - usize::from(short) };
            let held = filler(&bi, headroom);
            let baseline = bi.used_bytes() - q.retained;
            let imported = if bytes { prepared.import_bytes(&copy, &mut guard) }
                else { prepared.import_packet(packet, &mut guard) };
            if short {
                assert!(imported.is_err());
                assert_eq!(bi.used_bytes(), baseline);
            } else {
                let owner = imported.unwrap();
                assert_eq!(bi.used_bytes(), baseline + q.retained + n.resident_bytes);
                drop(owner);
                assert_eq!(bi.used_bytes(), baseline);
            }
            drop(held);
            if short {
                let retry = prepare_import(&wp, &req, &bi).unwrap();
                assert!(matches!(retry.import_bytes(&copy, &mut guard), Err(Error::Consumed)));
            }
            assert_eq!(bi.used_bytes(), wp.resources.plan_reservation_bytes);
            }
            assert_eq!((bp.used_bytes(), bi.used_bytes(), gb.used_bytes()), (0, 0, 0));
        }
    }
    drop(p);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn reference_builder_supplement_survives_rejection() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut b = Builder::new([7; 32], b"reference-builder", &[5], &budget).unwrap();
    let amount = builder_supplement_bytes().unwrap();
    let method = slots![1 => &mut Builder<'_>, 1 => Value, 1 => bool, 1 => i64,
        2 => usize, 1 => Result<usize, Error>, 2 => Result<Lease<'_>, Error>, 1 => Lease<'_>,
        1 => Option<usize>, 1 => Result<usize, Error>, 2 => &mut Lease<'_>, 1 => Result<(), Error>,
        1 => &Builder<'_>, 1 => Result<(), Error>, 1 => &Builder<'_>, 1 => Result<Register, Error>,
        1 => Register, 1 => tc::Spec, 1 => Result<NativeCost, Error>, 1 => NativeCost,
        1 => &mut Builder<'_>, 1 => Result<(), Error>, 1 => &mut Builder<'_>,
        1 => Instruction, 1 => Register, 1 => Result<Value, Error>, 1 => Value,
        2 => Result<XorValue, Error>, 9 => Error];
    // Only base_owner, frames, extra0, extra are new usize destinations.
    let finish = slots![1 => Result<LayoutQuote, Error>, 1 => LayoutQuote, 4 => usize,
        4 => Option<usize>, 4 => Result<usize, Error>, 5 => Error];
    let transfer = slots![2 => &mut Lease<'_>, 1 => usize, 2 => &Budget, 1 => bool,
        2 => Option<usize>, 2 => Result<usize, Error>, 2 => usize, 2 => Error, 1 => Result<(), Error>];
    let room = slots![1 => &Builder<'_>, 1 => usize, 1 => Result<(), Error>];
    let reg = slots![1 => &Builder<'_>, 1 => Value, 1 => Option<&Register>,
        1 => Option<Register>, 1 => Result<Register, Error>];
    let arithmetic = slots![1 => &Builder<'_>, 1 => Value, 1 => &Builder<'_>,
        1 => Result<Register, Error>, 1 => Register, 1 => Error, 1 => Result<Register, Error>];
    let push = slots![1 => &mut Builder<'_>, 1 => Instruction, 1 => Register,
        1 => &Builder<'_>, 1 => Result<(), Error>, 1 => Error, 1 => usize,
        2 => &mut Sha256, 1 => &Instruction, 1 => &Register, 1 => Result<Value, Error>];
    let charge = slots![1 => &mut Builder<'_>, 1 => NativeCost, 1 => Option<usize>,
        1 => Result<usize, Error>, 1 => usize, 1 => Resources, 1 => usize,
        19 => Error, 18 => Result<usize, Error>, 1 => Result<(), Error>];
    let charge_add = slots![2 => usize, 1 => Option<usize>, 1 => Result<usize, Error>];
    let hash_instruction = slots![1 => &mut Sha256, 1 => &Instruction,
        1 => HashWriter<'_>, 1 => std::fmt::Arguments<'_>, 1 => std::fmt::Result];
    let hash_register = slots![1 => &mut Sha256, 1 => &Register,
        1 => HashWriter<'_>, 1 => std::fmt::Arguments<'_>, 1 => std::fmt::Result];
    let write_str = slots![1 => &mut HashWriter<'_>, 1 => &str, 1 => &[u8], 1 => std::fmt::Result];
    assert_eq!(amount, method + finish + transfer + 2 * room + reg + arithmetic + push
        + charge + 18 * charge_add + hash_instruction + hash_register + 2 * write_str);
    let initial = budget.used_bytes();
    let before = (b.lease.bytes, b.resources.plan_reservation_bytes,
        b.code.len(), b.registers.len(), b.hash.clone().finalize());
    let held = filler(&budget, amount - 1);
    assert!(matches!(b.reference_comparison(0, false, 7), Err(Error::Resource)));
    assert_eq!((b.lease.bytes, b.resources.plan_reservation_bytes,
        b.code.len(), b.registers.len(), b.hash.clone().finalize()), before);
    assert_census(&b.code, &b.tables, b.lookup_chunks);
    drop(held);
    for value in [usize::MAX, 0] {
        let old = (b.lease.bytes, b.resources.plan_reservation_bytes, budget.used_bytes());
        assert!(b.reference_comparison(value, false, 33).is_err());
        assert_eq!((b.lease.bytes, b.resources.plan_reservation_bytes, budget.used_bytes()),
            (old.0 + amount, old.1 + amount, old.2 + amount));
        assert_census(&b.code, &b.tables, b.lookup_chunks);
    }
    assert_eq!(budget.used_bytes(), initial + 2 * amount);
    // Explicitly synthetic scalar charge-boundary fixture, not a reachable small graph.
    b.resources.cumulative_work = MAX_WORK;
    let old = b.lease.bytes;
    assert!(matches!(b.reference_comparison(0, false, 7), Err(Error::Resource)));
    assert_eq!(b.lease.bytes, old + amount);
    assert!(b.code.is_empty());
    assert_census(&b.code, &b.tables, b.lookup_chunks);
    drop(b);
    assert_eq!(budget.used_bytes(), 0);
    // Same public table occurs before and after reference commit. Neither tag nor
    // failed reference attempts contribute to the logical Lookup census.
    let mut b = Builder::new([7; 32], b"reference-lookup-census", &[5], &budget).unwrap();
    let table = b.table(5, &[1, 2, 3, 4]).unwrap();
    b.lookup(0, table).unwrap();
    assert_census(&b.code, &b.tables, b.lookup_chunks);
    let bit = b.reference_comparison(0, false, 7).unwrap();
    let tagged = b.lookup_chunks;
    let held = filler(&budget, amount - 1);
    assert!(matches!(b.reference_comparison(0, false, 7), Err(Error::Resource)));
    assert_eq!(b.lookup_chunks, tagged);
    assert_census(&b.code, &b.tables, b.lookup_chunks);
    drop(held);
    let old = b.lease.bytes;
    assert!(matches!(b.reference_comparison(0, false, -1), Err(Error::Domain)));
    assert_eq!(b.lease.bytes, old + amount);
    assert_eq!(b.lookup_chunks, tagged);
    assert_census(&b.code, &b.tables, b.lookup_chunks);
    let work = b.resources.cumulative_work;
    b.resources.cumulative_work = MAX_WORK;
    let old = b.lease.bytes;
    assert!(matches!(b.reference_comparison(0, false, 7), Err(Error::Resource)));
    assert_eq!(b.lease.bytes, old + amount);
    assert_eq!(b.lookup_chunks, tagged);
    assert_census(&b.code, &b.tables, b.lookup_chunks);
    assert_eq!(b.lookup(0, table), Err(Error::Resource));
    assert_eq!(b.lookup_chunks, tagged);
    assert_census(&b.code, &b.tables, b.lookup_chunks);
    b.resources.cumulative_work = work;
    b.lookup(0, table).unwrap();
    let chunks = assert_census(&b.code, &b.tables, b.lookup_chunks);
    let p = b.finish(&[bit.0]).unwrap();
    assert_eq!(p.stored_lookup_chunks(), chunks);
    assert_eq!(p.lookup_chunks, REFERENCE_MODE_TAG | chunks);
    assert_eq!(p.resources.dcf_keys_per_party,
        2 * p.tables[table].resources(1).unwrap().dcf_keys_per_party + 1);
    assert_eq!(p.resources.frames_per_party, 3);
    assert_eq!(p.resources.cumulative_work,
        2 * p.tables[table].resources(1).unwrap().dcf_evaluations_per_party * 5
        + reference_cost(tc::Spec { input_bits: 5, signed: false, threshold: 7 }).unwrap().work + 3);
    drop(p);
    assert_eq!(budget.used_bytes(), 0);
    let p = plan(&budget);
    assert_eq!(p.lease.bytes, p.resources.plan_reservation_bytes);
    let before = budget.used_bytes();
    let engine = p.runtime(0, context(), &[0]).unwrap();
    assert_eq!(budget.used_bytes(), before + p.resources.register_owner_bytes_per_party);
    drop(engine);
    assert_eq!(budget.used_bytes(), before);
    // DEFERRED: room() rejection needs separately approved finite fixture/hook.
    // No huge graph, Vec resizing, forged length, or production failpoint.
    drop(p);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn reference_repeat_and_wavefront_reject_before_shortcuts() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    for lanes in [1, 2] {
        assert!(matches!(plan(&budget).repeat(lanes), Err(Error::Unsupported)));
        assert_eq!(budget.used_bytes(), 0);
        assert!(matches!(plan(&budget).repeat_tensor(lanes), Err(Error::Unsupported)));
        assert_eq!(budget.used_bytes(), 0);
    }
    let p = plan(&budget);
    let live = issue_reference(&p, &request(1, 0, [9; 32]), &budget).unwrap();
    let before = budget.used_bytes();
    assert!(matches!(wavefront::Schedule::backing_resources(&p), Err(Error::Unsupported)));
    assert!(matches!(wavefront::Schedule::new(&p), Err(Error::Unsupported)));
    assert_eq!(budget.used_bytes(), before);
    drop((live, p));
    let mut b = Builder::new([7; 32], b"legacy-repetition", &[5], &budget).unwrap();
    let bit = b.lt_unsigned_xor(0, 7).unwrap();
    let legacy = b.finish(&[bit.0]).unwrap().repeat(1).unwrap();
    assert_eq!(legacy.lookup_chunks, 0);
    assert_eq!(legacy.stored_lookup_chunks(), 0);
    assert!(wavefront::Schedule::new(&legacy).is_ok());
    drop(legacy);
    // Preserve invalid private raw-word fixtures as legacy Resource failures,
    // rather than accepting any high bit as reference mode.
    let mut b = Builder::new([7; 32], b"legacy-invalid-census", &[5], &budget).unwrap();
    let table = b.table(5, &[1, 2, 3, 4]).unwrap();
    let value = b.lookup(0, table).unwrap();
    let code = b.code.len();
    b.lookup_chunks = usize::MAX;
    assert_eq!(b.lookup(0, table), Err(Error::Resource));
    assert_eq!((b.lookup_chunks, b.code.len()), (usize::MAX, code));
    let p = b.finish(&[value]).unwrap();
    assert_eq!(p.stored_lookup_chunks(), usize::MAX);
    assert_eq!(p.resources.register_owner_bytes_per_party,
        runtime::owner_bytes(p.registers.len(), p.outputs.len()));
    assert!(matches!(p.repeat(2), Err(Error::Resource)));
    let mut b = Builder::new([7; 32], b"legacy-tensor-one", &[5], &budget).unwrap();
    let bit = b.lt_unsigned_xor(0, 7).unwrap();
    let p = b.finish(&[bit.0]).unwrap().repeat_tensor(1).unwrap();
    assert_eq!(p.stored_lookup_chunks(), 0);
    assert!(wavefront::Schedule::new(&p).is_ok());
    drop(p);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn reference_frame_attachment_is_atomic_without_counter_updates() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let other = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let p = plan(&budget);
    let [a, b] = issue_reference(&p, &request(1, 0, [9; 32]), &budget).unwrap();
    drop(b);
    let Primitive::ReferenceComparison(mut adapter) = a.primitive else { panic!("adapter") };
    let mut frame = start_reference(&mut adapter, 3).unwrap();
    let df = layout_quote().unwrap().frame;
    let mut donor = budget.reserve(df).unwrap();
    let old = (frame._lease.bytes, donor.bytes);
    let snapshot = budget.test_snapshot();
    let updates = budget.test_accounting_updates();
    retain_frame(&mut frame, &mut donor, df).unwrap();
    assert_eq!((frame._lease.bytes, donor.bytes), (old.0 + df, old.1 - df));
    assert_eq!(budget.test_snapshot(), snapshot);
    assert_eq!(budget.test_accounting_updates(), updates);
    let mut short = budget.reserve(df - 1).unwrap();
    let old = (frame._lease.bytes, short.bytes);
    let snapshot = budget.test_snapshot();
    let updates = budget.test_accounting_updates();
    assert!(matches!(retain_frame(&mut frame, &mut short, df), Err(Error::Resource)));
    assert_eq!((frame._lease.bytes, short.bytes), old);
    assert_eq!(budget.test_snapshot(), snapshot);
    assert_eq!(budget.test_accounting_updates(), updates);
    let mut foreign = other.reserve(df).unwrap();
    let old = (frame._lease.bytes, foreign.bytes);
    let snapshots = (budget.test_snapshot(), other.test_snapshot());
    let updates = (budget.test_accounting_updates(), other.test_accounting_updates());
    assert!(matches!(retain_frame(&mut frame, &mut foreign, df), Err(Error::Context)));
    assert_eq!((frame._lease.bytes, foreign.bytes), old);
    assert_eq!((budget.test_snapshot(), other.test_snapshot()), snapshots);
    assert_eq!((budget.test_accounting_updates(), other.test_accounting_updates()), updates);
    drop((frame, adapter, donor, short, foreign, p));
    assert_eq!((budget.used_bytes(), other.used_bytes()), (0, 0));
}

#[test]
fn reference_export_consumes_wrong_phase_and_keeps_packet_owner() {
    for kind in 0..6 {
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let gb = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let p = plan(&budget);
        let wp = plan(&worker);
        let [a, b] = issue_reference(&p, &request(1, 0, [9; 32]), &budget).unwrap();
        drop(b);
        let (result, frame, held) = if kind == 0 || kind == 5 {
            (a.export_packet(), None, None)
        } else {
            let Primitive::ReferenceComparison(mut adapter) = a.primitive else { panic!("adapter") };
            let frame = if kind == 1 { Some(start_reference(&mut adapter, 3).unwrap()) } else { None };
            if kind == 2 { adapter.party.cancel(); }
            let held = if kind == 3 { Some(filler(&budget, 0)) } else { None };
            if kind == 4 { budget.fail_after.store(0, Ordering::SeqCst); }
            let result = export_reference(adapter);
            (result, frame, held)
        };
        budget.fail_after.store(-1, Ordering::SeqCst);
        drop(held);
        if kind == 0 || kind == 5 {
            let packet = result.unwrap();
            let owned = MaterialPacket::owned_reservation_bytes(packet.capacity_bytes()).unwrap();
            // Native packet has exact capacity; no adapter/native-heap cover remains.
            assert_eq!(budget.used_bytes(), p.resources.plan_reservation_bytes + owned);
            let mut guard = ImportGuard::new(1, &gb).unwrap();
            let prepared = prepare_import(&wp, &request(1, 0, packet.nonce()), &worker).unwrap();
            let imported = if kind == 5 {
                let imported = prepared.import_bytes(packet.as_bytes(), &mut guard);
                drop(packet);
                imported
            } else { prepared.import_packet(packet, &mut guard) };
            drop(imported.unwrap());
        } else { assert!(result.is_err()); }
        if let Some(frame) = &frame {
            assert!(!frame.as_bytes().is_empty());
            assert_eq!(budget.used_bytes(), p.resources.plan_reservation_bytes + frame._lease.bytes);
        }
        drop(frame);
        assert_eq!(budget.used_bytes(), p.resources.plan_reservation_bytes);
        assert_eq!(worker.used_bytes(), wp.resources.plan_reservation_bytes);
        drop((p, wp));
        assert_eq!((budget.used_bytes(), worker.used_bytes(), gb.used_bytes()), (0, 0, 0));
    }
}
