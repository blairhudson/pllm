//! Fixture-only real-owner witness. No compiler/runtime route or proof issuer.
use super::*;
use crate::replicated_decoder::runtime::{
    arithmetic_frames, body::{self, layer}, tensor_frames, PeerBytes,
};
use crate::replicated_decoder::{PublicSource, Secret, Worker};
use multiply::PartyRuntime;
use puma::{Party, ReplicatedShare};

const LANES: usize = 896;
const WIDTH: usize = 448;
const STICKY: usize = LANES;
const PARTIES: [Party; 3] = [Party::P0, Party::P1, Party::P2];
type Components = Vec<(u64, u64)>;
type Inputs = BTreeMap<usize, [Components; 3]>;
type Wire = Vec<(Party, Party, Vec<u8>)>;
type Outgoing = Vec<(Party, PeerBytes)>;

#[test]
fn retained_body_descriptor_binds_complete_one_group_site_and_rejects_omitted_incoming() {
    let mut fixture = Fixture::new(1, 128);
    let mut later = fixture.plan.prefill.state_inputs.iter()
        .find(|state| state.id == "state.local").unwrap().clone();
    later.id = "state.later".into();
    fixture.plan.prefill.state_inputs.push(later);
    fixture.plan.prefill.operations[1].inputs[0] = "state.later".into();
    let registry = SourceRegistry::from_validated(fixture.validated()).unwrap();
    let values = Vec::new();
    let outside = owners(&values);
    let prior = RequestWork::default();
    let mut imported = fixture.imports();
    let first = fixture.declare(&mut imported, &registry, &prior, &outside);
    let second = imported.declare_original_input(
        &registry, &fixture.plan, &fixture.plan.prefill, "state.later",
        Interval::new(i64::MIN, i64::MAX).unwrap(), &prior, &outside, MAX_PROGRAM_BYTES,
    ).unwrap();
    let bindings = vec![first, second];
    let mut compact = CompactGraph::with_bound_inputs(
        &imported, fixture.validated(), &registry, &fixture.plan, &fixture.plan.prefill,
        0, &bindings, &prior, &outside, MAX_PROGRAM_BYTES,
    ).unwrap();
    compact.lower_next().unwrap();
    let output = compact.lower_next().unwrap();
    let sites: Vec<_> = compact.ops.iter().map(|op| {
        let PublishedKind::RmsNorm { checked: Some(rows), .. } = &op.kind else {
            panic!("genuine checked site")
        };
        rows.data.clone()
    }).collect();
    assert!(sites[0].incoming.is_none());
    assert_eq!(sites[1].incoming, sites[0].outgoing);
    assert_eq!(sites[1].runs.capacity(), 1);
    assert_eq!(sites[1].nodes(), 6, "one group includes incoming sticky product");
    let exports = vec![output];
    let quote = compact.freeze_quote(&exports).unwrap();
    let frozen = compact.freeze(exports, quote.peak_bytes).unwrap();
    let quote = frozen.schedule_recipe_quote().unwrap();
    let schedule = frozen.borrow_schedule(quote.peak_bytes).unwrap();
    // Expanded oracle preserves the actual compact template allocations.
    let nodes = (0..schedule.node_count()).map(|owner| {
        let node = schedule.node(owner).unwrap();
        let code = match node.recipe {
            shared::BorrowedRecipe::Input(key) => Code::Input(key.into()),
            shared::BorrowedRecipe::PublicInput { key, digest } => Code::PublicInput {
                key: key.into(), digest: *digest, row_l1: None,
                row_squared_norm: None, row_l1_squared_sum: None,
            },
            shared::BorrowedRecipe::Gather(words) => Code::Gather(
                (0..words.len()).map(|lane| words.lane_ref(lane).unwrap()).collect()),
            shared::BorrowedRecipe::CheckedRange { input, program } =>
                Code::CheckedRange { input, program: program.clone() },
            shared::BorrowedRecipe::Tensor { input, program } =>
                Code::Tensor { input, program: program.clone() },
            shared::BorrowedRecipe::Product { left, right, shape, rescale, norm: None } =>
                Code::Product { left, right, shape, rescale, norm: None },
            _ => panic!("fixture original RMS vocabulary"),
        };
        Node { code, lanes: node.lanes, bounds: node.bounds }
    }).collect::<Vec<_>>();
    let selected = vec![(sites[1].outgoing.unwrap(), 0)];
    let quote = shared::quote(&schedule, &selected, 0).unwrap();
    let finalized = shared::finalize(
        &schedule, &selected, &Sha256::new(), 0, quote.peak_bytes,
    ).unwrap();
    let program = Program {
        work: schedule_work(&nodes).unwrap(), nodes, retire: finalized.retire,
        inputs: imported.nodes.len(), outputs: selected, digest: finalized.digest,
        source_binding: frozen.source_binding(), request_custody: None,
        payload_bytes: quote.peak_bytes,
    };
    for (index, rows) in sites.iter().enumerate() {
        let source = rows.input.word(0).unwrap().0;
        let node = &program.nodes[source];
        let mut builder = layer::Builder::new(WeightMode::Public, &[
            body::Register { lanes: node.lanes, bounds: node.bounds },
        ]).unwrap();
        let input = builder.input(0).unwrap();
        let witness = rows.body_check_fixture_witness().unwrap();
        let result = builder.retained_check_fixture(
            &program, witness, &[source], &input, None, 0,
        );
        if index == 0 {
            let descriptor = result.unwrap_or_else(|error| {
                panic!("actual first-site descriptor: {error:?}")
            });
            assert_eq!(descriptor.admission().tensor_invocations, 2);
            assert_eq!(descriptor.admission().control_advances, 0);
            assert_eq!(descriptor.admission().work, rows.work);
            let original_native_bytes = program.nodes.iter().try_fold(0usize, |bytes, node| {
                let program = match &node.code {
                    Code::CheckedRange { program, .. } | Code::Tensor { program, .. } => program,
                    _ => return Ok::<_, Error>(bytes),
                };
                bytes.checked_add(program.resources()?.immutable_template_bytes)
                    .ok_or(Error::Bounds)
            }).unwrap();
            assert!(descriptor.admission().staging_peak_bytes
                >= original_native_bytes
                    + descriptor.admission().immutable_bytes
                    + descriptor.admission().active_workspace_bytes,
                "all original Check/RMS templates coexist without alias credit");
            assert_ne!(descriptor.digest(), [0; 32]);
        } else {
            assert!(matches!(result, Err(Error::Binding)),
                "cannot drop incoming sticky by consuming only five of six source nodes");
        }
    }
}

fn assert_quote(actual: puma::prss::Cursors, work: WorkBudget) {
    // puma/work.rs: public/pair schedules are exact, but private draws and AES
    // expansions bound each role over every possible public pivot. Actual-role
    // parity is checked separately, with exact equality of all four cursors.
    let quote = work.cursors();
    assert_eq!(actual.public_blocks, quote.public_blocks, "exact quoted public schedule");
    assert_eq!(actual.pair_blocks, quote.pair_blocks, "exact quoted pair schedule");
    assert!(actual.private_blocks <= quote.private_blocks,
        "private usage {} exceeds quoted bound {}", actual.private_blocks, quote.private_blocks);
    assert!(actual.aes_work <= quote.aes_work,
        "AES usage {} exceeds quoted bound {}", actual.aes_work, quote.aes_work);
}

trait RoundOwner {
    fn begin(&mut self) -> Result<Outgoing, Error>;
    fn incoming(&mut self, raw: &[u8], from: Party) -> Result<Outgoing, Error>;
}
impl RoundOwner for Worker {
    fn begin(&mut self) -> Result<Outgoing, Error> { self.advance() }
    fn incoming(&mut self, raw: &[u8], from: Party) -> Result<Outgoing, Error> {
        self.receive(raw, from)
    }
}
impl RoundOwner for layer::Executor {
    fn begin(&mut self) -> Result<Outgoing, Error> { self.advance() }
    fn incoming(&mut self, raw: &[u8], from: Party) -> Result<Outgoing, Error> {
        let position = self.fixture_guard_position();
        let frames = self.receive(raw, from);
        assert_eq!(self.fixture_guard_position(), position,
            "receive never commits or resets a retained group position");
        frames
    }
}
impl RoundOwner for tensor::Executor {
    fn begin(&mut self) -> Result<Outgoing, Error> { tensor_frames(self.start_step()?) }
    fn incoming(&mut self, raw: &[u8], from: Party) -> Result<Outgoing, Error> {
        tensor_frames(self.receive_encoded(raw, from)?)
    }
}

struct Before<'a> {
    worker: &'a mut Worker,
    target: usize,
    reached: bool,
}
impl RoundOwner for Before<'_> {
    fn begin(&mut self) -> Result<Outgoing, Error> {
        match self.worker.advance_before(self.target)? {
            crate::replicated_decoder::runtime::BoundaryProgress::Reached => {
                self.reached = true;
                Ok(Vec::new())
            }
            crate::replicated_decoder::runtime::BoundaryProgress::Frames(frames) => Ok(frames),
        }
    }
    fn incoming(&mut self, raw: &[u8], from: Party) -> Result<Outgoing, Error> {
        self.worker.receive(raw, from)
    }
}

// Keep exact equality without assert_eq!'s unbounded transcript dump.
fn assert_wire(actual: &[(Party, Party, Vec<u8>)], expected: &[(Party, Party, Vec<u8>)]) {
    for index in 0..actual.len().max(expected.len()) {
        let a = actual.get(index);
        let b = expected.get(index);
        if a == b { continue; }
        let direction_len = |frame: Option<&(Party, Party, Vec<u8>)>| {
            frame.map(|(from, to, bytes)| (*from, *to, bytes.len()))
        };
        let byte = a.zip(b).and_then(|(a, b)| {
            let offset = a.2.iter().zip(&b.2).position(|(a, b)| a != b)
                .or_else(|| (a.2.len() != b.2.len()).then_some(a.2.len().min(b.2.len())))?;
            Some((offset, a.2.get(offset).copied(), b.2.get(offset).copied()))
        });
        panic!("native frame {index}: actual (from,to,len) {:?}, expected {:?}; \
            first differing byte (offset,actual,expected) {:?}; frame counts {}/{}",
            direction_len(a), direction_len(b), byte, actual.len(), expected.len());
    }
}

// Same wave order as the existing body/native parity tests. Compare complete
// directed native encodings, including context, operation ordinals and phases.
// Worker/body PeerBytes contains no graph-ID envelope; nothing is stripped.
fn round(roles: &mut [impl RoundOwner; 3], wire: &mut Wire) {
    let mut queue = Vec::new();
    for (i, role) in roles.iter_mut().enumerate() {
        queue.extend(role.begin().unwrap().into_iter().map(|(to, raw)| (PARTIES[i], to, raw)));
    }
    for _ in 0..100_000 {
        if queue.is_empty() { return; }
        let mut next = Vec::new();
        for (from, to, raw) in queue {
            wire.push((from, to, raw.as_bytes().to_vec()));
            next.extend(roles[to as usize].incoming(raw.as_bytes(), from).unwrap()
                .into_iter().map(|(recipient, raw)| (to, recipient, raw)));
        }
        queue = next;
    }
    panic!("witness router did not drain");
}

fn share(runtime: &PartyRuntime, words: &[(u64, u64)]) -> ReplicatedShare {
    // Preserve the original gather -> native ordinal-zero input rebinding.
    let operation = puma::Operation::new(
        runtime.context(), 0, Party::P0, words.len(), 1, puma::Limits::default(),
    ).unwrap();
    let first: Vec<_> = words.iter().map(|word| word.0).collect();
    let second: Vec<_> = words.iter().map(|word| word.1).collect();
    ReplicatedShare::from_local(
        operation, runtime.party(), &first, &second, puma::Limits::default(),
    ).unwrap()
}
fn words(value: &ReplicatedShare) -> Components {
    value.first().iter().copied().zip(value.second().iter().copied()).collect()
}

struct NativeOutput {
    output: Components,
    validity: Option<Components>,
}
fn native(
    runtimes: [PartyRuntime; 3],
    program: &Arc<tensor::Program>,
    input: [Components; 3],
    wire: &mut Wire,
) -> ([PartyRuntime; 3], [NativeOutput; 3]) {
    let mut roles = runtimes.map(|runtime| {
        let input = share(&runtime, &input[runtime.party() as usize]);
        tensor::Executor::new_shared(runtime, program.clone(), input).unwrap()
    });
    for _ in 0..program.instructions() {
        round(&mut roles, wire);
        for role in &mut roles { role.finish_step().unwrap(); }
    }
    assert!(roles.iter().all(tensor::Executor::complete));
    let finished = roles.map(|role| {
        if program.validity_lanes().is_some() {
            let (runtime, safe, valid) = role.finish_checked().unwrap();
            (runtime, NativeOutput { output: words(&safe), validity: Some(words(&valid)) })
        } else {
            let (runtime, value) = role.finish().unwrap();
            (runtime, NativeOutput { output: words(&value), validity: None })
        }
    });
    let mut outputs = Vec::new();
    let runtimes = finished.map(|(runtime, output)| { outputs.push(output); runtime });
    (runtimes, outputs.try_into().ok().unwrap())
}

// Original one-lane unrescaled ring product, with the same operand order and
// codecs as body_machine's ProductTarget::Sticky. Never constructs a template.
fn product(
    runtimes: &mut [PartyRuntime; 3],
    left: [(u64, u64); 3],
    right: [(u64, u64); 3],
    wire: &mut Wire,
) -> [(u64, u64); 3] {
    let bits = Interval::new(0, 1).unwrap();
    let mut queue = Vec::new();
    for (i, runtime) in runtimes.iter_mut().enumerate() {
        let plan = runtime.plan_ring_product(&[InputBounds { left: bits, right: bits }]).unwrap();
        let a = plan.share_operand(multiply::Operand::Left, runtime.party(),
            &[left[i].0], &[left[i].1], puma::Limits::default()).unwrap();
        let b = plan.share_operand(multiply::Operand::Right, runtime.party(),
            &[right[i].0], &[right[i].1], puma::Limits::default()).unwrap();
        // Match graph Worker and ProductTarget::Sticky's audited three-slot
        // peer batch, not an unsupported one-slot codec call.
        queue.extend(arithmetic_frames([Some(runtime.begin(a, b).unwrap()), None, None]).unwrap()
            .into_iter().map(|(to, raw)| (PARTIES[i], to, raw)));
    }
    assert_eq!(queue.len(), 3);
    for (from, to, raw) in queue {
        wire.push((from, to, raw.as_bytes().to_vec()));
        let message = puma::Message::decode(raw.as_bytes(), from, to).unwrap();
        let frames = runtimes[to as usize].rotate(message).unwrap();
        assert!(frames.iter().all(Option::is_none), "unrescaled ring product has no follow-up frames");
        assert!(arithmetic_frames(frames).unwrap().is_empty());
        assert_eq!(runtimes[to as usize].status(), multiply::Status::Complete);
    }
    std::array::from_fn(|i| {
        let value = runtimes[i].take_output().unwrap();
        assert_eq!(runtimes[i].status(), multiply::Status::Ready);
        assert_eq!(value.first().len(), 1);
        (value.first()[0], value.second()[0])
    })
}

fn fresh(program: &Program) -> [PartyRuntime; 3] {
    puma::prss::insecure_test_support::fresh_compound_parties(
        puma::Context::new([42; 32], program.digest(), 0).unwrap(),
        program.work_budget().limits().unwrap(),
    ).unwrap()
}

fn import(program: &Arc<Program>, failure: bool) -> ([Worker; 3], Inputs) {
    let mut clear = BTreeMap::new();
    for node in &program.nodes {
        if let Code::PublicInput { key, .. } = &node.code {
            clear.insert(key.clone(), vec![0; node.lanes]);
        }
    }
    let mut x: Vec<_> = (0..LANES).map(|i| i as i64 - WIDTH as i64).collect();
    x[447] = -ONE;
    x[448] = ONE;
    // First grouped guard crosses the original RMS row at 448. Rejection at
    // its final lane must survive the successful 384 tail and the whole B site.
    if failure { x[511] = i64::MIN; }
    clear.insert("state.local".into(), x);
    clear.insert("state.later".into(), vec![ONE / 2; LANES]);
    let mut roles = fresh(program).map(|runtime| Worker::new_with_source(
        program.clone(), runtime, [42; 32], PublicSource::test_values(program, &clear),
    ).unwrap());
    let mut inputs = Inputs::new();
    for (key, len) in program.inputs() {
        let a: Vec<_> = (0..len).map(|i| 0xc751f00d12345678u64.wrapping_add(i as u64 * 17)).collect();
        let b: Vec<_> = (0..len).map(|i| 0x254277811928f93du64.wrapping_add(i as u64 * 311)).collect();
        let c: Vec<_> = clear[key].iter().enumerate().map(|(i, &x)| {
            (x as u64).wrapping_sub(a[i]).wrapping_sub(b[i])
        }).collect();
        let parts = [a, b, c];
        for i in 0..3 { roles[i].import(key, &parts[i], &parts[(i + 1) % 3]).unwrap(); }
        let owner = program.nodes.iter().position(|node| {
            matches!(&node.code, Code::Input(name) if name == key)
        }).unwrap();
        inputs.insert(owner, std::array::from_fn(|i| {
            parts[i].iter().copied().zip(parts[(i + 1) % 3].iter().copied()).collect()
        }));
    }
    (roles, inputs)
}

fn pin(rows: &OwnedCheckedRows, rms: &Arc<tensor::Program>, program: &Program, key: &str) {
    assert_eq!((rows.input.lanes, rows.width), (LANES, WIDTH));
    let mut sources = program.nodes.iter().enumerate().filter(|(_, node)| {
        matches!(&node.code, Code::Input(name) if name == key)
    });
    let (source_owner, source) = sources.next().unwrap();
    assert!(sources.next().is_none(), "one original input for {key}");
    assert_eq!(source.lanes, LANES);
    let mut cursor = rows.runs.cursor(rows.incoming.is_some());
    let mut count = 0;
    for run in &rows.runs {
        for offset in 0..run.groups {
            let guard = cursor.next().unwrap();
            assert_eq!((guard.start, guard.len, guard.incoming),
                (run.start + offset * run.shape.lanes(), run.shape.lanes(), run.incoming));
            assert!(Arc::ptr_eq(guard.checked, &run.checked));
            assert!(Arc::ptr_eq(guard.all_valid, &run.all_valid));
            let first = rows.group_first(run.first_group + offset);
            assert!(matches!(&program.nodes[first + 1].code,
                Code::CheckedRange { program, .. } if Arc::ptr_eq(program, &run.checked)));
            assert!(matches!(&program.nodes[first + 4].code,
                Code::Tensor { program, .. } if Arc::ptr_eq(program, &run.all_valid)));
            let Code::Gather(original) = &program.nodes[first].code else {
                panic!("original source gather for {key}")
            };
            assert_eq!(original.len(), guard.len);
            assert_eq!(guard.sticky_product, count != 0 || rows.incoming.is_some());
            // Bind the actual original input publication, not a guessed owner
            // or a hand-written lane range with the same numeric envelope.
            let mut lo = i64::MAX;
            let mut hi = i64::MIN;
            for (lane, word) in (guard.start..guard.start + guard.len).zip(original.iter()) {
                let (owner, index) = rows.input.word(lane).unwrap();
                assert_eq!((owner, index), (source_owner, lane), "{key} exact original lane");
                assert_eq!(word, (source_owner, lane),
                    "{key} expanded original gather lane");
                let source = &program.nodes[owner];
                assert!(matches!(&source.code, Code::Input(name) if name == key));
                assert!(index < source.lanes);
                lo = lo.min(source.bounds.lower());
                hi = hi.max(source.bounds.upper());
            }
            assert_eq!(guard.incoming, Interval::new(lo, hi).unwrap());
            count += 1;
        }
    }
    assert!(cursor.next().is_none());
    assert_eq!(count, 2);
    assert_eq!(rows.runs[0].shape.lanes(), 512);
    assert_eq!(rows.runs[1].shape.lanes(), 384);
    for row in 0..2 {
        let Code::Gather(original) = &program.nodes[rows.rows_first() + 2 * row].code else {
            panic!("original RMS row gather")
        };
        assert_eq!(original.len(), WIDTH);
        for (lane, word) in original.iter().enumerate() {
            let flat = row * WIDTH + lane;
            let expected = if flat < 512 { (rows.first + 2, flat) }
                else { (rows.first + if rows.incoming.is_some() { 8 } else { 7 }, flat - 512) };
            assert_eq!(word, expected, "original RMS row {row} lane {lane}");
        }
        let Code::Tensor { program: original, .. } =
            &program.nodes[rows.rows_first() + 2 * row + 1].code else {
                panic!("expanded original RMS owner")
            };
        assert!(Arc::ptr_eq(original, rms));
    }
}

fn consume_rows(
    runtimes: [PartyRuntime; 3],
    guarded: [Secret; 3],
    rows: &OwnedCheckedRows,
    rms: &Arc<tensor::Program>,
    wire: &mut Wire,
) -> ([PartyRuntime; 3], [layer::Values; 3], WorkBudget) {
    let mut builder = layer::Builder::new(WeightMode::Public, &[
        body::Register { lanes: LANES + 1, bounds: rows.accepted },
    ]).unwrap();
    let input = builder.input(0).unwrap();
    assert_eq!(input.word(STICKY).unwrap(), (0, STICKY));
    let safe = input.slice(0, LANES).unwrap();
    let output = builder.retained_native_rows(&safe, WIDTH, [rms, rms].into_iter()).unwrap();
    let plan = builder.finish(&[input, output]).unwrap();
    let work = plan.work_budget();
    let mut guarded = guarded.into_iter();
    let mut roles = runtimes.map(|runtime| layer::Executor::new(
        plan.clone(), runtime, vec![guarded.next().unwrap()], None, None,
    ).unwrap());
    for _ in 0..100_000 {
        if roles.iter().all(layer::Executor::complete) { break; }
        round(&mut roles, wire);
    }
    assert!(roles.iter().all(layer::Executor::complete));
    let mut outputs = Vec::new();
    let runtimes = roles.map(|role| {
        let (runtime, values) = role.finish().unwrap();
        assert_eq!(values.output_len(0).unwrap(), LANES + 1);
        assert_eq!(values.output_len(1).unwrap(), LANES);
        outputs.push(values);
        runtime
    });
    (runtimes, outputs.try_into().ok().unwrap(), work)
}

pub(super) fn compare(program: Arc<Program>, sites: &[(OwnedCheckedRows, Arc<tensor::Program>)]) {
    assert_eq!(sites.len(), 2);
    assert!(sites[0].0.incoming.is_none());
    assert_eq!(sites[1].0.incoming, sites[0].0.outgoing);
    for ((rows, rms), key) in sites.iter().zip(["state.local", "state.later"]) {
        pin(rows, rms, &program, key);
    }
    compare_executable_retained_checks(&program, sites);
    let before = attempts();
    for failure in [false, true] {
        let (mut oracle, inputs) = import(&program, failure);
        let mut expected_wire = Wire::new();
        // Stop at B's first original gather, after A's two RMS rows. Every
        // round owns and drains its full router queue before the next barrier.
        let target = sites[1].0.first;
        {
            let mut stopped = oracle.each_mut().map(|worker| Before {
                worker, target, reached: false,
            });
            for _ in 0..100_000 {
                if stopped.iter().all(|role| role.reached) { break; }
                round(&mut stopped, &mut expected_wire);
            }
            assert!(stopped.iter().all(|role| role.reached));
        }
        let prefix_frames = expected_wire.len();
        let prefix_work = schedule_work(&program.nodes[..target]).unwrap();
        let prefix_cursors = oracle.each_ref().map(|role| {
            let (step, cursors, _) = role.test_boundary_state().unwrap();
            assert_eq!(step, target);
            assert_quote(cursors, prefix_work);
            cursors
        });
        for _ in 0..100_000 {
            if oracle.iter().all(Worker::complete) { break; }
            round(&mut oracle, &mut expected_wire);
        }
        assert!(oracle.iter().all(Worker::complete));
        let mut runtimes = fresh(&program);
        let mut wire = Wire::new();
        let mut work = WorkBudget::default();
        // Each Values owns the actual 897-lane guarded Secret moved into BODY.
        // No expanded guard/safe/sticky numeric IDs exist in this evaluator.
        let mut completed: Vec<[layer::Values; 3]> = Vec::new();
        for (site, (rows, rms)) in sites.iter().enumerate() {
            let mut guarded = PARTIES.map(|_| Secret::new(LANES + 1).unwrap());
            for guard in rows.runs.cursor(rows.incoming.is_some()) {
                let input = std::array::from_fn(|party| {
                    (guard.start..guard.start + guard.len).map(|lane| {
                        let (owner, lane) = rows.input.word(lane).unwrap();
                        inputs[&owner][party][lane]
                    }).collect()
                });
                let (next, checked) = native(runtimes, guard.checked, input, &mut wire);
                runtimes = next;
                let mut valid = Vec::new();
                for (party, output) in checked.into_iter().enumerate() {
                    assert_eq!(output.output.len(), guard.len);
                    for (lane, (a, b)) in output.output.into_iter().enumerate() {
                        guarded[party].first[guard.start + lane] = a;
                        guarded[party].second[guard.start + lane] = b;
                    }
                    valid.push(output.validity.unwrap());
                }
                let (next, valid) = native(runtimes, guard.all_valid,
                    valid.try_into().ok().unwrap(), &mut wire);
                runtimes = next;
                let right = valid.map(|output| {
                    assert_eq!(output.output.len(), 1);
                    output.output[0]
                });
                let membership = right.iter().fold(0u64, |sum, word| sum.wrapping_add(word.0));
                assert_eq!(membership, u64::from(!(failure && site == 0 && guard.start == 0)),
                    "B membership and A tail succeed even after A's first-group rejection");
                let sticky = if guard.sticky_product {
                    let left = std::array::from_fn(|party| {
                        if guard.start == 0 {
                            // Real prior owner is BODY input owner 0 retained by
                            // site's Values, with sticky at its actual lane 896.
                            assert_eq!(site, 1);
                            completed[site - 1][party].word(0, STICKY).unwrap()
                        } else {
                            (guarded[party].first[STICKY], guarded[party].second[STICKY])
                        }
                    });
                    work = work.checked_add(WorkBudget::product(1, false).unwrap()).unwrap();
                    product(&mut runtimes, left, right, &mut wire)
                } else { right };
                for party in 0..3 {
                    guarded[party].first[STICKY] = sticky[party].0;
                    guarded[party].second[STICKY] = sticky[party].1;
                }
                work = work.checked_add(guard.checked.work_budget()).unwrap()
                    .checked_add(guard.all_valid.work_budget()).unwrap();
            }
            let (next, values, rms_work) = consume_rows(runtimes, guarded, rows, rms, &mut wire);
            runtimes = next;
            work = work.checked_add(rms_work).unwrap();
            for runtime in &runtimes {
                assert_quote(runtime.cursors(), work);
            }
            if site == 0 {
                assert_wire(&wire, &expected_wire[..prefix_frames]);
                assert_eq!(work, prefix_work, "expanded drained site-A prefix work");
                for party in 0..3 {
                    assert_eq!(runtimes[party].cursors(), prefix_cursors[party]);
                }
            }
            completed.push(values);
        }
        assert_wire(&wire, &expected_wire);
        assert_eq!(work.operations(), program.work_budget().operations());
        assert_eq!(work, program.work_budget());
        for party in 0..3 {
            let (step, cursors, shares) = oracle[party].test_boundary_state().unwrap();
            assert_eq!(step, program.nodes.len());
            assert_eq!(cursors, runtimes[party].cursors());
            assert_quote(cursors, work);
            let shares: Vec<_> = shares.collect();
            for (site, (rows, _)) in sites.iter().enumerate() {
                let values = &completed[site][party];
                for lane in 0..LANES {
                    let (owner, index) = rows.word(lane).unwrap();
                    let (a, b) = shares[owner].unwrap();
                    assert_eq!(values.word(0, lane).unwrap(), (a[index], b[index]));
                    let owner = rows.rows_first() + 2 * (lane / WIDTH) + 1;
                    let (a, b) = shares[owner].unwrap();
                    assert_eq!(values.word(1, lane).unwrap(), (a[lane % WIDTH], b[lane % WIDTH]));
                }
                let (a, b) = shares[rows.outgoing.unwrap()].unwrap();
                assert_eq!(values.word(0, STICKY).unwrap(), (a[0], b[0]));
            }
        }
        for values in &completed {
            for party in 0..3 {
                assert_eq!(values[party].word(0, STICKY).unwrap().1,
                    values[(party + 1) % 3].word(0, STICKY).unwrap().0);
            }
            let sticky = (0..3).fold(0u64, |sum, party| {
                sum.wrapping_add(values[party].word(0, STICKY).unwrap().0)
            });
            assert_eq!(sticky, u64::from(!failure));
        }
        let rejected_safe = (0..3).fold(0u64, |sum, party| {
            sum.wrapping_add(completed[0][party].word(0, 511).unwrap().0)
        });
        assert_eq!(rejected_safe, if failure { 0 } else { (511 - WIDTH) as u64 });
    }
    assert_eq!(attempts(), before, "no native template construction during witness");
}

/// Independent complete BODY path, not the native/grouped witness adapter above.
/// Source recipe remains the already-existing expanded oracle, never a new graph.
fn compare_executable_retained_checks(
    program: &Arc<Program>, sites: &[(OwnedCheckedRows, Arc<tensor::Program>)],
) {
    let mut exact_oracle = std::mem::size_of::<Program>() + 2 * std::mem::size_of::<usize>()
        + program.nodes.capacity() * std::mem::size_of::<Node>()
        + program.outputs.capacity() * std::mem::size_of::<(usize, usize)>()
        + program.retire.capacity() * std::mem::size_of::<Vec<usize>>();
    exact_oracle += program.retire.iter().map(|v| v.capacity() * std::mem::size_of::<usize>())
        .sum::<usize>();
    let mut identities = std::collections::BTreeSet::new();
    let mut occurrences = 0;
    for node in &program.nodes {
        exact_oracle += match &node.code {
            Code::Input(key) | Code::PublicInput { key, .. } => key.capacity(),
            Code::Gather(words) => words.metadata_bytes(),
            Code::CheckedRange { program, .. } | Code::Tensor { program, .. } => {
                identities.insert(Arc::as_ptr(program) as usize);
                occurrences += 1;
                program.resources().unwrap().immutable_template_bytes
                    + 2 * std::mem::size_of::<usize>()
            }
            Code::Product { norm: None, .. } => 0,
            _ => panic!("closed Check/RMS oracle vocabulary"),
        };
    }
    assert!(occurrences > identities.len(), "oracle actually retains repeated template Arcs");
    let (oracle_tensor_instructions, oracle_sticky_products) = program.nodes.iter()
        .fold((0u64, 0u64), |(instructions, products), node| match &node.code {
            Code::CheckedRange { program, .. } | Code::Tensor { program, .. } =>
                (instructions + program.instructions() as u64, products),
            Code::Product { shape: None, rescale: false, norm: None, .. } =>
                (instructions, products + 1),
            _ => (instructions, products),
        });
    assert_eq!(oracle_sticky_products, 3, "expanded A has one product, B has two");
    let source_owners = sites.iter().map(|(rows, _)| rows.input.word(0).unwrap().0)
        .collect::<Vec<_>>();
    let specs = source_owners.iter().map(|&owner| {
        let node = &program.nodes[owner];
        body::Register { lanes: node.lanes, bounds: node.bounds }
    }).collect::<Vec<_>>();
    // Original oracle + separately retained compact-site owners remain live.
    // No source/transport owner discount is claimed by this fixture-local quote.
    let baseline = sites.iter().try_fold(exact_oracle, |bytes, (rows, rms)| {
        let native = rms.resources()?.immutable_template_bytes;
        bytes.checked_add(rows.baseline()?)
            .and_then(|n| n.checked_add(native))
            .and_then(|n| n.checked_add(std::mem::size_of::<OwnedCheckedRows>() + 128))
            .ok_or(Error::Bounds)
    }).unwrap() + 4096;
    // 0: nominal; 1: unrelated equal-bounds sticky; 2: independent source remap.
    let build = |negative: u8| {
        let mut builder = layer::Builder::new_with_baseline(
            WeightMode::Public, &specs, baseline, MAX_PROGRAM_BYTES,
        ).unwrap();
        let initial_budget = builder.fixture_coordinator_budget();
        assert_eq!(initial_budget, 1, "existing Builder seeds coordinator budget before any Op");
        let inputs = [builder.input(0).unwrap(), builder.input(1).unwrap()];
        let a = &sites[0].0;
        let descriptor = builder.retained_check_fixture(
            program, a.body_check_fixture_witness().unwrap(), &source_owners, &inputs[0], None, 0,
        ).unwrap_or_else(|error| panic!("retained Check A: {error:?}"));
        assert_eq!(descriptor.admission().oracle_immutable_bytes, exact_oracle,
            "exact census charges EACH repeated Arc occurrence");
        let admission_a = descriptor.admission();
        assert_eq!(admission_a.control_advances, 1, "A second group alone multiplies sticky");
        let (safe_a, sticky_a) = descriptor.commit()
            .unwrap_or_else(|error| panic!("commit Check A: {error:?}"));
        let after_a = initial_budget + admission_a.tensor_instructions + admission_a.control_advances;
        assert_eq!(builder.fixture_coordinator_budget(), after_a);
        let rms_a = builder.retained_native_rows_fixture(
            &safe_a, WIDTH, [&sites[0].1, &sites[0].1].into_iter(),
        ).unwrap();
        let rms_a_instructions = 2 * sites[0].1.instructions() as u64;
        assert_eq!(builder.fixture_coordinator_budget(), after_a + rms_a_instructions,
            "original RMS A adds tensor instructions, no sticky/control advance");
        let previous = if negative == 1 {
            builder.binary(&sticky_a, &sticky_a, true).unwrap()
        } else { sticky_a.clone() };
        let b = &sites[1].0;
        let swapped = [source_owners[1], source_owners[0]];
        let (imports, input_b) = if negative == 2 {
            assert_eq!((specs[0].lanes, specs[0].bounds), (specs[1].lanes, specs[1].bounds));
            assert_eq!(previous.word(0).unwrap(), sticky_a.word(0).unwrap(),
                "remap negative carries A's genuine returned sticky, not unrelated product");
            for lane in 0..LANES {
                let (owner, offset) = inputs[0].word(lane).unwrap();
                assert_eq!((swapped[owner], offset), b.input.word(lane).unwrap(),
                    "B's source lanes match under swapped map; rejection must pin whole-chain map");
            }
            (swapped.as_slice(), &inputs[0])
        } else { (source_owners.as_slice(), &inputs[1]) };
        let descriptor = builder.retained_check_fixture(
            program, b.body_check_fixture_witness().unwrap(), imports,
            input_b, Some(&previous), 0,
        );
        if negative == 1 {
            assert!(matches!(descriptor, Err(Error::Binding)),
                "equal-bounds one-lane product is NOT A's actual returned sticky layout");
            return None;
        }
        if negative == 2 {
            assert!(matches!(descriptor, Err(Error::Binding)),
                "real A sticky cannot authorize independent per-site source remapping");
            return None;
        }
        let descriptor = descriptor.unwrap_or_else(|error| panic!("retained Check B: {error:?}"));
        let admission_b = descriptor.admission();
        assert_eq!(admission_b.control_advances, 2, "B incoming and second group multiply sticky");
        let (safe_b, sticky_b) = descriptor.commit()
            .unwrap_or_else(|error| panic!("commit Check B: {error:?}"));
        let after_b = after_a + rms_a_instructions
            + admission_b.tensor_instructions + admission_b.control_advances;
        assert_eq!(builder.fixture_coordinator_budget(), after_b);
        let rms_b = builder.retained_native_rows_fixture(
            &safe_b, WIDTH, [&sites[1].1, &sites[1].1].into_iter(),
        ).unwrap();
        let rms_b_instructions = 2 * sites[1].1.instructions() as u64;
        assert_eq!(builder.fixture_coordinator_budget(), after_b + rms_b_instructions,
            "original RMS B adds tensor instructions, no sticky/control advance");
        let plan = builder.finish(&[safe_a, sticky_a, rms_a, safe_b, sticky_b, rms_b]).unwrap();
        assert!(plan.resources().admitted_bytes + baseline <= MAX_PROGRAM_BYTES);
        assert_eq!(plan.work_budget(), program.work_budget());
        let stats = plan.statistics();
        assert_eq!(stats.guard_tiles, 4, "two genuine groups per retained site");
        assert_eq!(stats.tensor_invocations, 12, "eight guard calls, four original RMS rows");
        assert_eq!(stats.tensor_instructions, oracle_tensor_instructions);
        assert_eq!(admission_a.control_advances + admission_b.control_advances, oracle_sticky_products);
        assert_eq!(plan.coordinator_advances(),
            initial_budget + oracle_tensor_instructions + oracle_sticky_products,
            "coordinator budget includes initial seed; expanded recipe has only three products");
        Some(plan)
    };
    assert!(build(1).is_none());
    assert!(build(2).is_none());
    let before = attempts();
    let plan = build(0).unwrap();
    assert_eq!(attempts(), before, "retained Check/RMS build enters no native factory");
    for failure in [false, true] {
        let (mut oracle, inputs) = import(program, failure);
        let mut expected = Wire::new();
        for _ in 0..100_000 {
            if oracle.iter().all(Worker::complete) { break; }
            round(&mut oracle, &mut expected);
        }
        assert!(oracle.iter().all(Worker::complete));
        let mut roles = fresh(program).map(|runtime| {
            let party = runtime.party() as usize;
            let values = source_owners.iter().map(|owner| {
                let mut secret = Secret::new(LANES).unwrap();
                for (lane, &(a, b)) in inputs[owner][party].iter().enumerate() {
                    secret.first[lane] = a;
                    secret.second[lane] = b;
                }
                secret
            }).collect();
            layer::Executor::new(plan.clone(), runtime, values, None, None).unwrap()
        });
        let mut actual = Wire::new();
        for _ in 0..100_000 {
            if roles.iter().all(layer::Executor::complete) { break; }
            round(&mut roles, &mut actual);
        }
        assert!(roles.iter().all(layer::Executor::complete));
        assert_wire(&actual, &expected);
        for (party, role) in roles.into_iter().enumerate() {
            let (runtime, values) = role.finish().unwrap();
            let (_, cursors, shares) = oracle[party].test_boundary_state().unwrap();
            assert_eq!(runtime.cursors(), cursors, "actual role cursors, not role-independent cap");
            assert_quote(runtime.cursors(), plan.work_budget());
            let shares = shares.collect::<Vec<_>>();
            for (site, (rows, _)) in sites.iter().enumerate() {
                for lane in 0..LANES {
                    let (owner, offset) = rows.word(lane).unwrap();
                    let (a, b) = shares[owner].unwrap();
                    assert_eq!(values.word(site * 3, lane).unwrap(), (a[offset], b[offset]));
                    let owner = rows.rows_first() + 2 * (lane / WIDTH) + 1;
                    let (a, b) = shares[owner].unwrap();
                    let offset = lane % WIDTH;
                    assert_eq!(values.word(site * 3 + 2, lane).unwrap(), (a[offset], b[offset]));
                }
                let (a, b) = shares[rows.outgoing.unwrap()].unwrap();
                assert_eq!(values.word(site * 3 + 1, 0).unwrap(), (a[0], b[0]));
            }
        }
    }
    assert_eq!(attempts(), before, "actual BODY executor enters no native factory");
}
