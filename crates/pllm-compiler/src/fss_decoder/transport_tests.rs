use super::*;

#[allow(dead_code)]
#[path = "../../../pllm-garble/src/fixed_activation_table_values.rs"]
mod frozen_activation_values;

#[path = "transport_batch_tests.rs"]
mod batching;
#[path = "transport_diagnostics_admission_tests.rs"]
mod diagnostics;
#[path = "exact_energy_completion_tests.rs"]
pub(in crate::fss_decoder) mod exact_energy_completion;
use crate::fss_decoder::{Limits, Source, Tensor};
use pllm_models::{DecoderPlan, DecoderWorkload, ModelOperator as Op};
use serde_json::json;
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc, Condvar, Mutex,
    },
    thread,
};

const MASK: u64 = (1u64 << 50) - 1;
type Trace = Vec<(usize, usize, Zeroizing<Vec<u64>>)>;

/// Review witness, not a proposed lifecycle: context binding rejects old bytes,
/// but does not preserve ImportGuard's stronger context-independent nonce ledger.
/// Emulate a trusted issuer repeating an envelope nonce on genuinely FRESH
/// material; no private key/mask bytes are reused or changed. This is not an
/// authenticated-network forgery test and does not claim malicious-dealer safety.
#[test]
fn retiring_guard_changes_same_nonce_different_context_contract() {
    use pllm_garble::fusefss_backend::{
        composition::{gates, kernels},
        wire::MaterialPacket,
    };
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let binding = kernels::Binding {
        source_digest: [11; 32],
        contract_digest: [12; 32],
    };
    let (plan, _) = kernels::public_scale_q12(
        binding,
        gates::InputRange { min: -4, max: 4 },
        2048,
        gates::InputRange {
            min: 2048,
            max: 2048,
        },
        &budget,
    )
    .unwrap();
    let first = Context {
        plan: [13; 32],
        session: [14; 32],
        operation: [15; 32],
        first_tensor_index: 0,
    };
    let second = Context {
        operation: [16; 32],
        ..first
    };
    let pc = plan.material_steps().next().unwrap();
    let [a, b] = plan.issue_step(pc, first).unwrap();
    drop(b);
    let packet = a.export_packet().unwrap();
    let nonce = packet.nonce();
    let original = Zeroizing::new(packet.as_bytes().to_vec());
    drop(packet);
    let [a, b] = plan.issue_step(pc, second).unwrap();
    drop(b);
    let packet = a.export_packet().unwrap();
    let mut fresh = Zeroizing::new(packet.as_bytes().to_vec());
    drop(packet);
    fresh[48..80].copy_from_slice(&nonce);
    let checksum_at = fresh.len() - 32;
    let checksum = Sha256::digest(&fresh[..checksum_at]);
    fresh[checksum_at..].copy_from_slice(&checksum);
    let mut request_guard = ImportGuard::new(2, &budget).unwrap();
    drop(
        plan.import_step(
            pc,
            first,
            0,
            nonce,
            MaterialPacket::from_bytes(&original, &budget).unwrap(),
            &mut request_guard,
        )
        .unwrap(),
    );
    assert!(matches!(
        plan.import_step(
            pc,
            second,
            0,
            nonce,
            MaterialPacket::from_bytes(&fresh, &budget).unwrap(),
            &mut request_guard
        ),
        Err(Error::Consumed)
    ));
    // A fresh per-kernel guard silently accepts the same (role,nonce).
    let mut replacement_guard = ImportGuard::new(2, &budget).unwrap();
    drop(
        plan.import_step(
            pc,
            second,
            0,
            nonce,
            MaterialPacket::from_bytes(&fresh, &budget).unwrap(),
            &mut replacement_guard,
        )
        .unwrap(),
    );
    // Old, unretagged bytes still fail the immutable expected context. This
    // narrower fact alone is insufficient to justify dropping the global ledger.
    let mut guard = ImportGuard::new(2, &budget).unwrap();
    assert!(matches!(
        plan.import_step(
            pc,
            second,
            0,
            nonce,
            MaterialPacket::from_bytes(&original, &budget).unwrap(),
            &mut guard
        ),
        Err(Error::Context)
    ));
    let mut guard = ImportGuard::new(2, &budget).unwrap();
    assert!(matches!(
        plan.import_step(
            pc,
            first,
            1,
            nonce,
            MaterialPacket::from_bytes(&original, &budget).unwrap(),
            &mut guard
        ),
        Err(Error::Context)
    ));
}

fn fixture(layers: u32, initial: u64, selections: u64) -> Program {
    fixture_schedule(
        layers,
        initial,
        selections,
        crate::fss_decoder::OnlineSchedule::Serial,
    )
}

fn fixture_schedule(
    layers: u32,
    initial: u64,
    selections: u64,
    online: crate::fss_decoder::OnlineSchedule,
) -> Program {
    let config = json!({"model_type":"gpt2","n_embd":2,"n_head":1,"n_layer":layers,"n_positions":8,"vocab_size":3,"n_inner":2});
    let plan = pllm_models::lower_model_json(
        &serde_json::to_vec(&config).unwrap(),
        DecoderWorkload {
            batch: 1,
            max_input_tokens: initial,
            max_new_tokens: selections,
        },
    )
    .unwrap();
    let source = source(&plan);
    Program::compile_with_schedule(
        &plan,
        source,
        selections as usize,
        Limits::default(),
        online,
    )
    .unwrap()
}
fn source(plan: &DecoderPlan) -> Source {
    let mut tensors: Vec<Tensor> = Vec::new();
    let mut linear = 0;
    let mut norm = 0;
    for op in &plan.prefill.operations {
        let Some(id) = op.attributes["weight"].as_str() else {
            continue;
        };
        if tensors.iter().any(|t| t.id() == id) {
            continue;
        }
        match op.operator {
            Op::TokenLookup => {
                let position = op.inputs[0] != "input.tokens";
                let rows = if position { 8 } else { 3 };
                let codes: Vec<_> = (0..rows)
                    .flat_map(|r| {
                        (0..2).map(move |c| {
                            if position {
                                ((r * 3 + c * 11) % 13 - 6) * 128
                            } else {
                                ((r * 7 + c * 5) % 17 - 8) * 256
                            }
                        })
                    })
                    .collect();
                tensors.push(Tensor::from_q12(id, &[rows as usize, 2], &codes).unwrap());
            }
            Op::LayerNorm => {
                let (gamma, beta) = match norm % 3 {
                    0 => ([4096, 4160], [32, -32]),
                    1 => ([4032, 4096], [-32, 64]),
                    _ => ([4160, 4032], [0, 32]),
                };
                norm += 1;
                tensors.push(Tensor::from_q12(id, &[2], &gamma).unwrap());
                tensors.push(
                    Tensor::from_q12(op.attributes["bias"].as_str().unwrap(), &[2], &beta).unwrap(),
                );
            }
            Op::Linear => {
                let kind = linear % 4;
                let columns = if kind == 0 { 6 } else { 2 };
                let mut values = Vec::new();
                for c in 0..2 {
                    for r in 0..columns {
                        values.push(((r * 7 + c * 3 + kind * 5) % 11 - 5) * 64);
                    }
                }
                let bias: Vec<_> = (0..columns).map(|r| ((r + kind) % 5 - 2) * 32).collect();
                tensors.push(Tensor::from_q12(id, &[2, columns as usize], &values).unwrap());
                tensors.push(
                    Tensor::from_q12(
                        op.attributes["bias"].as_str().unwrap(),
                        &[columns as usize],
                        &bias,
                    )
                    .unwrap(),
                );
                linear += 1;
            }
            _ => panic!("unexpected source"),
        }
    }
    Source::new(tensors).unwrap()
}
fn context(program: &Program) -> Context {
    Context {
        plan: program.digest(),
        session: [7; 32],
        operation: [8; 32],
        first_tensor_index: 0,
    }
}
fn same_context(a: Context, b: Context) -> bool {
    (a.plan, a.session, a.operation, a.first_tensor_index)
        == (b.plan, b.session, b.operation, b.first_tensor_index)
}
fn same_kernel(a: Kernel, b: Kernel) -> bool {
    a.ordinal == b.ordinal && a.plan_digest == b.plan_digest && same_context(a.context, b.context)
}

struct Queue<T> {
    state: Mutex<(VecDeque<T>, bool)>,
    changed: Condvar,
}
impl<T> Queue<T> {
    fn new() -> Self {
        Self {
            state: Mutex::new((VecDeque::new(), false)),
            changed: Condvar::new(),
        }
    }
    fn send(&self, value: T) -> Result<(), Error> {
        let mut s = self.state.lock().unwrap();
        while s.0.len() == 1 && !s.1 {
            s = self.changed.wait(s).unwrap();
        }
        if s.1 {
            return Err(Error::Consumed);
        }
        s.0.push_back(value);
        self.changed.notify_all();
        Ok(())
    }
    fn receive(&self) -> Result<T, Error> {
        let mut s = self.state.lock().unwrap();
        while s.0.is_empty() && !s.1 {
            s = self.changed.wait(s).unwrap();
        }
        let out = s.0.pop_front().ok_or(Error::Consumed);
        self.changed.notify_all();
        out
    }
    fn drained(&self) -> Result<(), Error> {
        let mut s = self.state.lock().unwrap();
        while !s.0.is_empty() && !s.1 {
            s = self.changed.wait(s).unwrap();
        }
        if s.1 {
            Err(Error::Consumed)
        } else {
            Ok(())
        }
    }
    fn close(&self) {
        let mut s = self.state.lock().unwrap();
        s.1 = true;
        s.0.clear();
        self.changed.notify_all();
    }
    fn len(&self) -> usize {
        self.state.lock().unwrap().0.len()
    }
}
struct Cancel {
    close: Vec<Box<dyn Fn() + Send + Sync>>,
}
impl Cancel {
    fn all(&self) {
        for f in &self.close {
            f();
        }
    }
}
struct Material {
    meta: MaterialRequest,
    bytes: Zeroizing<Vec<u8>>,
}
struct Frame {
    meta: PeerRequest,
    bytes: Zeroizing<Vec<u8>>,
}
#[derive(Default)]
struct Counts {
    dealer: AtomicUsize,
    worker: [AtomicUsize; 2],
    delivered: AtomicUsize,
}
struct DealerEndpoint {
    material: [Arc<Queue<Material>>; 2],
    cancel: Arc<Cancel>,
    counts: Arc<Counts>,
    settled: bool,
    fail_after: Option<usize>,
    audit: Option<Vec<MaterialRequest>>,
}
impl DealerTransport for DealerEndpoint {
    fn deliver(&mut self, meta: MaterialRequest, packet: &[u8]) -> Result<(), Error> {
        if let Some(records) = &mut self.audit {
            records.push(meta);
        }
        let n = self.counts.delivered.fetch_add(1, Ordering::SeqCst);
        if self.fail_after == Some(n) {
            return Err(Error::Context);
        }
        self.material[meta.role as usize].send(Material {
            meta,
            bytes: Zeroizing::new(packet.to_vec()),
        })
    }
    fn finish(&mut self) -> Result<(), Error> {
        for q in &self.material {
            q.drained()?;
        }
        self.settled = true;
        Ok(())
    }
    fn cancel(&mut self) {
        if !self.settled {
            self.settled = true;
            self.counts.dealer.fetch_add(1, Ordering::SeqCst);
            self.cancel.all();
        }
    }
}
impl Drop for DealerEndpoint {
    fn drop(&mut self) {
        if !self.settled {
            self.cancel();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    None,
    CorruptMaterial,
    ReplayMaterial,
    ReplayMaterialAfter4096,
    DowngradeMaterial,
    NoReply,
    DoubleWrite,
    CallbackError,
    CorruptFrame,
    ReplayFrame,
    FinishError,
    Panic,
}
struct RoleEndpoint {
    role: u8,
    material: Arc<Queue<Material>>,
    send: Arc<Queue<Frame>>,
    receive: Arc<Queue<Frame>>,
    cancel: Arc<Cancel>,
    counts: Arc<Counts>,
    settled: bool,
    fault: Fault,
    material_calls: usize,
    frame_calls: usize,
    saved: Option<Zeroizing<Vec<u8>>>,
    trace: Trace,
    audit: Option<SiluAudit>,
}
impl WorkerTransport for RoleEndpoint {
    fn material(&mut self, meta: MaterialRequest, reply: &mut Reply) -> Result<(), Error> {
        // Classify at callback entry, before dequeue, validation or Reply::write.
        let silu_epoch = self.audit.as_mut().and_then(|audit| audit.request(meta));
        let packet = self.material.receive()?;
        if !same_kernel(meta.kernel, packet.meta.kernel)
            || meta.pc != packet.meta.pc
            || meta.role != packet.meta.role
        {
            return Err(Error::Context);
        }
        self.material_calls += 1;
        let mut bytes = packet.bytes;
        if let Some(audit) = &mut self.audit {
            if audit.replay && self.role == 1 {
                if silu_epoch == Some(0) && audit.saved.is_none() {
                    audit.saved = Some((meta, Zeroizing::new(bytes.to_vec())));
                } else if silu_epoch == Some(1) && !audit.injected {
                    if let Some((old, saved)) = &audit.saved {
                        if old.kernel.plan_digest == meta.kernel.plan_digest && old.pc == meta.pc {
                            // Genuine current request/packet passed the unchanged checks above.
                            assert!(!same_context(old.kernel.context, meta.kernel.context));
                            audit.injected = true;
                            return reply.write(saved);
                        }
                    }
                }
            }
        }
        match self.fault {
            Fault::Panic => panic!("injected consumer drop"),
            Fault::CallbackError => return Err(Error::Context),
            Fault::CorruptMaterial => {
                let n = bytes.len() - 1;
                bytes[n] ^= 1;
            }
            Fault::DowngradeMaterial => bytes[7] = b'0',
            Fault::NoReply => return Ok(()),
            Fault::DoubleWrite => {
                reply.write(&bytes)?;
                assert!(reply.write(&bytes).is_err());
                return Ok(());
            }
            Fault::ReplayMaterial => {
                if let Some(saved) = &self.saved {
                    return reply.write(saved);
                }
                self.saved = Some(Zeroizing::new(bytes.to_vec()));
            }
            Fault::ReplayMaterialAfter4096 => {
                if self.material_calls > 4096 {
                    return reply.write(self.saved.as_ref().unwrap());
                }
                if self.saved.is_none() {
                    self.saved = Some(Zeroizing::new(bytes.to_vec()));
                }
            }
            _ => {}
        }
        reply.write(&bytes)
    }
    fn exchange(
        &mut self,
        meta: PeerRequest,
        frame: &[u8],
        reply: &mut Reply,
    ) -> Result<(), Error> {
        self.send.send(Frame {
            meta,
            bytes: Zeroizing::new(frame.to_vec()),
        })?;
        let peer = self.receive.receive()?;
        if !same_kernel(meta.kernel, peer.meta.kernel)
            || meta.frame != peer.meta.frame
            || meta.role == peer.meta.role
        {
            return Err(Error::Context);
        }
        self.frame_calls += 1;
        let mut bytes = peer.bytes;
        if self.fault == Fault::CorruptFrame {
            bytes[0] ^= 1;
        }
        if self.fault == Fault::ReplayFrame {
            if let Some(saved) = &self.saved {
                return reply.write(saved);
            }
            self.saved = Some(Zeroizing::new(bytes.to_vec()));
        }
        reply.write(&bytes)
    }
    fn finish(&mut self) -> Result<(), Error> {
        if self.fault == Fault::FinishError {
            return Err(Error::Context);
        }
        self.material.drained()?;
        self.send.drained()?;
        self.receive.drained()?;
        self.settled = true;
        Ok(())
    }
    fn cancel(&mut self) {
        if !self.settled {
            self.settled = true;
            self.counts.worker[self.role as usize].fetch_add(1, Ordering::SeqCst);
            self.saved = None;
            if let Some(audit) = &mut self.audit {
                audit.saved = None;
            }
            self.cancel.all();
        }
    }
    fn observe(&mut self, selection: usize, node: usize, shape: &[usize], shares: &[u64]) {
        if let Some(audit) = &mut self.audit {
            audit.observe(selection, node, shape, shares);
        }
        self.trace
            .push((selection, node, Zeroizing::new(shares.to_vec())));
    }
}
impl Drop for RoleEndpoint {
    fn drop(&mut self) {
        if !self.settled {
            self.cancel();
        }
    }
}
struct Inspection {
    materials: [Arc<Queue<Material>>; 2],
    frames: [Arc<Queue<Frame>>; 2],
    counts: Arc<Counts>,
}
impl Inspection {
    fn drained(&self) {
        for q in &self.materials {
            assert_eq!(q.len(), 0);
        }
        for q in &self.frames {
            assert_eq!(q.len(), 0);
        }
    }
}
fn endpoints(fault: Fault) -> (DealerEndpoint, [RoleEndpoint; 2], Inspection) {
    let material = [Arc::new(Queue::new()), Arc::new(Queue::new())];
    let frames = [Arc::new(Queue::new()), Arc::new(Queue::new())];
    let mut close: Vec<Box<dyn Fn() + Send + Sync>> = Vec::new();
    for q in &material {
        let q = Arc::clone(q);
        close.push(Box::new(move || q.close()));
    }
    for q in &frames {
        let q = Arc::clone(q);
        close.push(Box::new(move || q.close()));
    }
    let cancel = Arc::new(Cancel { close });
    let counts = Arc::new(Counts::default());
    let dealer = DealerEndpoint {
        material: material.clone(),
        cancel: cancel.clone(),
        counts: counts.clone(),
        settled: false,
        fail_after: None,
        audit: None,
    };
    let roles = std::array::from_fn(|role| RoleEndpoint {
        role: role as u8,
        material: material[role].clone(),
        send: frames[role].clone(),
        receive: frames[1 - role].clone(),
        cancel: cancel.clone(),
        counts: counts.clone(),
        settled: false,
        fault: if role == 1 { fault } else { Fault::None },
        material_calls: 0,
        frame_calls: 0,
        saved: None,
        trace: Vec::new(),
        audit: None,
    });
    (
        dealer,
        roles,
        Inspection {
            materials: material,
            frames,
            counts,
        },
    )
}

type Execution = (Result<TokenShares, Error>, Trace);

// Optional test-only audit of the real dispatch loop. None preserves every
// legacy endpoint/fault default. Dealer records have no invented node cursor.
struct SiluAudit {
    cursor: (usize, usize),
    nodes: usize,
    activation: usize,
    input: usize,
    requests: Vec<(usize, MaterialRequest)>,
    inputs: Trace,
    outputs: Trace,
    replay: bool,
    saved: Option<(MaterialRequest, Zeroizing<Vec<u8>>)>,
    injected: bool,
}
impl SiluAudit {
    fn new(program: &Program, activation: usize, input: usize, replay: bool) -> Self {
        Self {
            cursor: (0, 0), nodes: program.nodes.len(), activation, input,
            requests: Vec::new(), inputs: Vec::new(), outputs: Vec::new(),
            replay, saved: None, injected: false,
        }
    }
    fn request(&mut self, meta: MaterialRequest) -> Option<usize> {
        if self.cursor.1 != self.activation { return None; }
        let epoch = self.cursor.0;
        self.requests.push((epoch, meta));
        Some(epoch)
    }
    fn observe(&mut self, epoch: usize, node: usize, shape: &[usize], shares: &[u64]) {
        assert_eq!(self.cursor, (epoch, node));
        if node == self.input || node == self.activation {
            assert_eq!(shape, [1, 4, 1]);
            assert_eq!(shares.len(), 4);
            let records = if node == self.input { &mut self.inputs } else { &mut self.outputs };
            records.push((epoch, node, Zeroizing::new(shares.to_vec())));
        }
        // Observation is of a completed node. Callbacks belong to the NEXT node.
        self.cursor = if node + 1 == self.nodes { (epoch + 1, 0) } else { (epoch, node + 1) };
    }
}

// The fixture's proved input corridor uses seven one-use steps per lane.
const SILU_FIXTURE_MATERIAL_STEPS: usize = 7;

fn silu_transport_fixture(mode: crate::fss_decoder::OnlineSchedule) -> (Program, usize, usize) {
    use crate::fss_decoder::{program::Code, RotaryCoefficients};
    use pllm_garble::fusefss_backend::composition::{cache, gates};
    let config = json!({"model_type":"qwen2","hidden_size":2,"intermediate_size":1,
        "num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,
        "vocab_size":3,"max_position_embeddings":5,"hidden_act":"silu",
        "rms_norm_eps":"0.000001","rope_theta":10000,"tie_word_embeddings":true});
    let geometry = DecoderPlan::validated_phase_geometry(2, 3).unwrap();
    assert_eq!(geometry.padded_rows(), 4);
    let semantic = pllm_models::lower_model_json(&serde_json::to_vec(&config).unwrap(), DecoderWorkload {
        batch: 1, max_input_tokens: 2, max_new_tokens: 3,
    }).unwrap();
    let mut tensors: Vec<Tensor> = Vec::new();
    let mut rotary = Vec::new();
    let mut linear = 0;
    let mut norm = 0;
    for op in &semantic.prefill.operations {
        if op.operator == Op::RotaryEmbedding {
            // Authorial identity rotary fixture, NOT normal RoPE coefficients.
            rotary.push(RotaryCoefficients::from_f32(&op.id, 10000, [4, 2], &[1.; 8], &[0.; 8]).unwrap());
        }
        let Some(id) = op.attributes["weight"].as_str() else { continue; };
        if tensors.iter().any(|t| t.id() == id) { continue; }
        match op.operator {
            Op::TokenLookup => {
                let values: Vec<_> = (0..3).flat_map(|r| (0..2).map(move |c| ((r * 7 + c * 5) % 17 - 8) * 256)).collect();
                tensors.push(Tensor::from_q12(id, &[3, 2], &values).unwrap());
            }
            Op::RmsNorm => {
                let gamma = match norm { 0 => [4096, 4160], 1 => [4032, 4096], _ => [4160, 4032] };
                norm += 1;
                tensors.push(Tensor::from_q12(id, &[2], &gamma).unwrap());
            }
            Op::Linear => {
                // Same seven-linear authorial formula as the dense source fixture;
                // [out,in], gate/up [1,2], down [2,1], including bias orientation.
                let (kind, offset) = [(0, 0), (0, 2), (0, 4), (1, 0), (4, 0), (2, 0), (3, 0)][linear];
                let rows = if matches!(linear, 4 | 5) { 1 } else { 2 };
                let columns = if linear == 6 { 1 } else { 2 };
                let values: Vec<_> = (offset..offset + rows as i64)
                    .flat_map(|r| (0..columns as i64).map(move |c| ((r * 7 + c * 3 + kind * 5) % 11 - 5) * 64)).collect();
                tensors.push(Tensor::from_q12(id, &[rows, columns], &values).unwrap());
                if let Some(bias) = op.attributes["bias"].as_str() {
                    let values: Vec<_> = (offset..offset + rows as i64).map(|r| ((r + kind) % 5 - 2) * 32).collect();
                    tensors.push(Tensor::from_q12(bias, &[rows], &values).unwrap());
                }
                linear += 1;
            }
            _ => panic!("unexpected authorial source artifact"),
        }
    }
    assert_eq!(linear, 7);
    let source = Source::new(tensors).unwrap().with_rotary(rotary).unwrap();
    let program = Program::compile_with_schedule(&semantic, source, 3, Limits::default(), mode).unwrap();
    assert_eq!((program.initial, program.selections, program.sequence), (2, 3, 4));
    let activations: Vec<_> = program.nodes.iter().enumerate().filter_map(|(node, n)| match n.code {
        Code::Activation { silu: true, input } => Some((node, input)), _ => None,
    }).collect();
    assert_eq!(activations.len(), 1);
    let (activation, input) = activations[0];
    assert_eq!(program.nodes[activation].shape, [1, 4, 1]);
    assert_eq!(program.nodes[input].shape, [1, 4, 1]);
    assert!(input < activation);
    // Bound the actual input corridor, never a guessed previous-node range.
    // This is template inspection only; runtime evidence comes from execute().
    {
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let tables = cache::SourceTableCache::new(program.digest(), cache::Limits {
            max_entries: cache::MAX_ENTRIES, max_retained_bytes: cache::MAX_RETAINED_BYTES,
        }, &budget).unwrap();
        let scalar = gates::silu_cached(program.nodes[input].range.gate(), &tables).unwrap().0;
        assert_eq!((scalar.input_bits().len(), scalar.output_count()), (1, 1));
        assert!(scalar.repetition_bound() >= 4);
        assert!(scalar.tensor_repetition_bound() >= 4);
        assert_eq!(scalar.material_steps().count(), SILU_FIXTURE_MATERIAL_STEPS);
    }
    (program, activation, input)
}

type AuditedSiluExecution = (
    Result<(), Error>, DealerEndpoint,
    [(Result<TokenShares, Error>, RoleEndpoint); 2], Inspection,
);
fn silu_transport_run(program: &Program, activation: usize, input: usize, replay: bool) -> AuditedSiluExecution {
    let (mut dealer, [mut left, mut right], inspection) = endpoints(Fault::None);
    dealer.audit = Some(Vec::new());
    left.audit = Some(SiluAudit::new(program, activation, input, false));
    right.audit = Some(SiluAudit::new(program, activation, input, replay));
    let mut context = context(program);
    context.session = [if replay { 91 } else { 90 }; 32];
    context.session[0] = match program.online {
        crate::fss_decoder::OnlineSchedule::Serial => 1,
        crate::fss_decoder::OnlineSchedule::WavefrontV1 => 2,
        crate::fss_decoder::OnlineSchedule::TensorV1 => 3,
        crate::fss_decoder::OnlineSchedule::TensorRmsV1 => 4,
    };
    let [input_a, input_b] = inputs(program);
    let (d, a, b) = thread::scope(|scope| {
        let d = scope.spawn(move || {
            let result = prepare(program, context, &mut dealer);
            (result, dealer)
        });
        let a = scope.spawn(move || {
            let result = execute(program, 0, context, input_a, &mut left);
            (result, left)
        });
        let b = scope.spawn(move || {
            let result = execute(program, 1, context, input_b, &mut right);
            (result, right)
        });
        (d.join().unwrap(), a.join().unwrap(), b.join().unwrap())
    });
    (d.0, d.1, [a, b], inspection)
}

fn silu_transport_identity(a: MaterialRequest, b: MaterialRequest) -> bool {
    a.role == b.role && a.pc == b.pc && same_kernel(a.kernel, b.kernel)
        && a.packet_bytes_bound == b.packet_bytes_bound
}

fn silu_transport_material_counts(mode: crate::fss_decoder::OnlineSchedule, dealer: &DealerEndpoint, roles: [&RoleEndpoint; 2]) {
    use std::collections::{BTreeMap, BTreeSet};
    let steps_per_epoch = 4 * SILU_FIXTURE_MATERIAL_STEPS;
    let (invocations, pcs) = if mode == crate::fss_decoder::OnlineSchedule::Serial {
        (12, SILU_FIXTURE_MATERIAL_STEPS)
    } else {
        (3, steps_per_epoch)
    };
    let deliveries = dealer.audit.as_ref().unwrap();
    let mut matched = BTreeSet::new();
    for (role, endpoint) in roles.into_iter().enumerate() {
        let audit = endpoint.audit.as_ref().unwrap();
        assert_eq!(audit.requests.len(), 3 * steps_per_epoch);
        let mut unique = BTreeSet::new();
        let mut kernels = BTreeMap::new();
        for &(epoch, request) in &audit.requests {
            assert_eq!(request.role as usize, role);
            assert!(unique.insert((request.kernel.context.operation, request.pc)));
            kernels.entry(request.kernel.ordinal).or_insert_with(Vec::new).push(request);
            for &(other_epoch, other) in &audit.requests {
                if epoch != other_epoch {
                    assert!(!same_context(request.kernel.context, other.kernel.context));
                }
            }
            // Classify real dealer entries using holder identities, not timing or
            // thread-cross-role ordering. Tensor iterator exposes each lane PC.
            let found: Vec<_> = deliveries.iter().enumerate()
                .filter(|(_, delivery)| silu_transport_identity(request, **delivery)).collect();
            assert_eq!(found.len(), 1);
            assert!(matched.insert(found[0].0));
        }
        assert_eq!(kernels.len(), invocations);
        for epoch in 0..3 {
            assert_eq!(
                audit.requests.iter().filter(|(actual, _)| *actual == epoch).count(),
                steps_per_epoch,
            );
        }
        for requests in kernels.values() {
            assert_eq!(requests.len(), pcs);
            assert_eq!(requests.iter().map(|request| request.pc).collect::<BTreeSet<_>>().len(), pcs);
            for request in requests {
                assert!(same_kernel(requests[0].kernel, request.kernel));
            }
        }
    }
    assert_eq!(matched.len(), 2 * 3 * steps_per_epoch);
}

fn silu_transport_open_signed(a: &[u64], b: &[u64]) -> Vec<i64> {
    assert_eq!(a.len(), b.len());
    open(a, b).into_iter().map(|word| {
        if word & (1 << 49) != 0 { word as i64 - (1i64 << 50) } else { word as i64 }
    }).collect()
}

#[test]
fn silu_three_epochs_execute_padded_rows_with_real_material() {
    use crate::fss_decoder::OnlineSchedule::{Serial, TensorV1, WavefrontV1};
    let mut baseline = None;
    for mode in [Serial, WavefrontV1, TensorV1] {
        let (program, activation, input) = silu_transport_fixture(mode);
        let (dealer_result, dealer, [(a, left), (b, right)], inspection) =
            silu_transport_run(&program, activation, input, false);
        dealer_result.unwrap();
        let tokens = open(a.unwrap().values(), b.unwrap().values());
        assert_eq!(tokens.len(), 3);
        assert!(dealer.settled && left.settled && right.settled);
        inspection.drained();
        silu_transport_material_counts(mode, &dealer, [&left, &right]);
        let la = left.audit.as_ref().unwrap();
        let ra = right.audit.as_ref().unwrap();
        assert_eq!((la.inputs.len(), ra.inputs.len(), la.outputs.len(), ra.outputs.len()), (3, 3, 3, 3));
        assert_eq!(la.cursor, (3, 0));
        assert_eq!(ra.cursor, (3, 0));
        let mut clear_inputs = Vec::new();
        let mut clear_outputs = Vec::new();
        for epoch in 0..3 {
            assert_eq!((la.inputs[epoch].0, ra.inputs[epoch].0, la.outputs[epoch].0, ra.outputs[epoch].0), (epoch, epoch, epoch, epoch));
            let x = silu_transport_open_signed(&la.inputs[epoch].2, &ra.inputs[epoch].2);
            let y = silu_transport_open_signed(&la.outputs[epoch].2, &ra.outputs[epoch].2);
            assert_eq!((x.len(), y.len()), (4, 4));
            for (&x, &y) in x.iter().zip(&y) {
                let r = x.div_euclid(64);
                let i = r.unsigned_abs().min(1023) as usize;
                let expected = (if r >= 0 { x } else { 0 }) - frozen_activation_values::SILU[i] as i64;
                assert_eq!(y, expected, "mode={mode:?},epoch={epoch},input={x}");
            }
            clear_inputs.extend(x);
            clear_outputs.extend(y);
        }
        assert_eq!((clear_inputs.len(), clear_outputs.len()), (12, 12));
        assert!(clear_outputs.iter().any(|&value| value != 0));
        let actual = (clear_inputs, clear_outputs, tokens);
        if let Some(expected) = &baseline { assert_eq!(&actual, expected); }
        else { baseline = Some(actual); }
    }
}

#[test]
fn silu_cross_epoch_material_replay_burns_request() {
    use crate::fss_decoder::OnlineSchedule::{Serial, TensorV1, WavefrontV1};
    for mode in [Serial, WavefrontV1, TensorV1] {
        let (program, activation, input) = silu_transport_fixture(mode);
        // Fresh request per mode, no retry, limit changes or native-error taxonomy claim.
        let (_dealer_result, dealer, [(a, left), (b, right)], inspection) =
            silu_transport_run(&program, activation, input, true);
        assert!(a.is_err(), "{mode:?}: no accepted left final tokens");
        assert!(b.is_err(), "{mode:?}: no accepted right final tokens");
        assert!(dealer.settled && left.settled && right.settled);
        let audit = right.audit.as_ref().unwrap();
        assert!(audit.injected);
        assert!(audit.saved.is_none());
        assert_eq!(inspection.counts.worker[1].load(Ordering::SeqCst), 1);
        for endpoint in [&left, &right] {
            let audit = endpoint.audit.as_ref().unwrap();
            assert_eq!(audit.outputs.len(), 1);
            assert_eq!(audit.outputs[0].0, 0);
            assert!(!audit.outputs.iter().any(|record| record.0 == 1));
            assert!(endpoint.saved.is_none());
        }
        inspection.drained();
        for queue in &inspection.materials {
            let state = queue.state.lock().unwrap();
            assert!(state.1 && state.0.is_empty());
        }
        for queue in &inspection.frames {
            let state = queue.state.lock().unwrap();
            assert!(state.1 && state.0.is_empty());
        }
        drop((left, right, dealer));
        inspection.drained();
    }
}

#[test]
fn wavefront_wire_preserves_complete_tensors_with_fewer_rounds_and_burns_failures() {
    let serial = fixture(1, 2, 2);
    let wave = fixture_schedule(1, 2, 2, crate::fss_decoder::OnlineSchedule::WavefrontV1);
    assert_eq!(serial.source_digest(), wave.source_digest());
    assert_ne!(serial.digest(), wave.digest());
    let a = admit(&serial, context(&serial)).unwrap();
    let b = admit(&wave, context(&wave)).unwrap();
    assert!(b.frames_per_party() < a.frames_per_party() / 2);
    assert!(b.combined_reservation_bytes() <= MAX_ALLOCATION_BYTES);
    let (dealer, sa, sb, si) = serialized(&serial, Fault::None);
    dealer.unwrap();
    si.drained();
    let (dealer, wa, wb, wi) = serialized(&wave, Fault::None);
    dealer.unwrap();
    wi.drained();
    assert_eq!(
        open(wa.0.unwrap().values(), wb.0.unwrap().values()),
        open(sa.0.unwrap().values(), sb.0.unwrap().values())
    );
    assert_eq!(wa.1.len(), sa.1.len());
    for ((a, b), (c, d)) in wa.1.iter().zip(&wb.1).zip(sa.1.iter().zip(&sb.1)) {
        assert_eq!((a.0, a.1), (c.0, c.1));
        assert_eq!(open(&a.2, &b.2), open(&c.2, &d.2));
    }
    for fault in [
        Fault::ReplayMaterial,
        Fault::CorruptMaterial,
        Fault::CorruptFrame,
        Fault::ReplayFrame,
        Fault::NoReply,
        Fault::FinishError,
    ] {
        let (_, a, b, inspection) = serialized(&wave, fault);
        assert!(a.0.is_err() || b.0.is_err(), "{fault:?}");
        inspection.drained();
    }
}
fn inputs(program: &Program) -> [Zeroizing<Vec<u64>>; 2] {
    let left: Vec<_> = (0..program.initial_tokens())
        .map(|i| 123456789 + i as u64 * 31)
        .collect();
    let right = left
        .iter()
        .enumerate()
        .map(|(i, &share)| (1 + i as u64 % 2).wrapping_sub(share) & MASK)
        .collect();
    [Zeroizing::new(left), Zeroizing::new(right)]
}
fn serialized(
    program: &Program,
    fault: Fault,
) -> (Result<(), Error>, Execution, Execution, Inspection) {
    let (mut dealer, [mut left, mut right], inspection) = endpoints(fault);
    let context = context(program);
    let [input_a, input_b] = inputs(program);
    let result = thread::scope(|scope| {
        let d = scope.spawn(move || prepare(program, context, &mut dealer));
        let a = scope.spawn(move || {
            let r = execute(program, 0, context, input_a, &mut left);
            (r, std::mem::take(&mut left.trace))
        });
        let b = scope.spawn(move || {
            let r = execute(program, 1, context, input_b, &mut right);
            (r, std::mem::take(&mut right.trace))
        });
        (d.join().unwrap(), a.join().unwrap(), b.join().unwrap())
    });
    (result.0, result.1, result.2, inspection)
}

#[test]
fn selected_program_transport_failure_burns_and_rejects_replay() {
    // Retain actual endpoint state after execute returns, before endpoint Drop.
    // NativeRole and its request-long ImportGuard remain owned by execute;
    // their retirement is lexical, not a measured zero-allocation assertion.
    fn serialized_with_endpoint_state(
        program: &Program, fault: Fault,
    ) -> (Result<(), Error>, [(Result<TokenShares, Error>, RoleEndpoint); 2], Inspection) {
        let (mut dealer, [mut left, mut right], inspection) = endpoints(fault);
        let context = context(program);
        let [input_a, input_b] = inputs(program);
        let (dealer_result, roles) = thread::scope(|scope| {
            let d = scope.spawn(move || prepare(program, context, &mut dealer));
            let a = scope.spawn(move || {
                let result = execute(program, 0, context, input_a, &mut left);
                (result, left)
            });
            let b = scope.spawn(move || {
                let result = execute(program, 1, context, input_b, &mut right);
                (result, right)
            });
            (d.join().unwrap(), [a.join().unwrap(), b.join().unwrap()])
        });
        (dealer_result, roles, inspection)
    }

    let imported = crate::fss_decoder::runtime::selected_transport_fixture();
    let program = &imported.program;
    assert!(program.original.is_some());
    // Each scenario owns one fresh request; never retry a failed request or
    // resume a suffix with new funding/material. All execution limits unchanged.
    for fault in [Fault::ReplayMaterial, Fault::FinishError] {
        let (_dealer_result, [(left_result, left), (right_result, right)], inspection) =
            serialized_with_endpoint_state(program, fault);
        assert!(right_result.is_err(), "{fault:?}: no accepted right TokenShares");
        assert!(right.settled);
        assert!(right.saved.is_none());
        assert_eq!(inspection.counts.worker[1].load(Ordering::SeqCst), 1);
        match fault {
            Fault::ReplayMaterial => {
                // Existing endpoint forwards the genuine first packet unchanged,
                // then replays it on the next material callback. Context/envelope
                // validation may reject before the nonce ledger: no narrower claim.
                assert!(right.material_calls >= 2);
                assert!(left_result.is_err(), "no accepted left TokenShares after replay");
                assert!(left.settled);
            }
            Fault::FinishError => {
                // Internal observations prove completed computation reached the
                // rejecting finish boundary; they are not published TokenShares.
                assert_eq!(right.trace.len(), program.nodes.len() * program.selections);
                let last = right.trace.last().unwrap();
                assert_eq!((last.0, last.1), (program.selections - 1, program.nodes.len() - 1));
                // Left may legitimately finish before right rejects publication.
            }
            _ => unreachable!(),
        }
        inspection.drained();
        // Actual queue state is terminal, with no queued material/peer suffix.
        // Do not add a retry or a synthetic harness terminal-state flag.
        for queue in &inspection.materials {
            let state = queue.state.lock().unwrap();
            assert!(state.1);
            assert!(state.0.is_empty());
        }
        for queue in &inspection.frames {
            let state = queue.state.lock().unwrap();
            assert!(state.1);
            assert!(state.0.is_empty());
        }
        drop((left_result, right_result, left, right));
        assert_eq!(inspection.counts.worker[1].load(Ordering::SeqCst), 1);
        inspection.drained();
    }
    // Source-only test definition: selected fixture kernel/work admission and
    // execution are UNRUN. No Python Original-source authentication or general
    // production security qualification follows from these native assertions.
}

#[test]
fn single_peer_frame_bound_does_not_grow_with_cumulative_traffic() {
    let shorter = fixture(1, 1, 2);
    let longer = fixture(2, 1, 2);
    let a = admit(&shorter, context(&shorter)).unwrap();
    let b = admit(&longer, context(&longer)).unwrap();
    assert!(a.peer_frame_bytes_bound() > 0);
    assert!(a.peer_frame_bytes_bound() < shorter.resources().frame_bytes);
    assert_eq!(a.peer_frame_bytes_bound(), b.peer_frame_bytes_bound());
    assert!(b.frames_per_party() > a.frames_per_party());
    assert!(longer.resources().frame_bytes > shorter.resources().frame_bytes);
}

#[test]
fn admission_and_reply_caps_are_pre_input_and_consuming() {
    let program = fixture(1, 1, 2);
    let a = admit(&program, context(&program)).unwrap();
    assert_eq!(
        a.primitive_requests_per_party(),
        program.resources().primitive_requests_per_party
    );
    assert_eq!(a.guard_capacity(), a.primitive_requests_per_party());
    assert!(a.combined_reservation_bytes() <= MAX_ALLOCATION_BYTES);
    assert!(a.largest_packet_bytes() > ENVELOPE_BYTES);
    // A forged public cost cannot allocate or issue before overflow rejection.
    // Real larger schedules have their full exact ledger priced below.
    let mut too_large = fixture(2, 2, 2);
    too_large.resources.primitive_requests_per_party = usize::MAX;
    let (mut dealer, [mut role, _], inspection) = endpoints(Fault::None);
    assert!(matches!(
        prepare(&too_large, context(&too_large), &mut dealer),
        Err(Error::Resource)
    ));
    assert!(matches!(
        execute(
            &too_large,
            0,
            context(&too_large),
            Zeroizing::new(vec![0, 0]),
            &mut role
        ),
        Err(Error::Resource)
    ));
    assert_eq!(inspection.counts.delivered.load(Ordering::SeqCst), 0);
    inspection.drained();
    Reply::with_bound(4, |reply| {
        assert_eq!(reply.bound(), 4);
        assert!(reply.write(&[1, 2, 3, 4, 5]).is_err());
        assert!(reply.bytes().is_err());
        assert!(reply.write(&[1]).is_err());
        Ok(())
    })
    .unwrap();
    Reply::with_bound(4, |reply| {
        reply.write(&[1]).unwrap();
        assert!(reply.write(&[2]).is_err());
        assert!(reply.bytes().is_err());
        Ok(())
    })
    .unwrap();
}

#[test]
fn material_and_peer_wire_failures_burn_and_drain() {
    let program = fixture(1, 1, 2);
    for fault in [
        Fault::CorruptMaterial,
        Fault::ReplayMaterial,
        Fault::DowngradeMaterial,
        Fault::NoReply,
        Fault::DoubleWrite,
        Fault::CallbackError,
        Fault::CorruptFrame,
        Fault::ReplayFrame,
    ] {
        let (_dealer, left, right, inspection) = serialized(&program, fault);
        assert!(right.0.is_err(), "{fault:?}");
        assert!(left.0.is_err(), "{fault:?}");
        assert_eq!(
            inspection.counts.worker[1].load(Ordering::SeqCst),
            1,
            "{fault:?}"
        );
        inspection.drained();
    }
}

#[test]
fn rejected_second_recipient_retires_first_delivery_and_wakes_consumer() {
    let program = fixture(1, 1, 2);
    let (mut dealer, [mut left, mut right], inspection) = endpoints(Fault::None);
    dealer.fail_after = Some(1);
    let context = context(&program);
    thread::scope(|scope| {
        let p = &program;
        let d = scope.spawn(move || prepare(p, context, &mut dealer));
        let a = scope.spawn(move || execute(p, 0, context, Zeroizing::new(vec![0]), &mut left));
        let b = scope.spawn(move || execute(p, 1, context, Zeroizing::new(vec![1]), &mut right));
        assert!(d.join().unwrap().is_err());
        assert!(a.join().unwrap().is_err());
        assert!(b.join().unwrap().is_err());
    });
    assert_eq!(inspection.counts.dealer.load(Ordering::SeqCst), 1);
    inspection.drained();
}

#[test]
fn consumer_unwind_cancels_without_peer_or_dealer_deadlock() {
    let program = fixture(1, 1, 2);
    let (mut dealer, [mut left, mut right], inspection) = endpoints(Fault::Panic);
    let context = context(&program);
    thread::scope(|scope| {
        let p = &program;
        let d = scope.spawn(move || prepare(p, context, &mut dealer));
        let a = scope.spawn(move || execute(p, 0, context, Zeroizing::new(vec![0]), &mut left));
        let b = scope.spawn(move || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                execute(p, 1, context, Zeroizing::new(vec![1]), &mut right)
            }))
        });
        assert!(b.join().unwrap().is_err());
        assert!(a.join().unwrap().is_err());
        assert!(d.join().unwrap().is_err());
    });
    inspection.drained();
}

#[test]
fn final_consumer_rejection_burns_output_and_drains() {
    let program = fixture(1, 1, 1);
    let (_dealer, _left, right, inspection) = serialized(&program, Fault::FinishError);
    assert!(right.0.is_err());
    assert_eq!(inspection.counts.worker[1].load(Ordering::SeqCst), 1);
    inspection.drained();
}

// Test-only direct native control: separate dealer thread, no wire export/import.
// This orchestrator holds both roles; no production transport implementation does.
fn direct_pair(
    plan: &Plan<'_>,
    context: Context,
    a: &[u64],
    b: &[u64],
) -> Result<[NativeOutput; 2], Error> {
    thread::scope(|scope| {
        let (send, recv) = mpsc::sync_channel::<usize>(0);
        let (material, materials) = mpsc::sync_channel(0);
        let dealer = scope.spawn(move || {
            while let Ok(pc) = recv.recv() {
                if material.send(plan.issue_step(pc, context)).is_err() {
                    break;
                }
            }
        });
        let mut a = plan.runtime(0, context, a)?;
        let mut b = plan.runtime(1, context, b)?;
        let mut x = a.poll()?;
        let mut y = b.poll()?;
        let result = loop {
            match (x, y) {
                (Event::NeedMaterial { pc: a_pc }, Event::NeedMaterial { pc: b_pc }) => {
                    if a_pc != b_pc {
                        return Err(Error::Context);
                    }
                    send.send(a_pc).map_err(|_| Error::Context)?;
                    let [left, right] = materials.recv().map_err(|_| Error::Context)??;
                    x = a.feed(left)?;
                    y = b.feed(right)?;
                }
                (Event::Frame(left), Event::Frame(right)) => {
                    x = a.advance(right.as_bytes())?;
                    y = b.advance(left.as_bytes())?;
                }
                (Event::Output(left), Event::Output(right)) => {
                    break Ok([
                        NativeOutput::from_native(left)?,
                        NativeOutput::from_native(right)?,
                    ])
                }
                _ => break Err(Error::Context),
            }
        };
        drop(send);
        drop(materials);
        dealer.join().unwrap();
        result
    })
}
struct DirectRequest {
    context: Context,
    digest: [u8; 32],
    input: Zeroizing<Vec<u64>>,
    reply: mpsc::SyncSender<Result<NativeOutput, Error>>,
}
struct Direct {
    role: u8,
    send: Option<mpsc::SyncSender<DirectRequest>>,
    recv: Option<mpsc::Receiver<DirectRequest>>,
    trace: Trace,
}
impl Driver for Direct {
    fn run(
        &mut self,
        context: Context,
        plan: &Plan<'_>,
        input: &[u64],
    ) -> Result<NativeOutput, Error> {
        if self.role == 1 {
            let (reply, receive) = mpsc::sync_channel(0);
            self.send
                .as_ref()
                .unwrap()
                .send(DirectRequest {
                    context,
                    digest: plan.digest(),
                    input: Zeroizing::new(input.to_vec()),
                    reply,
                })
                .map_err(|_| Error::Context)?;
            receive.recv().map_err(|_| Error::Context)?
        } else {
            let peer = self
                .recv
                .as_ref()
                .unwrap()
                .recv()
                .map_err(|_| Error::Context)?;
            if peer.digest != plan.digest() || !same_context(peer.context, context) {
                return Err(Error::Context);
            }
            let [a, b] = direct_pair(plan, context, input, &peer.input)?;
            peer.reply.send(Ok(b)).map_err(|_| Error::Context)?;
            Ok(a)
        }
    }
    fn cancel(&mut self) {}
    fn observe(&mut self, selection: usize, node: usize, _shape: &[usize], shares: &[u64]) {
        self.trace
            .push((selection, node, Zeroizing::new(shares.to_vec())));
    }
}
fn direct(program: &Program) -> [Execution; 2] {
    let (send, recv) = mpsc::sync_channel(0);
    let context = context(program);
    let [input_a, input_b] = inputs(program);
    thread::scope(|scope| {
        let a = scope.spawn(move || {
            let mut driver = Direct {
                role: 0,
                send: None,
                recv: Some(recv),
                trace: Vec::new(),
            };
            let result = Worker::new(program, 0, context, input_a)
                .unwrap()
                .execute(&mut driver);
            (result, driver.trace)
        });
        let b = scope.spawn(move || {
            let mut driver = Direct {
                role: 1,
                send: Some(send),
                recv: None,
                trace: Vec::new(),
            };
            let result = Worker::new(program, 1, context, input_b)
                .unwrap()
                .execute(&mut driver);
            (result, driver.trace)
        });
        [a.join().unwrap(), b.join().unwrap()]
    })
}
fn open(a: &[u64], b: &[u64]) -> Vec<u64> {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| a.wrapping_add(b) & MASK)
        .collect()
}

#[test]
fn serialized_three_actors_match_direct_native_full_tokens_and_observations() {
    let program = fixture(1, 1, 2);
    let tokens = serialized_matches_direct(&program);
    assert_eq!(tokens, [0, 0]);
}

#[test]
fn complete_larger_request_keeps_global_replay_ownership_and_exact_observations() {
    let program = fixture(2, 2, 2);
    let admission = admit(&program, context(&program)).unwrap();
    assert!(admission.primitive_requests_per_party() > 4096);
    assert_eq!(
        admission.guard_capacity(),
        admission.primitive_requests_per_party()
    );
    assert!(admission.combined_reservation_bytes() <= MAX_ALLOCATION_BYTES);
    assert_eq!(serialized_matches_direct(&program).len(), 2);

    // Replaying material after crossing the former ledger limit must still burn
    // the request and wake both other actors. No per-kernel ledger replacement.
    let (_, left, right, inspection) = serialized(&program, Fault::ReplayMaterialAfter4096);
    assert!(left.0.is_err());
    assert!(right.0.is_err());
    assert!(inspection.counts.delivered.load(Ordering::SeqCst) > 8192);
    assert_eq!(inspection.counts.worker[1].load(Ordering::SeqCst), 1);
    inspection.drained();
}

pub(in crate::fss_decoder) fn serialized_matches_direct(program: &Program) -> Vec<u64> {
    let (dealer, wire_a, wire_b, inspection) = serialized(program, Fault::None);
    dealer.unwrap();
    let a = wire_a.0.unwrap();
    let b = wire_b.0.unwrap();
    let tokens = open(a.values(), b.values());
    inspection.drained();
    assert_eq!(inspection.counts.dealer.load(Ordering::SeqCst), 0);
    assert_eq!(inspection.counts.worker[0].load(Ordering::SeqCst), 0);
    assert_eq!(inspection.counts.worker[1].load(Ordering::SeqCst), 0);
    let [control_a, control_b] = direct(program);
    let ca = control_a.0.unwrap();
    let cb = control_b.0.unwrap();
    assert_eq!(open(a.values(), b.values()), open(ca.values(), cb.values()));
    assert!(!wire_a.1.is_empty());
    assert_eq!(wire_a.1.len(), wire_b.1.len());
    assert_eq!(wire_a.1.len(), control_a.1.len());
    assert_eq!(wire_a.1.len(), control_b.1.len());
    for i in 0..wire_a.1.len() {
        let wa = &wire_a.1[i];
        let wb = &wire_b.1[i];
        let ca = &control_a.1[i];
        let cb = &control_b.1[i];
        assert_eq!((wa.0, wa.1), (ca.0, ca.1));
        assert_eq!((wb.0, wb.1), (cb.0, cb.1));
        assert_eq!(
            open(&wa.2, &wb.2),
            open(&ca.2, &cb.2),
            "selection={},node={}",
            wa.0,
            wa.1
        );
    }
    tokens
}
