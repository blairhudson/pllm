//! Genuine TokenLookup and first BF16 RMSNorm prefix. No CLEAR projection, SDK activation, Q18
//! reinterpretation, caller-supplied BF16, independent budget or external lease.
//! This private module is a child of the original raw custody implementation.
use super::*;

#[path = "raw_first_norm.rs"]
pub(super) mod raw_first_norm;
pub(in crate::replicated_decoder) use raw_first_norm::RawFirstNormActivation;

#[derive(Clone, Copy, PartialEq, Eq)]
struct LookupSpec {
    operation: usize,
    tensor: usize,
    shape: [usize; 3],
    vocabulary: usize,
}
impl LookupSpec {
    fn count(self) -> Result<usize,Error> { mul(self.shape[0],self.shape[1]) }
    fn lanes(self) -> Result<usize,Error> { mul(self.count()?,self.shape[2]) }
}

/// Complete immutable original request, not an equality label. Reader ownership
/// is transferred once, not borrowed from a caller or reconstructed from pins.
pub(in crate::replicated_decoder) struct AdmittedRawInput {
    tokens: Vec<u64>,
    origin: std::sync::Weak<RootedRawHost>,
    graph: RawGraph,
    spec: LookupSpec,
    charge: OwnedExternalCharge,
    reader: RawReader, // liveness clears LAST, after tokens and charge destruction
}
impl Drop for AdmittedRawInput {
    fn drop(&mut self) {
        self.tokens.fill(0);
        #[cfg(test)]
        TOKEN_DROP.with(|s|s.set(Some((self.tokens.iter().all(|x|*x==0),self.charge.budget().used_bytes()))));
        drop(std::mem::take(&mut self.tokens)); // deallocate BEFORE charge release
    }
}

/// Newly created consuming-host seam. Not a pre-existing declaration wrapper.
pub(in crate::replicated_decoder) struct PrivateSourceInstance {
    input: AdmittedRawInput,
}

struct LookupBuffer {
    words: Vec<u16>,
    scratch: [u8; FRAME],
    workspace: SourceDecodeWorkspace,
    charge: OwnedExternalCharge, // covers ALL prior fields, including capacity
}
impl Drop for LookupBuffer {
    fn drop(&mut self) {
        self.words.resize(self.words.capacity(),0); // initialize unused tail without growing
        self.words.fill(0);
        self.scratch.fill(0);
        #[cfg(test)]
        LOOKUP_DROP.with(|s|s.set(Some((self.words.iter().all(|x|*x==0)
            && self.scratch.iter().all(|x|*x==0),self.charge.budget().used_bytes()))));
        drop(std::mem::take(&mut self.words));
        // SourceDecodeWorkspace's existing Drop wipes it before charge refund.
    }
}

/// Owned immutable BF16 matrix [batch, original query rows, original width].
/// Original ordered token IDs, operation, header, files, directory and ledger
/// remain owned through every borrow. No constructor accepts numeric buffers.
pub(in crate::replicated_decoder) struct RawLookupActivation {
    buffer: LookupBuffer,
    source: PrivateSourceInstance, // source/input/reader drop AFTER numeric storage
}
impl RawLookupActivation {
    pub(in crate::replicated_decoder) fn shape(&self) -> [usize;3] { self.source.input.spec.shape }
    /// Numeric view only: cannot certify a different request/source/producer.
    pub(in crate::replicated_decoder) fn words(&self) -> &[u16] { &self.buffer.words }

    /// Exact source identity, never matching contents, publisher pins or labels.
    /// This check grants no construction/publication authority to the argument.
    pub(in crate::replicated_decoder) fn check_source(&self, host: &RawHost) -> Result<(),Error> {
        let inspection=self.source.input.reader.inspect_idle()?;
        let payload=inspection.parts();
        let _control=admit_reader(&payload,plus(crate::original_import::owner_guard_bytes::<LegacyCompanion>(),
            size_of::<OwnedExternalCharge>())?,64)?;
        if !self.source.input.reader.inner.same_root(&host.root) { return Err(Error::Binding); }
        check_legacy_parts(payload.physical,payload.companion,payload.final_custody)
    }

    #[cfg(test)]
    pub(super) fn tokens_for_tests(&self) -> &[u64] { &self.source.input.tokens }
    #[cfg(test)]
    pub(super) fn lookup_charge_for_tests(&self) -> (usize,usize) {
        (self.buffer.charge.payload_bytes(),self.buffer.charge.budget().used_bytes())
    }
}

fn graph_operations<'p>(payload: &'p RawRegistration<'_>, graph: RawGraph) -> &'p [pllm_models::ModelOperation] {
    let plan=payload.final_custody.original.plan();
    match graph { RawGraph::Prefill=>&plan.prefill.operations, RawGraph::Decode=>&plan.decode.operations }
}

// Only scalar counts for the quote. No semantic string/shape traversal or token
// validation/copy until this complete original-counter admission succeeds.
fn input_quote(payload: &RawRegistration, graph: RawGraph, count: usize) -> Result<(usize,u64),Error> {
    let ops=graph_operations(payload,graph).len();
    let tensors=payload.physical.inventory.tensors.len();
    let bytes=plus(mul(count,size_of::<u64>())?,plus(
        mul(3,size_of::<AdmittedRawInput>())?,mul(2,size_of::<Result<AdmittedRawInput,Error>>())?)?)?;
    let work=[mul(count,16)?,mul(ops,4*NAME+64)?,mul(tensors,NAME+1)?,512]
        .into_iter().try_fold(0,plus)?;
    Ok((bytes,u64::try_from(work).map_err(|_|Error::Bounds)?))
}

fn lookup_spec(payload: &RawRegistration, graph: RawGraph) -> Result<LookupSpec,Error> {
    #[cfg(test)]
    LOOKUP_SPEC_VISITS.with(|n|n.set(n.get()+1));
    check_legacy_parts(payload.physical,payload.companion,payload.final_custody)?;
    let ops=graph_operations(payload,graph);
    let mut selected=None;
    for (i,op) in ops.iter().enumerate() {
        // Model-neutral original graph input edge, not a caller operation name.
        if op.operator==pllm_models::ModelOperator::TokenLookup && op.inputs.len()==1
            && op.inputs[0]=="input.tokens" {
            if selected.replace(i).is_some() { return Err(Error::Binding); }
        }
    }
    let operation=selected.ok_or(Error::Binding)?;
    let op=&ops[operation];
    if op.output_shape.len()!=3 { return Err(Error::Shape); }
    let mut shape=[0usize;3];
    for (out,dimension) in shape.iter_mut().zip(&op.output_shape) {
        *out=usize::try_from(*dimension).map_err(|_|Error::Bounds)?;
        if *out==0 { return Err(Error::Shape); }
    }
    let name=original_weight(payload,graph,operation)?;
    let tensors=&payload.physical.inventory.tensors;
    let tensor=tensors.iter().position(|t|t.name==name).ok_or(Error::Binding)?;
    let weight=&tensors[tensor];
    if weight.rank!=2 || weight.dtype!=raw::RawScalarType::Bf16Le || weight.scale_index.is_some()
        || weight.scale.is_some() || weight.shape[0]==0 || weight.shape[1]!=shape[2]
        || weight.begin%2!=0 || weight.end.checked_sub(weight.begin)!=Some(
            u64::try_from(mul(weight.elements()?,2)?).map_err(|_|Error::Bounds)?) {
        return Err(Error::Shape);
    }
    let spec=LookupSpec {operation,tensor,shape,vocabulary:weight.shape[0]};
    if spec.count()?==0 || spec.count()?>MAX_VALUES || spec.lanes()?>MAX_VALUES { return Err(Error::Bounds); }
    Ok(spec)
}

impl RawReader {
    /// Caller IDs are REQUEST DATA only. Consumes this root's sole reader even
    /// on bounds/admission/late validation failure; never accepts caller BF16.
    pub(in crate::replicated_decoder) fn admit_tokens(self, graph: RawGraph, tokens: &[u64]) -> Result<AdmittedRawInput,Error> {
        let inspection=self.inspect_idle()?;
        let (bytes,work)=input_quote(&inspection.parts(),graph,tokens.len())?;
        let token=LegacyReaderOperation {inner:inspection.begin_operation()?};
        let (charge,spec)={
            let inspection=token.inspect()?;
            let payload=inspection.parts();
            let charge=admit_reader(&payload,bytes,work)?;
            let spec=lookup_spec(&payload,graph)?;
            if tokens.len()!=spec.count()? { return Err(Error::Shape); }
            // Bounded complete traversal only AFTER admission. No truncated row,
            // flat vector substitution, host usize truncation or modular IDs.
            for token in tokens {
                if usize::try_from(*token).map_err(|_|Error::Bounds)?>=spec.vocabulary { return Err(Error::Bounds); }
            }
            (charge,spec)
        };
        token.commit()?;
        #[cfg(test)]
        TOKEN_FACTORIES.with(|n|n.set(n.get()+1));
        let origin=self.inner.origin();
        let mut input=AdmittedRawInput {tokens:exact_vec(tokens.len())?,origin,graph,spec,charge,reader:self};
        input.tokens.extend_from_slice(tokens);
        Ok(input)
    }
}

// Full output capacity plus simultaneous input, full scratch, scalar workspace,
// vector/result/move owners and transition controls. Input remains separately
// charged. No temporary destination is allocated before this original admission.
fn lookup_quote(payload: &RawRegistration, input: &AdmittedRawInput) -> Result<(usize,u64),Error> {
    let (semantic_bytes,semantic_work)=input_quote(payload,input.graph,0)?;
    let lanes=input.spec.lanes()?;
    let rows=input.spec.count()?;
    let row_bytes=mul(input.spec.shape[2],2)?;
    let windows=mul(rows,ceil(row_bytes,FRAME)?)?;
    let bytes=[mul(lanes,size_of::<u16>())?,semantic_bytes,
        mul(3,size_of::<LookupBuffer>())?,mul(2,size_of::<Result<RawLookupActivation,Error>>())?,
        size_of::<RawLookupActivation>(),mul(2,size_of::<SourceDecodeWorkspace>())?,
        mul(4,size_of::<Arc<PublicFile>>())?,crate::original_import::owner_guard_bytes::<LegacyCompanion>(),
        mul(16,size_of::<u64>())?,size_of::<[u8;8]>()].into_iter().try_fold(0,plus)?;
    let work=[usize::try_from(semantic_work).map_err(|_|Error::Bounds)?,
        mul(lanes,32)?,mul(rows,64)?,mul(windows,64)?,mul(8,FRAME)?,512]
        .into_iter().try_fold(0,plus)?;
    Ok((bytes,u64::try_from(work).map_err(|_|Error::Bounds)?))
}

impl PrivateSourceInstance {
    pub(in crate::replicated_decoder) fn new(input: AdmittedRawInput) -> Self { Self {input} }

    /// Consumes the original request attempt. Any late error destroys and wipes
    /// partial output, retains original host roots, and cannot replay this input.
    pub(in crate::replicated_decoder) fn token_lookup(self) -> Result<RawLookupActivation,Error> {
        let original=self.input.origin.upgrade().ok_or(Error::Binding)?;
        if !self.input.reader.inner.same_root(&original) { return Err(Error::Binding); }
        let token=self.input.reader.begin_operation()?;
        let mut buffer={
            let inspection=token.inspect()?;
            let payload=inspection.parts();
            if !self.input.charge.is_for(payload.final_custody.original.budget()) { return Err(Error::Binding); }
            let (bytes,work)=lookup_quote(&payload,&self.input)?;
            let charge=admit_reader(&payload,bytes,work)?;
            if lookup_spec(&payload,self.input.graph)?!=self.input.spec { return Err(Error::Binding); }
            let spec=self.input.spec;
            if self.input.tokens.len()!=spec.count()? { return Err(Error::Binding); }
            let weight=&payload.physical.inventory.tensors[spec.tensor];
            let backing=payload.physical.files.get(weight.file).ok_or(Error::Binding)?;
            let original=backing.original.upgrade().ok_or(Error::Binding)?;
            let file=backing.file.as_ref().ok_or(Error::Binding)?;
            if !Arc::ptr_eq(&original,file) { return Err(Error::Binding); }
            let start=data_start(file)?.checked_add(weight.begin).ok_or(Error::Bounds)?;
            let end=data_start(file)?.checked_add(weight.end).ok_or(Error::Bounds)?;
            if end>file.size() { return Err(Error::Bounds); }
            let row_bytes=mul(spec.shape[2],2)?;
            #[cfg(test)]
            LOOKUP_FACTORIES.with(|n|n.set(n.get()+1));
            let mut buffer=LookupBuffer {words:exact_vec(spec.lanes()?)?,scratch:[0;FRAME],
                workspace:SourceDecodeWorkspace::new(),charge};
            for (row,token) in self.input.tokens.iter().enumerate() {
                #[cfg(test)]
                if FAIL_ROW.with(|n|n.get())==Some(row) { return Err(Error::Binding); }
                let token=usize::try_from(*token).map_err(|_|Error::Bounds)?;
                if token>=spec.vocabulary { return Err(Error::Bounds); }
                let relative=mul(token,row_bytes)?;
                let begin=start.checked_add(u64::try_from(relative).map_err(|_|Error::Bounds)?).ok_or(Error::Bounds)?;
                let row_end=begin.checked_add(u64::try_from(row_bytes).map_err(|_|Error::Bounds)?).ok_or(Error::Bounds)?;
                // Alignment is relative to the original BF16 tensor, not the
                // filesystem address of a JSON header. No typed pointer cast:
                // unaligned file offsets are decoded from checked byte pairs.
                if relative%2!=0 || row_bytes%2!=0 || row_end>end { return Err(Error::Bounds); }
                let mut offset=0usize;
                while offset<row_bytes {
                    let len=(row_bytes-offset).min(FRAME);
                    if len%2!=0 { return Err(Error::Bounds); }
                    let absolute=begin.checked_add(u64::try_from(offset).map_err(|_|Error::Bounds)?).ok_or(Error::Bounds)?;
                    file.read(absolute,&mut buffer.scratch[..len]).map_err(|_|Error::Binding)?;
                    for bytes in buffer.scratch[..len].chunks_exact(2) {
                        raw::decode_finite(raw::RawScalarType::Bf16Le,bytes,&mut buffer.workspace).map_err(|_|Error::Binding)?;
                        // Exact original LEu16, including signed zero/subnormals.
                        // No Q18, Q8, F32 rounding, scaling or numeric adaptation.
                        buffer.words.push(u16::from_le_bytes([bytes[0],bytes[1]]));
                    }
                    buffer.scratch[..len].fill(0);
                    offset=plus(offset,len)?;
                }
            }
            if buffer.words.len()!=spec.lanes()? || buffer.words.capacity()!=spec.lanes()? { return Err(Error::Shape); }
            buffer
        };
        buffer.scratch.fill(0);
        token.commit()?;
        Ok(RawLookupActivation {buffer,source:self})
    }
}

// Original-admission slice. No extraction, reattachment, Clone or borrowed-local
// lifetime: charge drops first, then the already independently charged producer.
// A future destination owner MUST wipe/free its full capacity before dropping
// this reservation. This slice grants ONLY original TokenLookup-associated work.
pub(super) struct OriginalReservation<P> {
    charge: OwnedExternalCharge,
    operation: OriginalOperationKey,
    producer: P,
}

fn reservation_demand<P>(demand: PrimitiveQuote) -> Result<PrimitiveQuote,Error> {
    let bytes=plus(mul(3,size_of::<OriginalReservation<P>>())?,
        mul(2,size_of::<Result<OriginalReservation<P>,Error>>())?)?;
    let work=u64::try_from(bytes).map_err(|_|Error::Bounds)?.checked_add(64).ok_or(Error::Bounds)?;
    demand.include(work,bytes)
}

impl RawLookupActivation {
    pub(super) fn reserve_original(self, demand: PrimitiveQuote) -> Result<OriginalReservation<Self>,Error> {
        let input=&self.source.input;
        let key=OriginalOperationKey {graph:input.graph,operation:input.spec.operation,tensor:input.spec.tensor};
        self.reserve_original_key(key,demand)
    }

    fn reserve_original_key(self, key: OriginalOperationKey, demand: PrimitiveQuote) -> Result<OriginalReservation<Self>,Error> {
        let demand=reservation_demand::<Self>(demand)?;
        let reader=&self.source.input.reader;
        #[cfg(not(test))]
        let charge=admit_primitive(reader,&key,demand)?;
        #[cfg(test)]
        let charge=admit_primitive(reader,&key,demand).map_err(|error| {
            ORIGINAL_REFUSAL.with(|n|n.set(Some((self.buffer.words.len(),self.buffer.words.capacity(),
                self.buffer.charge.payload_bytes(),self.buffer.charge.budget().used_bytes()))));
            error
        })?;
        let token=reader.begin_operation()?;
        {
            let inspection=token.inspect()?;
            let payload=inspection.parts();
            let input=&self.source.input;
            let original=input.origin.upgrade().ok_or(Error::Binding)?;
            if !reader.inner.same_root(&original) || !input.charge.is_for(payload.final_custody.original.budget())
                || !charge.is_for(payload.final_custody.original.budget()) { return Err(Error::Binding); }
            // All original semantic work is covered by admit_primitive BEFORE
            // this traversal. An admitted demand is NOT a different op license.
            let same_graph=matches!((key.graph,input.graph),
                (RawGraph::Prefill,RawGraph::Prefill)|(RawGraph::Decode,RawGraph::Decode));
            if !same_graph { return Err(Error::Binding); }
            let spec=lookup_spec(&payload,input.graph)?;
            if key.operation!=spec.operation || key.tensor!=spec.tensor || spec!=input.spec
                || input.tokens.len()!=spec.count()? || self.buffer.words.len()!=spec.lanes()?
                || self.buffer.words.capacity()!=spec.lanes()? { return Err(Error::Binding); }
        }
        token.commit()?;
        Ok(OriginalReservation {charge,operation:key,producer:self})
    }
}

#[cfg(test)]
pub(super) fn reservation_quote_for_tests(output: &RawLookupActivation, demand: PrimitiveQuote) -> PrimitiveQuote {
    let input=&output.source.input;
    let inspection=input.reader.inspect_idle().unwrap();
    let key=OriginalOperationKey {graph:input.graph,operation:input.spec.operation,tensor:input.spec.tensor};
    primitive_admission_quote(&inspection.parts(),&key,reservation_demand::<RawLookupActivation>(demand).unwrap()).unwrap()
}

#[cfg(test)]
pub(super) fn reserve_forged_key_for_tests(output: RawLookupActivation, demand: PrimitiveQuote,
    graph: RawGraph, operation: usize, tensor: usize) -> Result<OriginalReservation<RawLookupActivation>,Error> {
    output.reserve_original_key(OriginalOperationKey {graph,operation,tensor},demand)
}
#[cfg(test)]
pub(super) fn replace_activation_reader_for_tests(output: &mut RawLookupActivation, reader: RawReader) {
    output.source.input.reader=reader;
}

// Norm SPEC/gamma admission only: no norm output, rsqrt, fanout or CLEAR.
const NORM_NODES: usize = 1<<20;
struct NormCapability {
    graph: RawGraph,
    lookup_operation: usize,
    norm_operation: usize,
    gamma_tensor: usize,
    shape: [usize;3],
    weight_offset: u64,
    epsilon_bits: u32,
    numeric_profile: &'static str,
}
struct NormGamma {
    words: Vec<u16>,
    // Same actual reservation, not a cloned header/counter observation. Its
    // producer's sole reader remains live through words, charge and final drops.
    reservation:OriginalReservation<RawLookupActivation>,
}
impl Drop for NormGamma {
    fn drop(&mut self) {
        #[cfg(test)]
        NORM_GAMMA_PREWIPE.with(|n|n.set(Some((self.words.len(),self.words.capacity()))));
        self.words.resize(self.words.capacity(),0);
        self.words.fill(0);
        #[cfg(test)]
        let wiped=self.words.iter().all(|w|*w==0);
        drop(std::mem::take(&mut self.words));
        #[cfg(test)]
        NORM_GAMMA_DROP.with(|n|n.set(Some((wiped && self.words.capacity()==0,self.reservation.charge.budget().used_bytes()))));
    }
}
pub(super) struct AdmittedRawNormSpec {
    capability: NormCapability,
    gamma_file: Arc<PublicFile>,
    extent: [u64;2],
    // Private issuance binding to this immutable PublicFile and selected extent,
    // Plain public u16, no new Drop/wipe. Not a secret, effective (1+gamma)
    // bound, or numerical-profile adoption.
    gamma_max_abs_bits: u16,
    gamma: NormGamma, // reservation/reader last, after every retained witness
}

struct GammaStage<'a> {
    words:Vec<u16>,
    coverage:&'a OwnedExternalCharge,
    #[cfg(test)] handed_off:bool,
}
impl GammaStage<'_> {
    fn into_words(mut self)->Vec<u16> {
        #[cfg(test)] {self.handed_off=true;}
        std::mem::take(&mut self.words)
    }
}
impl Drop for GammaStage<'_> {
    fn drop(&mut self) {
        #[cfg(test)] if !self.handed_off {NORM_GAMMA_PREWIPE.with(|n|n.set(Some((self.words.len(),self.words.capacity()))));}
        self.words.resize(self.words.capacity(),0);self.words.fill(0);
        #[cfg(test)] let wiped=self.words.iter().all(|word|*word==0);
        drop(std::mem::take(&mut self.words));
        #[cfg(test)] {
            GAMMA_STAGE_DROP.with(|n|n.set(Some((wiped&&self.words.capacity()==0,self.coverage.budget().used_bytes()))));
            if !self.handed_off {NORM_GAMMA_DROP.with(|n|n.set(Some((wiped&&self.words.capacity()==0,self.coverage.budget().used_bytes()))));}
        }
    }
}

// Allocation-free one-pass decimal state. Only one nonzero significand digit,
// exactly '1'; E-F+Z == -6 proves equality, not merely the same rounded F32.
struct NormDecimal {
    index: usize, fractional: i64, zeros: i64, exponent: i64,
    phase: u8, dot: bool, digit: bool, one: bool, exponent_digit: bool, negative_exponent: bool,
}
impl NormDecimal {
    fn new() -> Self { Self {index:0,fractional:0,zeros:0,exponent:0,phase:0,dot:false,
        digit:false,one:false,exponent_digit:false,negative_exponent:false} }
    fn parse(&mut self, text: &str) -> Result<u32,Error> {
        if text.is_empty() || text.len()>NAME { return Err(Error::Binding); }
        while self.index<text.len() {
            let b=text.as_bytes()[self.index];
            let first=self.index==0; self.index+=1;
            if first && b==b'+' { continue; }
            if self.phase==0 {
                match b {
                    b'0'..=b'9'=> {
                        self.digit=true;
                        if self.dot { self.fractional=self.fractional.checked_add(1).ok_or(Error::Bounds)?; }
                        if b==b'1' && !self.one { self.one=true; }
                        else if b==b'0' { if self.one { self.zeros=self.zeros.checked_add(1).ok_or(Error::Bounds)?; } }
                        else { return Err(Error::Binding); }
                    }
                    b'.' if !self.dot=>self.dot=true,
                    b'e'|b'E' if self.digit && self.one=>self.phase=1,
                    _=>return Err(Error::Binding),
                }
            } else {
                if self.phase==1 && (b==b'+' || b==b'-') {
                    self.negative_exponent=b==b'-'; self.phase=2; continue;
                }
                if !b.is_ascii_digit() { return Err(Error::Binding); }
                self.phase=2; self.exponent_digit=true;
                self.exponent=self.exponent.checked_mul(10).and_then(|e|e.checked_add(i64::from(b-b'0'))).ok_or(Error::Bounds)?;
                if self.exponent>i64::try_from(plus(mul(2,NAME)?,6)?).map_err(|_|Error::Bounds)? { return Err(Error::Bounds); }
            }
        }
        if !self.digit || !self.one || (self.phase!=0 && !self.exponent_digit) { return Err(Error::Binding); }
        let exponent=if self.negative_exponent {-self.exponent} else {self.exponent};
        if exponent.checked_sub(self.fractional).and_then(|e|e.checked_add(self.zeros))!=Some(-6) { return Err(Error::Binding); }
        Ok(0x358637bd)
    }
}

// Actual simultaneous local aggregate. Inspection is owned by the OUTER scope;
// semantic borrows/iterators borrow that locked projection, NOT ourselves.
// Its concrete layout quotes parser, borrowed attrs, ordinals, capability staging,
// header I/O, temporary identity Arcs/Weak, quote, cleanup and all frame storage.
struct NormAdmissionLocals<'a> {
    operations: std::iter::Enumerate<std::slice::Iter<'a,pllm_models::ModelOperation>>,
    tensors: std::iter::Enumerate<std::slice::Iter<'a,ExpectedTensor>>,
    attributes: Option<serde_json::map::Iter<'a>>,
    lookup: &'a pllm_models::ModelOperation,
    selected: Option<(usize,&'a pllm_models::ModelOperation)>,
    weight: Option<&'a serde_json::Value>, offset: Option<&'a serde_json::Value>, epsilon: Option<&'a serde_json::Value>,
    parser: NormDecimal,
    tensor: Option<usize>, shape: [usize;3], extent: [u64;2], epsilon_bits: u32,
    bytes: usize, read_offset: usize, window: usize, header_bytes: [u8;8],
    quote: PrimitiveQuote, capability: Option<NormCapability>,
    gamma_max_abs_bits: u16,
    coverage: &'a OwnedExternalCharge,
    scratch: [u8;FRAME], workspace: SourceDecodeWorkspace,
    weak: Option<std::sync::Weak<PublicFile>>, original: Option<Arc<PublicFile>>,
    gamma_file: Option<Arc<PublicFile>>, // file remains through scratch/workspace cleanup
}
// ScalarDirectDestinationV1: caller-declared logical source contract ONLY.
// H = opaque helper pairs, V = elementary visits, P = potential byte traffic;
// work = H+V+P. No MIR/native-stack/allocator/CPU/physical-erasure claim.
// u=sizeof(u16), b=sizeof(bool), n=sizeof(usize), o=sizeof(Option<usize>),
// e=sizeof(Error), r=sizeof(Result<PrimitiveQuote,Error>), including padding.
// Every elementary event has H=0,V=1. Live(T) reserves S=sizeof(T), P=0;
// Read/Write/Dead(T) each have P=sizeof(T). Immediate, Project, Operator,
// ConstructTag, Switch, Goto, Join, Return have P=0. Every operand occurrence
// is Read or Immediate; no operand slot or intrinsic helper pair is invented.
// Operators write directly to declared destinations. Field/variant accesses
// have Project before Read/Write; enum tag inspection reads the WHOLE enum.
// Embedded fields use enclosing aggregate storage, not extra Live/Dead slots.
// Each initialized standalone slot has one Dead, including early cleanup;
// Copy destructor cost is zero, not its logical retirement traffic. No extra
// cleanup Goto. Return reads the result, transfers it, then retires its slot.
// Opaque old expressions/calls/moves/drop controls retain ALL their payment.
// Old LE endpoint -> word adds Read+Write without credit or new endpoint S.
// Per-word rows (V,P), with the true update dominating false's lone Goto:
// word: Live,Read(endpoint),Write                         (3,2u)
// magnitude: Live,Read(word),Immediate,AND,Write           (5,2u)
// predicate: Live,Read(mag),Project,Read(max),>,Write      (6,2u+b)
// dispatch: Read(predicate),Switch                       (2,b)
// update: Read(mag),Project,Write(max),Goto               (4,2u)
// Join                                                  (1,0)
// old push argument feed: Read(word)                     (1,u)
// Dead(predicate at join),Dead(mag),Dead(word)            (3,2u+b)
// Total H=0,V=25,P=11u+3b => KWORD=50. Prefixes plus initialized
// cleanup are dominated; the new fold cannot allocate, overflow, or fail.
// Fixed rows: zero Immediate,Project,Write (3,u); carry Live,Project,
// Read,Write (4,2u); owner Read,Project,Write (3,2u); Dead(carry) (1,u).
// Total H=0,V=11,P=6u => KFIXED=23. BODY_SLOTS=word+mag+bool+carry
// =3u+b=7 (sum even though lifetimes are disjoint). Actual enclosing owner,
// Result-owner, locals and descendant sizes independently cover field layouts.
// Wbody=50d+23 <=52_428_823 for 1<=d<=2^20; no per-window increment.
//
// Four checked matches below use the following canonical logical expansion:
// Live(raw,flag,Option); evaluate BOTH operands, wrapping low operator,
// Write(raw); evaluate BOTH operands AGAIN, overflow operator, Write(flag);
// Read(flag),Switch; Some:Read(raw),ConstructTag,Write(whole Option),Goto;
// None:ConstructTag,Write(whole Option),Goto; Join; Dead(raw),Dead(flag).
// Some dominates None. For a non-immediate operands: V=20,
// P=(2a+3)n+3b+o. No tuple/tag-layout guess or stored discriminant.
// Outer match union (mutually exclusive arms deliberately SUMMED):
// dispatch Project,Read(Option),Switch (3,o);
// Some Project,Read(payload),Live(p),Write(p) (4,2n), then
// Live(target),Read(p),Write(target) (3,2n), Goto,Join (2,0),
// Dead(p),Dead(Option) (2,n+o);
// None Live(err),Immediate(Bounds),ConstructTag,Write(err) (4,e),
// Live(ret),Read(err),ConstructTag,Write(ret) (4,e+r),
// Read(ret),Return (2,r), Dead(err),Dead(ret),Dead(Option) (3,e+r+o);
// target final Dead on any later exit (1,n), including conservative
// overcharge if uninitialized. V=28,P=6n+3o+3e+3r. Earlier targets
// retire once, paid by their own rows even on later failure.
// Operations a=[1,1,2,1]: each V=48; P rows are respectively
// [11n,11n,13n,11n]+3b+4o+3e+3r. Four rows: V=192,
// P=46n+12b+16o+12e+12r. Storage per operation raw+flag+Option+
// pattern+target+error+return =3n+b+o+e+r, summed across all four.
// Byte bridge Live(old_bytes),Read(old fold endpoint),Write(old_bytes),
// Dead(old_bytes),Read(bytes at old argument boundary): V=5,P=4n,S=n.
// Hence HQ=0,VQ=197,PQ=50n+12b+16o+12e+12r,
// SQ=13n+4b+4o+4e+4r. Repeated reads are NOT funded by 2*SQ.
// Existing u64::try_from(work) operand/conversion/error-map/arguments stay
// old-funded at the unchanged call boundary; new work target creation,
// additional reads and retirement are query-funded. No conversion bridge.
// Compile-time checked layout arithmetic adds no runtime quotation recursion.
// Rust 1.85.1 production cfg, non-Miri/no-retag normalization premises do not
// assert equality with emitted instrumentation or optimizer temporaries.
const GAMMA_BODY_SLOTS:usize=layout_sum([layout_mul(3,size_of::<u16>()),size_of::<bool>()]);
const GAMMA_WORD_WORK:usize=layout_sum([25,layout_mul(11,size_of::<u16>()),layout_mul(3,size_of::<bool>())]);
const GAMMA_FIXED_WORK:usize=layout_sum([11,layout_mul(6,size_of::<u16>())]);
const GAMMA_QUERY_BYTES:usize=layout_sum([
    layout_mul(13,size_of::<usize>()),layout_mul(4,size_of::<bool>()),
    layout_mul(4,size_of::<Option<usize>>()),layout_mul(4,size_of::<Error>()),
    layout_mul(4,size_of::<Result<PrimitiveQuote,Error>>()),
]);
const GAMMA_QUERY_POTENTIAL_BYTES:usize=layout_sum([
    layout_mul(50,size_of::<usize>()),layout_mul(12,size_of::<bool>()),
    layout_mul(16,size_of::<Option<usize>>()),layout_mul(12,size_of::<Error>()),
    layout_mul(12,size_of::<Result<PrimitiveQuote,Error>>()),
]);
const GAMMA_QUERY_WORK:usize=layout_sum([197,GAMMA_QUERY_POTENTIAL_BYTES]);
const NORM_BOOTSTRAP_BASE_BYTES:usize=layout_sum([
    size_of::<&RawLookupActivation>(),size_of::<PrimitiveQuote>(),size_of::<Result<PrimitiveQuote,Error>>(),
    size_of::<LegacyReaderInspection<'static>>(),size_of::<Result<LegacyReaderInspection<'static>,Error>>(),
    size_of::<RawRegistration<'static>>(),size_of::<[usize;3]>(),
    size_of::<std::array::IntoIter<usize,3>>(),size_of::<[usize;9]>(),
    size_of::<std::array::IntoIter<usize,9>>(),size_of::<[usize;4]>(),
    size_of::<std::array::IntoIter<usize,4>>(),
    layout_mul(12,size_of::<usize>()),layout_mul(12,size_of::<Option<usize>>()),
    layout_mul(12,size_of::<Result<usize,Error>>()),size_of::<Result<u64,std::num::TryFromIntError>>(),
    raw_first_norm::EXECUTION_BOOTSTRAP_BYTES,
]);
const NORM_BOOTSTRAP_EVENTS:[&str;11]=["entry","bootstrap result","idle inspection","inspection result",
    "locked parts","node count","tensor count","dimension read","quote control include","include result","return"];
const NORM_BOOTSTRAP_BASE_WORK:usize=layout_sum([layout_mul(2,NORM_BOOTSTRAP_BASE_BYTES),NORM_BOOTSTRAP_EVENTS.len()]);
pub(super) const NORM_BOOTSTRAP_BYTES:usize=layout_sum([NORM_BOOTSTRAP_BASE_BYTES,GAMMA_QUERY_BYTES]);
const NORM_BOOTSTRAP_WORK:u64=layout_work(layout_sum([NORM_BOOTSTRAP_BASE_WORK,GAMMA_QUERY_WORK]));
const NORM_OPERATION_EVENTS:[&str;12]=["begin","begin result","inspect","inspect result","parts",
    "Legacy check","gamma stage construction","stage handoff","empty stage drop","inspection drop","commit","commit result"];
const NORM_OPERATION_BYTES:usize=layout_sum([
    size_of::<LegacyReaderOperation<'static>>(),size_of::<Result<LegacyReaderOperation<'static>,Error>>(),
    size_of::<LegacyReaderInspection<'static>>(),size_of::<Result<LegacyReaderInspection<'static>,Error>>(),
    size_of::<RawRegistration<'static>>(),size_of::<GammaStage<'static>>(),
    size_of::<Result<(),Error>>(),size_of::<pllm_models::source_work::SourceControlQuote>(),
]);
impl Drop for NormAdmissionLocals<'_> {
    fn drop(&mut self) {
        self.scratch.fill(0); self.header_bytes.fill(0);
        #[cfg(test)]
        NORM_SCRATCH_DROP.with(|n|n.set(Some((self.scratch.iter().all(|b|*b==0),self.coverage.budget().used_bytes()))));
        // workspace's existing Drop precedes temporary and retained file Arcs.
    }
}

fn norm_spec_demand(output: &RawLookupActivation) -> Result<PrimitiveQuote,Error> {
    let input=&output.source.input;
    let inspection=input.reader.inspect_idle()?;
    let payload=inspection.parts();
    let n=graph_operations(&payload,input.graph).len();
    let t=payload.physical.inventory.tensors.len();
    let d=input.spec.shape[2];
    if n>NORM_NODES || t>source_policy::DESCRIPTORS || d==0 { return Err(Error::Bounds); }
    let g=mul(2,d)?; let w=ceil(g,FRAME)?; let b=size_of::<SourceDecodeWorkspace>(); let s=mul(16,NAME+1)?;
    let c=[mul(3,size_of::<AdmittedRawNormSpec>())?,mul(2,size_of::<Result<AdmittedRawNormSpec,Error>>())?,
        mul(3,size_of::<NormAdmissionLocals<'_>>())?].into_iter().try_fold(0,plus)?;
    let old_work=[4096,mul(n,s)?,mul(NORM_NODES,128)?,mul(128,NAME+1)?,mul(t,s)?,
        mul(w,128)?,mul(g,16)?,mul(d,128)?,mul(16,plus(plus(g,FRAME)?,b)?)?,c]
        .into_iter().try_fold(0,plus)?;
    let scaled=match d.checked_mul(GAMMA_WORD_WORK) {
        Some(value)=>value,
        None=>return Err(Error::Bounds),
    };
    let summary=match scaled.checked_add(GAMMA_FIXED_WORK) {
        Some(value)=>value,
        None=>return Err(Error::Bounds),
    };
    let work=match old_work.checked_add(summary) {
        Some(value)=>value,
        None=>return Err(Error::Bounds),
    };
    PrimitiveQuote::checked(u64::try_from(work).map_err(|_|Error::Bounds)?, {
        let old_bytes=[g,FRAME,b,c].into_iter().try_fold(0,plus)?;
        let bytes=match old_bytes.checked_add(GAMMA_BODY_SLOTS) {
            Some(value)=>value,
            None=>return Err(Error::Bounds),
        };
        bytes
    })
}

// Scalar selector only, not a norm capability or source constructor. Production
// calls it once with the immutable original operations; component tests cannot
// mint AdmittedRawNormSpec by supplying an unrelated graph.
fn select_input_norm(operations: &mut std::iter::Enumerate<std::slice::Iter<'_,pllm_models::ModelOperation>>,
    lookup: &pllm_models::ModelOperation, shape: [usize;3]) -> Result<usize,Error> {
    if lookup.id.len()>NAME { return Err(Error::Bounds); }
    let mut selected=None;
    for (index,op) in operations {
        if op.operator!=pllm_models::ModelOperator::RmsNorm || op.inputs.len()!=1 { continue; }
        if op.inputs[0].len()>NAME { return Err(Error::Bounds); }
        if op.inputs[0]!=lookup.id { continue; }
        if selected.replace(index).is_some() { return Err(Error::Binding); }
        if op.output_shape.len()!=3 { return Err(Error::Shape); }
        for axis in 0..3 { if usize::try_from(op.output_shape[axis]).map_err(|_|Error::Bounds)?!=shape[axis] { return Err(Error::Shape); } }
    }
    selected.ok_or(Error::Binding)
}
fn norm_weight_offset(value: Option<&serde_json::Value>) -> Result<u64,Error> {
    match value.and_then(|v|v.as_u64()) {Some(0)=>Ok(0),_=>Err(Error::Binding)}
}

pub(super) fn direct_norm_epsilon(op: &pllm_models::ModelOperation) -> Result<u32,Error> {
    norm_weight_offset(op.attributes.get("weight_offset"))?;
    NormDecimal::new().parse(op.attributes.get("epsilon").and_then(|v|v.as_str()).ok_or(Error::Binding)?)
}

pub(super) fn check_norm_gamma(gamma: &ExpectedTensor, width: usize, bytes: usize) -> Result<(),Error> {
    if gamma.rank!=1 || gamma.shape[0]!=width || gamma.dtype!=raw::RawScalarType::Bf16Le
        || gamma.scale.is_some() || gamma.scale_index.is_some() || gamma.begin%2!=0
        || gamma.end.checked_sub(gamma.begin)!=Some(u64::try_from(bytes).map_err(|_|Error::Bounds)?) {
        return Err(Error::Shape);
    }
    Ok(())
}

impl RawLookupActivation {
    pub(super) fn admit_input_norm_spec(self) -> Result<AdmittedRawNormSpec,Error> {
        self.admit_input_norm_spec_with(PrimitiveQuote::checked(0,0)?)
    }

    // Additional concrete descendant storage/work is admitted TOGETHER with
    // gamma reads, before either factory. Reservation still owns this producer.
    fn admit_input_norm_spec_with(self, extra: PrimitiveQuote) -> Result<AdmittedRawNormSpec,Error> {
        // Initial collection_charge already retains BASE_BYTES+SQ through reader
        // descendants. Pay BASE_WORK+WQ BEFORE query; demand cannot fund itself.
        self.source.input.reader.prepay_bootstrap(NORM_BOOTSTRAP_WORK)?;
        let controls=pllm_models::source_work::SourceControlQuote {
            helper:pllm_models::source_work::SourceHelperKind::SourceFinalize,helper_calls:2,visits:layout_work(NORM_OPERATION_EVENTS.len()),
            potential_bytes:layout_work(layout_mul(2,NORM_OPERATION_BYTES)),
        }.total_work().map_err(|_|Error::Bounds)?;
        let demand=norm_spec_demand(&self)?.include(controls,NORM_OPERATION_BYTES)?
            .include(extra.work,extra.resident_bytes)?;
        let reservation=self.reserve_original(demand)?; // key stays TokenLookup
        let input=&reservation.producer.source.input;
        let token=input.reader.begin_operation()?;
        let inspection=token.inspect()?;
        let payload=inspection.parts();
        check_legacy_parts(payload.physical,payload.companion,payload.final_custody)?;
        let plan=payload.final_custody.original.plan();
        let ops=match input.graph {RawGraph::Prefill=>&plan.prefill.operations,RawGraph::Decode=>&plan.decode.operations};
        let premise=&payload.physical.inventory;
        if ops.len()>NORM_NODES || premise.tensors.len()>source_policy::DESCRIPTORS { return Err(Error::Bounds); }
        let lookup=ops.get(input.spec.operation).ok_or(Error::Binding)?;
        let mut locals=NormAdmissionLocals {operations:ops.iter().enumerate(),tensors:premise.tensors.iter().enumerate(),
            attributes:None,lookup,selected:None,weight:None,offset:None,epsilon:None,parser:NormDecimal::new(),tensor:None,
            shape:input.spec.shape,extent:[0;2],epsilon_bits:0,bytes:mul(2,input.spec.shape[2])?,read_offset:0,window:0,
            header_bytes:[0;8],quote:demand,capability:None,gamma_max_abs_bits:0,coverage:&reservation.charge,scratch:[0;FRAME],
            workspace:SourceDecodeWorkspace::new(),weak:None,original:None,gamma_file:None};
        let selected=select_input_norm(&mut locals.operations,locals.lookup,locals.shape)?;
        locals.selected=Some((selected,&ops[selected]));
        let attrs=locals.selected.as_ref().ok_or(Error::Binding)?.1.attributes.as_object().ok_or(Error::Binding)?;
        if attrs.len()>NORM_NODES { return Err(Error::Bounds); }
        locals.attributes=Some(attrs.iter());
        for (key,value) in locals.attributes.as_mut().ok_or(Error::Binding)? {
            if key.len()>NAME { return Err(Error::Bounds); }
            match key.as_str() {"weight"=>locals.weight=Some(value),"weight_offset"=>locals.offset=Some(value),
                "epsilon"=>locals.epsilon=Some(value),_=>{}}
        }
        let weight=locals.weight.and_then(|v|v.as_str()).ok_or(Error::Binding)?;
        if weight.is_empty() || weight.len()>NAME { return Err(Error::Binding); }
        let weight_offset=norm_weight_offset(locals.offset)?;
        locals.epsilon_bits=locals.parser.parse(locals.epsilon.and_then(|v|v.as_str()).ok_or(Error::Binding)?)?;
        for (index,tensor) in &mut locals.tensors {
            if tensor.name.len()>NAME { return Err(Error::Bounds); }
            if tensor.name==weight && locals.tensor.replace(index).is_some() { return Err(Error::Binding); }
        }
        let tensor=locals.tensor.ok_or(Error::Binding)?;
        let gamma=&premise.tensors[tensor];
        check_norm_gamma(gamma,locals.shape[2],locals.bytes)?;
        let backing=payload.physical.files.get(gamma.file).ok_or(Error::Binding)?;
        locals.weak=Some(backing.original.clone());
        locals.original=locals.weak.as_ref().and_then(|w|w.upgrade());
        let file=backing.file.as_ref().ok_or(Error::Binding)?;
        if !Arc::ptr_eq(locals.original.as_ref().ok_or(Error::Binding)?,file) { return Err(Error::Binding); }
        locals.gamma_file=Some(Arc::clone(file));
        #[cfg(test)]
        NORM_READS.with(|n|n.set(n.get()+1));
        let start=data_start_into(file,&mut locals.header_bytes)?; // ONE original header read
        locals.extent=[start.checked_add(gamma.begin).ok_or(Error::Bounds)?,start.checked_add(gamma.end).ok_or(Error::Bounds)?];
        if locals.extent[0]>=locals.extent[1] || locals.extent[1]>file.size() { return Err(Error::Bounds); }
        #[cfg(test)]
        NORM_FACTORIES.with(|n|n.set(n.get()+1));
        let mut words=GammaStage {words:exact_vec(locals.shape[2])?,coverage:&reservation.charge,#[cfg(test)] handed_off:false};
        while locals.read_offset<locals.bytes {
            let len=(locals.bytes-locals.read_offset).min(FRAME);
            if len%2!=0 { return Err(Error::Bounds); }
            let absolute=locals.extent[0].checked_add(u64::try_from(locals.read_offset).map_err(|_|Error::Bounds)?).ok_or(Error::Bounds)?;
            if absolute.checked_add(u64::try_from(len).map_err(|_|Error::Bounds)?).ok_or(Error::Bounds)?>locals.extent[1] { return Err(Error::Bounds); }
            #[cfg(test)]
            NORM_READS.with(|n|n.set(n.get()+1));
            file.read(absolute,&mut locals.scratch[..len]).map_err(|_|Error::Binding)?;
            #[cfg(test)]
            if NORM_FAIL_READ.with(|n|n.get())==Some(locals.window) {
                NORM_READ_FAULT_FIRED.with(|n|n.set(Some(locals.window)));
                return Err(Error::Binding);
            }
            for bytes in locals.scratch[..len].chunks_exact_mut(2) {
                #[cfg(test)]
                if NORM_NONFINITE_AT.with(|n|n.get())==Some(words.words.len()) {
                    bytes.copy_from_slice(&NORM_NONFINITE_BITS.with(|n|n.get()).to_le_bytes());
                }
                raw::decode_finite(raw::RawScalarType::Bf16Le,bytes,&mut locals.workspace).map_err(|_|Error::Binding)?;
                let word=u16::from_le_bytes([bytes[0],bytes[1]]);
                let magnitude=word & 0x7fff;
                if magnitude>locals.gamma_max_abs_bits {
                    locals.gamma_max_abs_bits=magnitude;
                }
                words.words.push(word);
            }
            locals.scratch[..len].fill(0);
            locals.read_offset=plus(locals.read_offset,len)?; locals.window=plus(locals.window,1)?;
        }
        #[cfg(test)]
        if NORM_FAIL_LENGTH.with(|n|n.get()) { words.words.pop(); }
        if words.words.len()!=locals.shape[2] || words.words.capacity()!=locals.shape[2]
            || locals.quote.resident_bytes<locals.bytes { return Err(Error::Bounds); }
        locals.capability=Some(NormCapability {graph:input.graph,lookup_operation:input.spec.operation,norm_operation:selected,
            gamma_tensor:tensor,shape:locals.shape,weight_offset,epsilon_bits:locals.epsilon_bits,
            numeric_profile:raw_first_norm::PROFILE});
        let capability=locals.capability.take().ok_or(Error::Binding)?;
        let gamma_file=locals.gamma_file.take().ok_or(Error::Binding)?; let extent=locals.extent;
        // Non-authoritative staging while the ORIGINAL reservation is live.
        // Only successful retained-owner assembly below issues a bound summary.
        // Absolute start binds by the original header/range construction above;
        // a later read/length check alone does not independently recheck it.
        let gamma_max_abs_bits=locals.gamma_max_abs_bits;
        // No token commit can relock while the inspection is retained. Scratch
        // and its file borrows retire first; errors leave the operation poisoned.
        drop(locals);drop(inspection);
        token.commit()?;
        // Consuming the empty stage runs its last controls while the ACTUAL
        // reservation still lives here, before the infallible ownership transfer.
        let words=words.into_words();
        Ok(AdmittedRawNormSpec {capability,gamma_file,extent,gamma_max_abs_bits,gamma:NormGamma {words,reservation}})
    }
}

#[cfg(test)]
pub(super) fn norm_quote_for_tests(output: &RawLookupActivation) -> PrimitiveQuote {
    // Independently enumerate actual test-monomorphized operation slots, not
    // NORM_OPERATION_BYTES or its production control quote as an oracle.
    let gamma_bytes=[
        size_of::<LegacyReaderOperation<'static>>(),size_of::<Result<LegacyReaderOperation<'static>,Error>>(),
        size_of::<LegacyReaderInspection<'static>>(),size_of::<Result<LegacyReaderInspection<'static>,Error>>(),
        size_of::<RawRegistration<'static>>(),size_of::<GammaStage<'static>>(),
        size_of::<Result<(),Error>>(),size_of::<pllm_models::source_work::SourceControlQuote>(),
    ].into_iter().try_fold(0,plus).unwrap();
    // Two opaque helper calls, twelve logical events, two slot-traffic passes.
    let gamma_work=[2,12,mul(2,gamma_bytes).unwrap()].into_iter().try_fold(0,plus).unwrap();
    let demand=norm_spec_demand(output).unwrap().include(
        u64::try_from(gamma_work).unwrap(),gamma_bytes).unwrap();
    reservation_quote_for_tests(output,demand)
}
#[cfg(test)]
pub(super) fn norm_epsilon_for_tests(text: &str) -> Result<u32,Error> { NormDecimal::new().parse(text) }
#[cfg(test)]
pub(super) fn norm_offset_for_tests(value: Option<&serde_json::Value>) -> Result<u64,Error> { norm_weight_offset(value) }
#[cfg(test)]
pub(super) fn norm_operation_for_tests(operations: &[pllm_models::ModelOperation], lookup: usize, shape: [usize;3]) -> Result<usize,Error> {
    select_input_norm(&mut operations.iter().enumerate(),operations.get(lookup).ok_or(Error::Binding)?,shape)
}
#[cfg(test)]
impl AdmittedRawNormSpec {
    pub(super) fn snapshot_for_tests(&self) -> ([usize;3],u32,usize,usize,usize,u64,[u64;2],&[u16]) {
        let c=&self.capability; let key=&self.gamma.reservation.operation;
        assert!(matches!((key.graph,c.graph),(RawGraph::Prefill,RawGraph::Prefill)|(RawGraph::Decode,RawGraph::Decode)));
        assert_eq!(key.operation,c.lookup_operation);
        assert_eq!(self.gamma.words.len(),self.gamma.words.capacity());
        assert!(self.extent[1]<=self.gamma_file.size());
        (c.shape,c.epsilon_bits,c.lookup_operation,c.norm_operation,c.gamma_tensor,c.weight_offset,self.extent,&self.gamma.words)
    }
}

// Concrete test destination ONLY; proves owner/drop order without inventing a
// future norm/projection operation or using a caller callback as authority.
#[cfg(test)]
impl OriginalReservation<RawLookupActivation> {
    pub(super) fn tokens_for_tests(&self) -> &[u64] { &self.producer.source.input.tokens }
}
#[cfg(test)]
pub(super) struct ReservedTestBuffer {
    bytes: Vec<u8>,
    reservation: OriginalReservation<RawLookupActivation>,
}
#[cfg(test)]
impl Drop for ReservedTestBuffer {
    fn drop(&mut self) {
        let covered=self.reservation.charge.budget().used_bytes();
        self.bytes.resize(self.bytes.capacity(),0);
        self.bytes.fill(0);
        let wiped=self.bytes.iter().all(|b|*b==0);
        drop(std::mem::take(&mut self.bytes));
        RESERVED_DROP.with(|s|s.set(Some((wiped && self.bytes.capacity()==0
            && self.reservation.charge.budget().used_bytes()==covered,covered))));
        // Automatic reservation Drop refunds NEW demand, then destroys the old
        // independently charged BF16 producer/input. Original reader drops last.
    }
}
#[cfg(test)]
pub(super) fn reserved_test_demand() -> PrimitiveQuote {
    let controls=plus(mul(3,size_of::<ReservedTestBuffer>()).unwrap(),
        mul(2,size_of::<Result<ReservedTestBuffer,Error>>()).unwrap()).unwrap();
    PrimitiveQuote::checked(u64::try_from(controls).unwrap().checked_add(1024).unwrap(),plus(32,controls).unwrap()).unwrap()
}
#[cfg(test)]
pub(super) fn reserved_test_factory(output: RawLookupActivation, fail: bool) -> Result<ReservedTestBuffer,Error> {
    let reservation=output.reserve_original(reserved_test_demand())?;
    RESERVED_FACTORIES.with(|n|n.set(n.get()+1));
    let mut result=ReservedTestBuffer {bytes:exact_vec(32)?,reservation};
    result.bytes.resize(32,0);
    result.bytes[..17].fill(0x5a);
    if fail { return Err(Error::Binding); }
    Ok(result)
}
#[cfg(test)]
impl ReservedTestBuffer {
    pub(super) fn retained_for_tests(&self) -> ([usize;3],&[u16],usize) {
        assert_eq!(self.reservation.operation.operation,self.reservation.producer.source.input.spec.operation);
        assert_eq!(self.reservation.operation.tensor,self.reservation.producer.source.input.spec.tensor);
        (self.reservation.producer.shape(),self.reservation.producer.words(),self.bytes.capacity())
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static ORIGINAL_REFUSAL:std::cell::Cell<Option<(usize,usize,usize,usize)>>=const {std::cell::Cell::new(None)};
    pub(super) static NORM_GAMMA_PREWIPE:std::cell::Cell<Option<(usize,usize)>>=const {std::cell::Cell::new(None)};
    pub(super) static NORM_READ_FAULT_FIRED:std::cell::Cell<Option<usize>>=const {std::cell::Cell::new(None)};
    pub(super) static NORM_FACTORIES:std::cell::Cell<usize>=const {std::cell::Cell::new(0)};
    pub(super) static NORM_READS:std::cell::Cell<usize>=const {std::cell::Cell::new(0)};
    pub(super) static NORM_FAIL_READ:std::cell::Cell<Option<usize>>=const {std::cell::Cell::new(None)};
    pub(super) static NORM_NONFINITE_AT:std::cell::Cell<Option<usize>>=const {std::cell::Cell::new(None)};
    static NORM_NONFINITE_BITS:std::cell::Cell<u16>=const {std::cell::Cell::new(0x7f80)};
    static NORM_FAIL_LENGTH:std::cell::Cell<bool>=const {std::cell::Cell::new(false)};
    pub(super) static NORM_GAMMA_DROP:std::cell::Cell<Option<(bool,usize)>>=const {std::cell::Cell::new(None)};
    pub(super) static GAMMA_STAGE_DROP:std::cell::Cell<Option<(bool,usize)>>=const {std::cell::Cell::new(None)};
    pub(super) static NORM_SCRATCH_DROP:std::cell::Cell<Option<(bool,usize)>>=const {std::cell::Cell::new(None)};
    pub(super) static LOOKUP_SPEC_VISITS:std::cell::Cell<usize>=const {std::cell::Cell::new(0)};
    pub(super) static RESERVED_FACTORIES:std::cell::Cell<usize>=const {std::cell::Cell::new(0)};
    pub(super) static RESERVED_DROP:std::cell::Cell<Option<(bool,usize)>>=const {std::cell::Cell::new(None)};
    pub(super) static TOKEN_FACTORIES:std::cell::Cell<usize>=const {std::cell::Cell::new(0)};
    pub(super) static LOOKUP_FACTORIES:std::cell::Cell<usize>=const {std::cell::Cell::new(0)};
    pub(super) static FAIL_ROW:std::cell::Cell<Option<usize>>=const {std::cell::Cell::new(None)};
    pub(super) static LOOKUP_DROP:std::cell::Cell<Option<(bool,usize)>>=const {std::cell::Cell::new(None)};
    pub(super) static TOKEN_DROP:std::cell::Cell<Option<(bool,usize)>>=const {std::cell::Cell::new(None)};
}

#[cfg(test)]
pub(super) fn input_quote_for_tests(host: &RawHost, graph: RawGraph, count: usize) -> (usize,u64) {
    let inspection=host.root.inspect_host().unwrap(); input_quote(&inspection.parts(),graph,count).unwrap()
}
#[cfg(test)]
pub(super) fn lookup_quote_for_tests(input: &AdmittedRawInput) -> (usize,u64) {
    let inspection=input.reader.inspect_idle().unwrap(); lookup_quote(&inspection.parts(),input).unwrap()
}

#[cfg(test)]
pub(super) fn replace_operation_for_tests(input: &mut AdmittedRawInput, operation: usize) {
    input.spec.operation=operation;
}
#[cfg(test)]
pub(super) fn replace_reader_for_tests(input: &mut AdmittedRawInput, reader: RawReader) {
    input.reader=reader;
}

// Ordinary compiler unit definitions. Source-only until the parent's independent
// resource/numeric review and authorized fresh native packet; no checkpoint.
#[cfg(test)]
mod gamma_scalar_tests {
    use super::*;

    // One entry per elementary event, not one visit per source row. Entries
    // hold potential bytes; zero also represents Live/control/immediate events.
    fn census(rows: &[&[usize]]) -> (usize,usize) {
        (rows.iter().map(|r|r.len()).sum(),rows.iter().flat_map(|r|r.iter()).sum())
    }

    #[test]
    fn normalized_body_rows_independent_oracle() {
        let u=size_of::<u16>(); let b=size_of::<bool>();
        let word=[0,u,u];
        let magnitude=[0,u,0,0,u];
        let predicate=[0,u,0,u,0,b];
        let dispatch=[b,0]; let update=[u,0,u,0];
        let join=[0]; let push=[u]; let dead=[b,u,u];
        let (v,p)=census(&[&word,&magnitude,&predicate,&dispatch,&update,&join,&push,&dead]);
        assert_eq!((v,p),(25,11*u+3*b));
        let (fv,fp)=census(&[&[0,0,u],&[0,0,u,u],&[u,0,u],&[u]]);
        assert_eq!((fv,fp),(11,6*u));
        assert_eq!((v+p,fv+fp,3*u+b),(50,23,7));
        assert_eq!((GAMMA_WORD_WORK,GAMMA_FIXED_WORK,GAMMA_BODY_SLOTS),(v+p,fv+fp,3*u+b));
        let false_edge=[0];
        let (false_v,false_p)=census(&[&word,&magnitude,&predicate,&dispatch,&false_edge,&join,&push,&dead]);
        assert!(false_v<=v && false_p<=p);
        assert_eq!((1usize<<20)*(v+p)+fv+fp,52_428_823);
    }

    // Canonical intrinsic paths independently expanded into elementary events.
    fn intrinsic(a:usize, success:bool) -> (usize,usize) {
        let n=size_of::<usize>(); let b=size_of::<bool>(); let o=size_of::<Option<usize>>();
        let operands=[n,if a==2 {n} else {0}];
        let some=[n,0,o,0]; let none=[0,o,0];
        census(&[&[0,0,0],&operands,&[0,n],&operands,&[0,b],&[b,0],
            if success {&some} else {&none},&[0],&[n,b]])
    }
    fn outer_match(success:bool) -> (usize,usize) {
        let n=size_of::<usize>(); let o=size_of::<Option<usize>>();
        let e=size_of::<Error>(); let r=size_of::<Result<PrimitiveQuote,Error>>();
        if success {
            census(&[&[0,o,0],&[0,n,0,n],&[0,n,n],&[0,0],&[n,o],&[n]])
        } else {
            census(&[&[0,o,0],&[0,0,0,e],&[0,e,0,r],&[r,0],&[e,r,o]])
        }
    }
    fn query_oracle() -> (usize,usize,usize) {
        let n=size_of::<usize>(); let b=size_of::<bool>(); let o=size_of::<Option<usize>>();
        let e=size_of::<Error>(); let r=size_of::<Result<PrimitiveQuote,Error>>();
        let some=outer_match(true); let none=outer_match(false);
        // Union once: common dispatch is counted only once. Target Dead is
        // already in Some, even though None can leave it uninitialized.
        let union=(some.0+none.0-3,some.1+none.1-o);
        assert_eq!(union,(28,6*n+3*o+3*e+3*r));
        let mut v=0; let mut p=0; let mut slots=0;
        for a in [1,1,2,1] {
            let i=intrinsic(a,true);
            assert_eq!(i,(20,(2*a+3)*n+3*b+o));
            v+=i.0+union.0; p+=i.1+union.1;
            slots+=[n,b,o,n,n,e,r].iter().sum::<usize>();
        }
        let bridge=census(&[&[0,n,n,n,n]]);
        (v+bridge.0,p+bridge.1,slots+n)
    }

    #[test]
    fn normalized_query_rows_paths_and_storage() {
        let n=size_of::<usize>(); let b=size_of::<bool>(); let o=size_of::<Option<usize>>();
        let e=size_of::<Error>(); let r=size_of::<Result<PrimitiveQuote,Error>>();
        let (v,p,s)=query_oracle();
        assert_eq!((v,p,s),(197,50*n+12*b+16*o+12*e+12*r,13*n+4*b+4*o+4*e+4*r));
        assert_eq!((GAMMA_QUERY_WORK,GAMMA_QUERY_POTENTIAL_BYTES,GAMMA_QUERY_BYTES),(v+p,p,s));
        // Early exit after 0..3 successful operations, with prior target Dead
        // already included by each operation's own envelope. H is always zero.
        for failed in 0..4 {
            for internal_success in [false,true] {
                let mut path=(0,0); let mut prior_targets=0;
                for (index,a) in [1,1,2,1].into_iter().enumerate().take(failed+1) {
                    let ok=index<failed;
                    let i=intrinsic(a,ok || internal_success); let m=outer_match(ok);
                    path.0+=i.0+m.0; path.1+=i.1+m.1;
                    if ok {prior_targets+=n;}
                    // Sum of all classes bounds every simultaneous subset.
                    let active=prior_targets+n+b+o+n+n+e+r+usize::from(index==3)*n;
                    assert!(active<=s);
                }
                // Final operation's old-byte bridge may already be initialized.
                if failed==3 {path.0+=5;path.1+=4*n;}
                assert!(path.0<=v && path.1<=p);
            }
        }
        assert_eq!(NORM_BOOTSTRAP_BYTES,NORM_BOOTSTRAP_BASE_BYTES+s);
        assert_eq!(NORM_BOOTSTRAP_WORK,layout_work(2*NORM_BOOTSTRAP_BASE_BYTES+11+v+p));
    }

    // Isolated scalar quote fixture, not protected-source access or authority.
    // Literal independent prices; all four failure Results have actual r layout.
    fn scalar_quote(d:usize,old_work:usize,old_bytes:usize) -> Result<PrimitiveQuote,Error> {
        let scaled=match d.checked_mul(50) {Some(value)=>value,None=>return Err(Error::Bounds)};
        let summary=match scaled.checked_add(23) {Some(value)=>value,None=>return Err(Error::Bounds)};
        let work=match old_work.checked_add(summary) {Some(value)=>value,None=>return Err(Error::Bounds)};
        PrimitiveQuote::checked(u64::try_from(work).map_err(|_|Error::Bounds)?, {
            let bytes=match old_bytes.checked_add(7) {Some(value)=>value,None=>return Err(Error::Bounds)};
            bytes
        })
    }

    #[test]
    fn scalar_quote_min_max_width_and_checked_overflows() {
        for d in [1,1<<20] {
            let q=scalar_quote(d,123,456).unwrap();
            assert_eq!(q.work,u64::try_from(123+50*d+23).unwrap());
            assert_eq!(q.resident_bytes,463);
        }
        assert!(matches!(scalar_quote(usize::MAX,0,0),Err(Error::Bounds)));
        let d=usize::MAX/50;
        // Summary overflow is reachable only if target usize remainder <23.
        // E.g. 32-bit remainder 45 makes this branch mathematically unreachable.
        if usize::MAX%50<23 {assert!(matches!(scalar_quote(d,0,0),Err(Error::Bounds)));}
        else {assert!(d.checked_mul(50).unwrap().checked_add(23).is_some());}
        assert!(matches!(scalar_quote(1,usize::MAX,0),Err(Error::Bounds)));
        assert!(matches!(scalar_quote(1,0,usize::MAX),Err(Error::Bounds)));
        assert!(matches!(scalar_quote(1,0,MAX_PROGRAM_BYTES),Err(Error::Bounds)));
        // Admitted d<=2^20 cannot overflow either scaled or summary. Other
        // failures require old terms near usize limits, not real checkpoints.
        assert!((1usize<<20).checked_mul(50).unwrap().checked_add(23).is_some());
    }

    struct Host(RawHost);
    impl std::ops::Deref for Host {
        type Target=RawHost;
        fn deref(&self)->&RawHost {&self.0}
    }
    impl Drop for Host {
        fn drop(&mut self) {
            if self.0.retire().is_ok() {self.0.release_final_charges().unwrap();}
        }
    }
    fn ingest(fixture:raw_fixture::Fixture) -> Host {
        let host=Host(RawHost::prepare(fixture.header()).unwrap());
        host.start(snapshot_directory::RawSnapshotDirectory::parent_device().unwrap()).unwrap();
        for file in 0..3 {
            let len={let i=host.root.inspect_host().unwrap();i.parts().companion.fixture.as_ref().unwrap().files[file].1.len()};
            for offset in (0..len).step_by(FRAME) {
                host.append_fixture_slice(file,offset,(len-offset).min(FRAME)).unwrap();
            }
        }
        host
    }
    fn collect(words:&[u16],graph:RawGraph) -> Host {
        let host=ingest(fixture(words));
        let graph=match graph {RawGraph::Prefill=>"Prefill",RawGraph::Decode=>"Decode"};
        host.finish().unwrap_or_else(|error|panic!("gamma source finish: graph={graph}, words={words:04x?}: {error:?}"));
        host
    }
    fn input(host:&RawHost,graph:RawGraph) -> RawLookupActivation {
        let tokens:&[u64]=match graph {RawGraph::Prefill=>&[0,1,2,0],RawGraph::Decode=>&[2]};
        PrivateSourceInstance::new(host.claim_reader().unwrap().admit_tokens(graph,tokens).unwrap()).token_lookup().unwrap()
    }
    fn fixture(words:&[u16]) -> raw_fixture::Fixture {
        // Existing Qwen3 mapping permits independent head_dim=2. Keep projection
        // geometry small at width 2050; never enlarge caps or fabricate owners.
        let mut config:serde_json::Value=serde_json::from_slice(raw_fixture::CONFIG).unwrap();
        config["model_type"]=serde_json::json!("qwen3");
        config["hidden_size"]=serde_json::json!(words.len());
        config["head_dim"]=serde_json::json!(2);
        config["attention_dropout"]=serde_json::json!(0.0);
        config["use_sliding_window"]=serde_json::json!(false);
        config["use_cache"]=serde_json::json!(true);
        config["max_window_layers"]=serde_json::json!(1);
        let mut f=raw_fixture::Fixture::from_config(&serde_json::to_vec(&config).unwrap());
        // Pay existing original ledger BEFORE edit/hash. No fresh/reset ledger.
        let work=f.files[2].1.len()+2*words.len()+128;
        let seed=f.seed.as_mut().unwrap();
        seed.admit_collection(0,seed.collection_charge.payload_bytes(),u64::try_from(work).unwrap()).unwrap();
        let gamma=f.tensors.iter().find(|t|t.name=="model.layers.0.input_layernorm.weight").unwrap();
        assert_eq!(gamma.shape,[words.len()]);
        let header=u64::from_le_bytes(f.files[2].1[..8].try_into().unwrap()) as usize;
        let start=8+header+usize::try_from(gamma.begin).unwrap();
        for (bytes,word) in f.files[2].1[start..start+2*words.len()].chunks_exact_mut(2).zip(words) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        f.hashes[2]=Sha256::digest(&f.files[2].1).into(); f
    }
    fn mathematical_max(words:&[u16]) -> u16 {
        // BF16 -> exact f64 numeric absolute values, then select corresponding
        // encoding. Independent numeric order, not production sign-mask fold.
        let value=words.iter().map(|w|f64::from(f32::from_bits(u32::from(*w)<<16)).abs())
            .max_by(|a,b|a.partial_cmp(b).unwrap()).unwrap();
        ((value as f32).to_bits()>>16) as u16
    }
    fn reads()->(usize,usize) {(NORM_READS.with(|n|n.get()),NORM_FACTORIES.with(|n|n.get()))}

    #[test]
    fn retained_owner_entire_gamma_numeric_max_and_single_pass() {
        let cases:&[&[u16]]=&[
            &[0x0000],&[0x8000,0x0000],&[0x8001,0x0002],
            &[0xbf80,0x3f00,0xc000,0x4000],&[0xdb00,0x0001,0x8000],
            &[0x0001,0x007f,0x807f,0x5aff],
        ];
        for graph in [RawGraph::Prefill,RawGraph::Decode] {for words in cases {
            let host=collect(words,graph); let lookup=input(&host,graph);
            let before=reads(); let norm=lookup.admit_input_norm_spec().unwrap();
            assert_eq!(norm.gamma_max_abs_bits,mathematical_max(words));
            assert_eq!(norm.gamma.words.as_slice(),*words);
            assert_eq!(reads(),(before.0+2,before.1+1));
            let i=host.root.inspect_host().unwrap(); let p=i.parts();
            let tensor=&p.physical.inventory.tensors[norm.capability.gamma_tensor];
            let original_file=p.physical.files[tensor.file].file.as_ref().unwrap();
            assert!(Arc::ptr_eq(&norm.gamma_file,original_file));
            assert_eq!(norm.extent[1]-norm.extent[0],2*words.len() as u64);
            assert!(norm.gamma.reservation.charge.is_for(p.final_custody.original.budget()));
            assert!(p.final_custody.collection_charge.payload_bytes()>=NORM_BOOTSTRAP_BYTES);
            drop(i); drop(norm);
            assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
        }}
        // Finite BF16 extrema exceed source Q8 range. Seal reads coefficients;
        // these counters observe gamma admission only, not source-seal I/O.
        let rejected:&[&[u16]]=&[&[0xff7f,0x0001,0x8000],&[0x0001,0x007f,0x807f,0x7f7f]];
        for graph in [RawGraph::Prefill,RawGraph::Decode] {for words in rejected {
            let host=ingest(fixture(words)); let before=reads();
            let graph=match graph {RawGraph::Prefill=>"Prefill",RawGraph::Decode=>"Decode"};
            assert!(matches!(host.finish(),Err(Error::Binding)),"gamma source rejection: graph={graph}, words={words:04x?}");
            assert!(matches!(host.claim_reader(),Err(Error::Retired)));
            assert_eq!(reads(),before);
            assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
            host.retire().unwrap(); host.release_final_charges().unwrap();
            assert!(host.root.inspect_host().is_err());
            assert_eq!(reads(),before);
        }}
    }

    #[test]
    fn retained_owner_max_in_later_4096_byte_window() {
        for index in [0,2047,2048,2049] {
            let mut words=vec![0x8001;2050]; words[index]=0xdb00;
            let host=collect(&words,RawGraph::Prefill); let lookup=input(&host,RawGraph::Prefill);
            let before=reads(); let norm=lookup.admit_input_norm_spec().unwrap();
            assert_eq!(norm.gamma_max_abs_bits,mathematical_max(&words));
            assert_eq!(norm.gamma_max_abs_bits,0x5b00);
            assert_eq!(norm.gamma.words,words);
            assert_eq!(reads(),(before.0+3,before.1+1));
            drop(norm);
        }
    }

    #[test]
    fn late_nonfinite_read_and_length_failures_issue_no_owner() {
        // Extend existing post-read hook to Inf/NaN. Unmodified nonfinite source
        // would already be refused by finish; these are privileged late faults,
        // not claims of admitting a nonfinite source or provider I/O errors.
        for bad in [0x7f80u16,0xff80,0x7fc1,0xffc1] {
            let mut workspace=SourceDecodeWorkspace::new();
            assert!(raw::decode_finite(raw::RawScalarType::Bf16Le,&bad.to_le_bytes(),&mut workspace).is_err());
        }
        for fault in 0..8 {
            let words=vec![0x3f80;2050]; let host=collect(&words,RawGraph::Prefill);
            let lookup=input(&host,RawGraph::Prefill); let before=reads();
            NORM_GAMMA_PREWIPE.with(|n|n.set(None)); NORM_GAMMA_DROP.with(|n|n.set(None));
            NORM_SCRATCH_DROP.with(|n|n.set(None));
            NORM_NONFINITE_AT.with(|n|n.set(match fault {0|3=>Some(0),1|4=>Some(1024),2|5=>Some(2049),_=>None}));
            NORM_NONFINITE_BITS.with(|n|n.set(if fault<3 {0x7f80} else {0xffc1}));
            NORM_FAIL_READ.with(|n|n.set(if fault==6 {Some(1)} else {None}));
            // Explicit test-only length corruption AFTER whole finite fold,
            // before existing length/capacity validation. No production fault API.
            NORM_FAIL_LENGTH.with(|n|n.set(fault==7));
            let result=lookup.admit_input_norm_spec();
            NORM_NONFINITE_AT.with(|n|n.set(None)); NORM_FAIL_READ.with(|n|n.set(None));
            NORM_NONFINITE_BITS.with(|n|n.set(0x7f80));
            NORM_FAIL_LENGTH.with(|n|n.set(false));
            assert!(result.is_err());
            let (wiped,covered)=NORM_GAMMA_DROP.with(|n|n.get()).unwrap();
            let (scratch,sc)=NORM_SCRATCH_DROP.with(|n|n.get()).unwrap();
            assert!(wiped && scratch); assert_eq!(covered,sc);
            assert_eq!(reads().1,before.1+1);
            assert!(host.claim_reader().is_err());
            assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
        }
        // Commit holds no inspection after retirement; no reachable commit-fault
        // injector exists here. Do not fabricate one or claim that matrix tested.
    }

    fn norm_oracle(n:usize,t:usize,d:usize) -> (usize,usize) {
        let g=2*d; let windows=g/FRAME+usize::from(g%FRAME!=0);
        let workspace=size_of::<SourceDecodeWorkspace>(); let names=16*(NAME+1);
        // Actual target aggregate sizes, no guessed two-byte owner increment.
        let c=3*size_of::<AdmittedRawNormSpec>()+2*size_of::<Result<AdmittedRawNormSpec,Error>>()
            +3*size_of::<NormAdmissionLocals<'_>>();
        let old_work=4096+n*names+(1<<20)*128+128*(NAME+1)+t*names
            +windows*128+g*16+d*128+16*(g+FRAME+workspace)+c;
        let old_bytes=g+FRAME+workspace+c;
        (old_work,old_bytes)
    }
    fn check_norm_quote(lookup:&RawLookupActivation) {
        let i=lookup.source.input.reader.inspect_idle().unwrap(); let p=i.parts();
        let n=graph_operations(&p,lookup.source.input.graph).len();
        let t=p.physical.inventory.tensors.len(); let d=lookup.shape()[2];
        let (old_work,old_bytes)=norm_oracle(n,t,d); drop(i);
        let q=norm_spec_demand(lookup).unwrap();
        assert_eq!(q.work,u64::try_from(old_work+50*d+23).unwrap());
        assert_eq!(q.resident_bytes,old_bytes+7);
    }

    #[test]
    fn norm_and_descendant_actual_layout_quote_oracles() {
        // Max width is a PURE scalar quote, not a checkpoint or giant allocation.
        for d in [1,1<<20] {
            let (old_work,old_bytes)=norm_oracle(1,1,d);
            let q=scalar_quote(d,old_work,old_bytes).unwrap();
            assert_eq!(q.work,u64::try_from(old_work+50*d+23).unwrap());
            assert_eq!(q.resident_bytes,old_bytes+7);
        }
        let host=collect(&[0x8001,0x4000],RawGraph::Prefill); let lookup=input(&host,RawGraph::Prefill);
        check_norm_quote(&lookup);
        let shape=lookup.shape(); let lanes=shape[0]*shape[1]*shape[2]; let rows=shape[0]*shape[1];
        let controls=3*size_of::<RawFirstNormActivation>()+2*size_of::<Result<RawFirstNormActivation,Error>>()
            +2*crate::original_import::owner_guard_bytes::<LegacyCompanion>()+32*size_of::<usize>()+2048;
        let core=pllm_core::field_float::rms_norm_bf16_row_work(shape[2]).unwrap();
        let q=raw_first_norm::demand_for_tests(shape).unwrap();
        assert_eq!(q.work,u64::try_from(rows*core+lanes*64+rows*128+controls+4096).unwrap());
        assert_eq!(q.resident_bytes,lanes*size_of::<u16>()+controls);
        drop(lookup);
    }

    fn bootstrap_base_oracle()->usize {
        let execution=size_of::<[usize;3]>()+size_of::<PrimitiveQuote>()+size_of::<Result<PrimitiveQuote,Error>>()
            +size_of::<[usize;4]>()+size_of::<std::array::IntoIter<usize,4>>()
            +size_of::<[usize;5]>()+size_of::<std::array::IntoIter<usize,5>>()
            +10*(size_of::<usize>()+size_of::<Option<usize>>()+size_of::<Result<usize,Error>>())
            +size_of::<Result<u64,std::num::TryFromIntError>>()
            +size_of::<Result<(),Error>>()+size_of::<pllm_models::source_work::SourceControlQuote>();
        size_of::<&RawLookupActivation>()+size_of::<PrimitiveQuote>()+size_of::<Result<PrimitiveQuote,Error>>()
            +size_of::<LegacyReaderInspection<'_>>()+size_of::<Result<LegacyReaderInspection<'_>,Error>>()
            +size_of::<RawRegistration<'_>>()+size_of::<[usize;3]>()+size_of::<std::array::IntoIter<usize,3>>()
            +size_of::<[usize;9]>()+size_of::<std::array::IntoIter<usize,9>>()
            +size_of::<[usize;4]>()+size_of::<std::array::IntoIter<usize,4>>()
            +12*(size_of::<usize>()+size_of::<Option<usize>>()+size_of::<Result<usize,Error>>())
            +size_of::<Result<u64,std::num::TryFromIntError>>()+execution
    }
    fn leave_work(host:&RawHost,remaining:u64)->OriginalSourcePlan {
        let i=host.root.inspect_host().unwrap(); let p=i.parts(); let c=p.final_custody;
        let limits=p.companion.limits;
        let bootstrap=c.original.lower_bootstrap_bytes(limits).unwrap();
        let sibling=c.original.lower(c.root.charge_external(bootstrap).unwrap(),c.original.workload(),limits).unwrap();
        assert!(sibling.same_origin(&c.original));
        let fill=limits.max_work.checked_sub(sibling.resources().prepaid_work).unwrap().checked_sub(remaining).unwrap();
        c.original.prepay_primitive_work(&c.controller,fill).unwrap(); sibling
    }
    fn pay(host:&RawHost,sibling:&OriginalSourcePlan,work:u64)->Result<(),original_source::Error> {
        crate::original_import::test_support::pay_original_sibling(&host.root,sibling,work)
    }

    #[test]
    fn exact_marginal_work_original_ledger_and_preheader_refusal() {
        let (v,p,s)=query_oracle(); let base=bootstrap_base_oracle();
        assert_eq!(NORM_BOOTSTRAP_BYTES,base+s);
        let prefix=u64::try_from(2*base+11+v+p+24).unwrap();
        // Ordinary quote-derived reservation boundary, PLUS independent demand
        // and new census oracles. No assertion of whole old quote completeness.
        for short in [false,true] {
            let host=collect(&[0x8001,0x4000],RawGraph::Prefill); let lookup=input(&host,RawGraph::Prefill);
            check_norm_quote(&lookup); let q=norm_quote_for_tests(&lookup);
            let sibling=leave_work(&host,prefix+q.work-u64::from(short));
            let before=reads(); let result=lookup.admit_input_norm_spec();
            assert_eq!(result.is_err(),short);
            if short {assert_eq!(reads(),before);} else {assert_eq!(reads(),(before.0+2,before.1+1));}
            assert_eq!(pay(&host,&sibling,0).is_err(),short);
            if !short {assert!(pay(&host,&sibling,1).is_err());}
            drop(result);
            assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
        }
        // Bootstrap itself refuses before query/body: source demand grants no
        // credit for its own query. Same original sibling burns on work failure.
        let host=collect(&[0,0x8000],RawGraph::Prefill); let lookup=input(&host,RawGraph::Prefill);
        let sibling=leave_work(&host,u64::try_from(2*base+11+v+p-1).unwrap());
        let before=reads(); assert!(lookup.admit_input_norm_spec().is_err());
        assert_eq!(reads(),before); assert!(pay(&host,&sibling,0).is_err());
    }

    #[test]
    fn exact_marginal_storage_original_reservation_and_preheader_refusal() {
        let (v,p,_)=query_oracle(); let prefix=u64::try_from(2*bootstrap_base_oracle()+11+v+p+24).unwrap();
        for short in [false,true] {
            let host=collect(&[0x8001,0x4000],RawGraph::Prefill); let lookup=input(&host,RawGraph::Prefill);
            check_norm_quote(&lookup); let q=norm_quote_for_tests(&lookup);
            let sibling=leave_work(&host,prefix+q.work);
            let mut outside={let i=host.root.inspect_host().unwrap();i.parts().final_custody.root.charge_external(0).unwrap()};
            let used=outside.budget().used_bytes();
            outside.resize_payload(MAX_PROGRAM_BYTES-used-q.resident_bytes-size_of::<OwnedExternalCharge>()+usize::from(short)).unwrap();
            let live=outside.budget().used_bytes(); let before=reads();
            NORM_GAMMA_DROP.with(|n|n.set(None)); NORM_SCRATCH_DROP.with(|n|n.set(None));
            ORIGINAL_REFUSAL.with(|n|n.set(None));
            let result=lookup.admit_input_norm_spec(); assert_eq!(result.is_err(),short);
            if short {
                assert_eq!(reads(),before);
                assert_eq!(ORIGINAL_REFUSAL.with(|n|n.get()).unwrap().3,live);
                assert!(NORM_GAMMA_DROP.with(|n|n.get()).is_none());
                assert!(NORM_SCRATCH_DROP.with(|n|n.get()).is_none());
            } else {assert_eq!(outside.budget().used_bytes(),MAX_PROGRAM_BYTES);}
            pay(&host,&sibling,0).unwrap(); assert!(pay(&host,&sibling,1).is_err());
            drop(result); drop(outside);
            assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
        }
    }
}
