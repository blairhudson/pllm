//! Inactive, value-only T00--T13 composition. No production caller or authority.
//! A closed source block is a review contract, not a payment or custody proof.
//! Synthetic complete graphs belong only in ordinary arithmetic tests.
use super::{abi, finish_census};
use crate::original_source;
use super::super::super::stage_t_header_census as header_source;

pub(super) type Row = (u64, u64, u64, usize);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Payer { External, Initial, Complete, Inherited }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub(super) enum Dependency {
    ProducerEntry, RetainedExperimentAndInputs, HeaderReservation,
    WorkingCoverAndPeak, ConsumePrefixAndDebit, TokenSplitAndModelPeak,
    Mint, SpecializedHeader, HeaderInstallAndReturn, FinishSpend,
    ResidentRetirement, InheritedPaymentsAndCleanup,
    LayoutWholeT, LayoutTFields, LayoutWholeToken, LayoutTokenFields,
    LayoutPrepareArgs, LayoutCharge, LayoutConfigMax, LayoutSchemaLength,
    LayoutManifest, LayoutManifestFloor, InheritedContract,
}
pub(super) const BLOCKS: [Dependency; 12] = [
    Dependency::ProducerEntry, Dependency::RetainedExperimentAndInputs,
    Dependency::HeaderReservation, Dependency::WorkingCoverAndPeak,
    Dependency::ConsumePrefixAndDebit, Dependency::TokenSplitAndModelPeak,
    Dependency::Mint, Dependency::SpecializedHeader,
    Dependency::HeaderInstallAndReturn, Dependency::FinishSpend,
    Dependency::ResidentRetirement, Dependency::InheritedPaymentsAndCleanup,
];

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct MissingSet(u64);
impl MissingSet {
    fn insert(&mut self, dependency: Dependency) { self.0 |= 1u64 << dependency as u8; }
    pub(super) fn contains(self, dependency: Dependency) -> bool {
        self.0 & (1u64 << dependency as u8) != 0
    }
}

// These are source-owned aggregate groups, not invented primitive counts. A
// future source owner may refine its descriptor internally without changing fees
// here. The finite group identity determines payer independently of row values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SiteId {
    T00, T01, T02, T03, T04, T05, T05P, T06, T07, T07P, T08, T09, T09P,
    T10Receive, T10Return,
    FinishInitial(u8), FinishLocalComplete(u8), Spend(u8),
    RetirementInitial(u8), RetirementComplete(u8),
    ExternalEntry, InheritedCleanup,
    T10FinishBoundary, T11C1, T13I6, T13OldPhase, T13C4, T11Reborrows,
}
impl SiteId {
    fn contract(self) -> Option<(Dependency, Payer, bool)> {
        use Dependency::*;
        use Payer::*;
        use SiteId::*;
        Some(match self {
            T00 | T01 => (ProducerEntry, Initial, false),
            ExternalEntry => (ProducerEntry, External, false),
            T02 | T03 => (RetainedExperimentAndInputs, Initial, false),
            T04 => (HeaderReservation, Initial, false),
            T05 | T05P => (WorkingCoverAndPeak, Initial, false),
            T06 => (ConsumePrefixAndDebit, Initial, false),
            T07 => (TokenSplitAndModelPeak, Complete, false),
            T07P => (TokenSplitAndModelPeak, Initial, false),
            T08 => (Mint, Complete, false),
            T09 | T09P => (SpecializedHeader, Initial, false),
            T10Receive | T10Return => (HeaderInstallAndReturn, Initial, false),
            FinishInitial(1..=5) => (FinishSpend, Initial, false),
            // C1's sole row is SP00: no second local C1 row exists.
            FinishLocalComplete(1..=4) => (FinishSpend, Complete, false),
            Spend(0..=11) => (FinishSpend, Complete, false),
            RetirementInitial(1..=5) => (ResidentRetirement, Initial, false),
            RetirementComplete(1..=4) => (ResidentRetirement, Complete, false),
            InheritedCleanup => (InheritedPaymentsAndCleanup, Inherited, false),
            T10FinishBoundary | T13I6 => (FinishSpend, Initial, true),
            T11C1 | T13OldPhase | T13C4 | T11Reborrows => (FinishSpend, Complete, true),
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct OwnedRow { pub(super) id: SiteId, pub(super) payer: Payer, pub(super) row: Row }
#[derive(Clone, Copy, Debug)]
pub(super) struct Alias { pub(super) id: SiteId, pub(super) owners: &'static [SiteId] }

// Separate success/refusal/unwind owners make endpoint coverage explicit. These
// are descriptor obligations, never runtime drop counters or retained observers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum OwnerId {
    CallerCreation, CallerRefusal, CallerUnwind,
    ExperimentInstall, ExperimentLoan,
    HeaderGuardRefusal, HeaderGuardUnwind,
    WorkingRefusal, CoverRefusal, PreparedRefusal, DebitRefusal,
    TokenLocalRefusal, QuoteRefusal, ConstructReturnedFailure,
    PostInstallPremintRefusal, TokenMintSuccess, TokenMintUnwind,
    HeaderReturnedSuccess, HeaderReturnedRefusal, HeaderReturnedUnwind,
    HeaderInstall, ProducerReturn,
    FinishBorrowedInitial, FinishMappedError, FinishPhaseReplacement, SpendLocals,
    FinalHeader, FinalExperiment, FinalTokenRootBeforeCharge,
    FinalPhase, FinalSAdmissionSourceBeforeCoverTerminal, FinalOuter,
    FinalResidentUnwind, InheritedPrepared, InheritedQuote,
    InheritedReturnedSource, InheritedImport,
}
impl OwnerId {
    fn dependency(self) -> Dependency {
        use Dependency::*;
        use OwnerId::*;
        match self {
            CallerCreation | CallerRefusal | CallerUnwind => ProducerEntry,
            ExperimentInstall | ExperimentLoan => RetainedExperimentAndInputs,
            HeaderGuardRefusal | HeaderGuardUnwind => HeaderReservation,
            WorkingRefusal | CoverRefusal => WorkingCoverAndPeak,
            PreparedRefusal | DebitRefusal => ConsumePrefixAndDebit,
            TokenLocalRefusal | QuoteRefusal | ConstructReturnedFailure => TokenSplitAndModelPeak,
            PostInstallPremintRefusal | TokenMintSuccess | TokenMintUnwind => Mint,
            HeaderReturnedSuccess | HeaderReturnedRefusal | HeaderReturnedUnwind => SpecializedHeader,
            HeaderInstall | ProducerReturn => HeaderInstallAndReturn,
            FinishBorrowedInitial | FinishMappedError | FinishPhaseReplacement | SpendLocals => FinishSpend,
            FinalHeader | FinalExperiment | FinalTokenRootBeforeCharge | FinalPhase |
                FinalSAdmissionSourceBeforeCoverTerminal | FinalOuter | FinalResidentUnwind => ResidentRetirement,
            InheritedPrepared | InheritedQuote | InheritedReturnedSource | InheritedImport => InheritedPaymentsAndCleanup,
        }
    }

    fn endpoints(self) -> (SiteId, SiteId) {
        use OwnerId::*;
        use SiteId::*;
        match self {
            CallerCreation => (T00, RetirementInitial(1)),
            CallerRefusal => (T01, RetirementInitial(1)),
            CallerUnwind => (T00, RetirementInitial(1)),
            ExperimentInstall => (T02, RetirementInitial(5)),
            ExperimentLoan => (T03, RetirementInitial(5)),
            HeaderGuardRefusal | HeaderGuardUnwind => (T04, RetirementInitial(2)),
            WorkingRefusal | CoverRefusal => (T05, RetirementInitial(2)),
            PreparedRefusal | DebitRefusal => (T06, RetirementInitial(3)),
            TokenLocalRefusal => (T07, RetirementComplete(1)),
            QuoteRefusal | ConstructReturnedFailure => (T07, RetirementComplete(2)),
            PostInstallPremintRefusal => (T08, RetirementComplete(2)),
            TokenMintSuccess | TokenMintUnwind => (T08, RetirementComplete(3)),
            HeaderReturnedSuccess => (T09, T10Receive),
            HeaderReturnedRefusal | HeaderReturnedUnwind => (T09, RetirementInitial(4)),
            HeaderInstall => (T10Receive, RetirementInitial(4)),
            ProducerReturn => (T10Return, RetirementInitial(1)),
            FinishBorrowedInitial => (FinishInitial(3), FinishInitial(5)),
            FinishMappedError => (FinishLocalComplete(2), FinishLocalComplete(4)),
            FinishPhaseReplacement => (FinishLocalComplete(3), FinishLocalComplete(4)),
            SpendLocals => (Spend(0), Spend(11)),
            FinalHeader => (T10Receive, RetirementInitial(4)),
            FinalExperiment => (T02, RetirementInitial(5)),
            FinalTokenRootBeforeCharge => (T08, RetirementComplete(3)),
            FinalPhase => (T01, RetirementInitial(5)),
            FinalSAdmissionSourceBeforeCoverTerminal => (T07, RetirementInitial(5)),
            FinalOuter | FinalResidentUnwind => (T00, RetirementInitial(1)),
            InheritedPrepared | InheritedQuote | InheritedReturnedSource | InheritedImport =>
                (InheritedCleanup, InheritedCleanup),
        }
    }
}
pub(super) const REQUIRED_OWNERS: [OwnerId; 37] = {
    use OwnerId::*;
    [CallerCreation, CallerRefusal, CallerUnwind, ExperimentInstall, ExperimentLoan,
        HeaderGuardRefusal, HeaderGuardUnwind, WorkingRefusal, CoverRefusal,
        PreparedRefusal, DebitRefusal, TokenLocalRefusal, QuoteRefusal,
        ConstructReturnedFailure, PostInstallPremintRefusal, TokenMintSuccess,
        TokenMintUnwind, HeaderReturnedSuccess, HeaderReturnedRefusal,
        HeaderReturnedUnwind, HeaderInstall, ProducerReturn, FinishBorrowedInitial,
        FinishMappedError, FinishPhaseReplacement, SpendLocals, FinalHeader,
        FinalExperiment, FinalTokenRootBeforeCharge, FinalPhase,
        FinalSAdmissionSourceBeforeCoverTerminal, FinalOuter, FinalResidentUnwind,
        InheritedPrepared, InheritedQuote, InheritedReturnedSource, InheritedImport]
};

#[derive(Clone, Copy, Debug)]
pub(super) struct OwnerObligation {
    pub(super) owner: OwnerId,
    pub(super) acquisition: SiteId,
    pub(super) retirement: SiteId,
    pub(super) payer: Payer,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct ClosedBlock<'a> {
    pub(super) rows: &'a [OwnedRow],
    pub(super) aliases: &'a [Alias],
    pub(super) obligations: &'a [OwnerObligation],
    // Source owner explicitly identifies backing not closed by its own rows.
    pub(super) open_backing: &'a [OwnerId],
}

pub(super) struct HeaderAssembly { rows: [OwnedRow; 2] }

pub(super) const fn header_source_rows() -> [OwnedRow; 2] {
    let source=header_source::COMPOSITION_SOURCE;
    [OwnedRow {id:SiteId::T09,payer:Payer::Initial,row:source.t09},
        OwnedRow {id:SiteId::T09P,payer:Payer::Initial,row:source.t09p}]
}

/// Caller must census its actual Q(H,D), forwarding and loans. HB00/HC00
/// already owns the bridge C; T10 owns H receive/install. Neither is caller work.
/// Synthetic caller rows are arithmetic fixtures, never current-source closure.
pub(super) const fn assemble_header(caller: Row) -> HeaderAssembly {
    let mut rows=header_source_rows();let r=rows[0].row;
    rows[0].row=(
        match r.0.checked_add(caller.0) {Some(n)=>n,None=>panic!("T09 caller K overflow")},
        match r.1.checked_add(caller.1) {Some(n)=>n,None=>panic!("T09 caller V overflow")},
        match r.2.checked_add(caller.2) {Some(n)=>n,None=>panic!("T09 caller P overflow")},
        original_source::fixed_add(r.3,caller.3));
    HeaderAssembly {rows}
}

const HEADER_OBLIGATIONS: [OwnerObligation;3] = [
    OwnerObligation {owner:OwnerId::HeaderReturnedSuccess,acquisition:SiteId::T09,
        retirement:SiteId::T10Receive,payer:Payer::Initial},
    OwnerObligation {owner:OwnerId::HeaderReturnedRefusal,acquisition:SiteId::T09,
        retirement:SiteId::RetirementInitial(4),payer:Payer::Initial},
    OwnerObligation {owner:OwnerId::HeaderReturnedUnwind,acquisition:SiteId::T09,
        retirement:SiteId::RetirementInitial(4),payer:Payer::Initial},
];
const HEADER_OPEN_BACKING: [OwnerId;8] = [OwnerId::FinalHeader,OwnerId::FinalExperiment,
    OwnerId::FinalSAdmissionSourceBeforeCoverTerminal,OwnerId::FinalTokenRootBeforeCharge,
    OwnerId::FinalPhase,OwnerId::FinalOuter,OwnerId::InheritedReturnedSource,OwnerId::InheritedImport];

impl HeaderAssembly {
    pub(super) fn descriptor(&self) -> ClosedBlock<'_> {
        // Source metadata T13.I4 aliases HC08.H/Manifest/Q endpoints already
        // included in T09. RetirementInitial(4) adds only future producer cells;
        // it must not repeat header Cell Z, deep endpoints or Q release/Arc trees.
        // HB00/HC00 reference aliases likewise add no rows or backing ownership.
        ClosedBlock {rows:&self.rows,aliases:&[],obligations:&HEADER_OBLIGATIONS,
            open_backing:&HEADER_OPEN_BACKING}
    }
}
#[derive(Clone, Copy, Debug)]
pub(super) enum Block<'a> { Missing(Dependency), Closed(ClosedBlock<'a>) }

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SuccessorLayout {
    pub(super) whole_t: Option<usize>, pub(super) t_fields: Option<usize>,
    pub(super) whole_token: Option<usize>, pub(super) token_fields: Option<usize>,
    pub(super) prepare_args: Option<usize>, pub(super) charge: Option<usize>,
    pub(super) config_max: Option<usize>, pub(super) schema_length: Option<usize>,
    pub(super) manifest: Option<usize>, pub(super) manifest_floor: Option<usize>,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum InheritedBody { BootstrapQuery, Cover, Quote, Resources, Construct, ImportCleanup }
const SHARED_BODIES: [InheritedBody; 6] = [InheritedBody::BootstrapQuery, InheritedBody::Cover,
    InheritedBody::Quote, InheritedBody::Resources, InheritedBody::Construct, InheritedBody::ImportCleanup];
#[derive(Clone, Copy, Debug)]
pub(super) struct InheritedContract<'a> {
    pub(super) seed: u64, pub(super) terminal: usize,
    pub(super) shared_bodies: &'a [InheritedBody],
}
#[derive(Clone, Copy, Debug)]
pub(super) struct SuccessorInputs<'a> {
    pub(super) blocks: [Block<'a>; 12],
    pub(super) layout: SuccessorLayout,
    pub(super) inherited: Option<InheritedContract<'a>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CompositionError {
    Missing(MissingSet), BlockIdentity(Dependency), DuplicateRowOwner(SiteId),
    InvalidSite(SiteId), MissingSite(SiteId), UnknownAlias(SiteId), CyclicAlias(SiteId),
    PayerMismatch(SiteId), DuplicateOwner(OwnerId), MissingOwner(OwnerId),
    OwnerBlock(OwnerId), MissingAcquisition(OwnerId), MissingRetirement(OwnerId),
    EndpointOwnership(OwnerId), AliasOwnership(SiteId), InvalidInheritedContract, ArithmeticOverflow,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ClosedSuccessorQuote {
    initial_extra: Row, complete: Row,
    initial_seed: u64, successor_complete: u64,
    terminal_payload: usize, token_payload: usize,
    token_child: usize, manifest_payload: usize,
    manifest_child: usize, collection_payload: usize,
    collection_child: usize, copy_window: usize,
}

fn legacy() -> (u64, usize) {
    (original_source::STAGE_S_INITIAL_SEED,
        super::super::bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD)
}

/// Actual-source assembly. Private operands remain absent rather than mirroring
/// their owners. In particular ABI PrepareArgs is a proposed tuple, not a callable
/// producer witness. Header source rows exist, but its actual caller does not.
fn current_source_inputs() -> SuccessorInputs<'static> {
    let header=header_source::COMPOSITION_SOURCE;
    let mut blocks = BLOCKS.map(Block::Missing);
    blocks[9] = Block::Closed(finish_census::whole_composition_descriptor());
    SuccessorInputs {
        blocks,
        layout: SuccessorLayout {
            whole_t: Some(abi::T[0]), t_fields: Some(abi::T_FIELDS),
            whole_token: Some(std::mem::size_of::<original_source::PrepaidSuccessor>()),
            charge: Some(header.charge),
            config_max: Some(header.config_max),
            manifest: Some(header.manifest),
            schema_length: Some(header.schema_length), manifest_floor: Some(header.manifest_floor),
            ..SuccessorLayout::default()
        },
        inherited: None,
    }
}
pub(super) fn current_source_quote() -> Result<ClosedSuccessorQuote, CompositionError> {
    compose(&current_source_inputs())
}

fn missing(input: &SuccessorInputs<'_>) -> Result<MissingSet, CompositionError> {
    let mut result = MissingSet::default();
    for (index, block) in input.blocks.iter().enumerate() {
        if let Block::Missing(dependency) = block {
            if *dependency != BLOCKS[index] { return Err(CompositionError::BlockIdentity(BLOCKS[index])); }
            result.insert(*dependency);
        }
    }
    let l = input.layout;
    for (value, dependency) in [
        (l.whole_t, Dependency::LayoutWholeT), (l.t_fields, Dependency::LayoutTFields),
        (l.whole_token, Dependency::LayoutWholeToken), (l.token_fields, Dependency::LayoutTokenFields),
        (l.prepare_args, Dependency::LayoutPrepareArgs), (l.charge, Dependency::LayoutCharge),
        (l.config_max, Dependency::LayoutConfigMax), (l.schema_length, Dependency::LayoutSchemaLength),
        (l.manifest, Dependency::LayoutManifest), (l.manifest_floor, Dependency::LayoutManifestFloor),
    ] {
        if value.is_none() { result.insert(dependency); }
    }
    if input.inherited.is_none() { result.insert(Dependency::InheritedContract); }
    // Even a present finisher does not close its resident backing obligations.
    for block in &input.blocks {
        if let Block::Closed(block) = block {
            for owner in block.open_backing {
                if !input.blocks.iter().any(|block| match block {
                    Block::Closed(block) => block.obligations.iter().any(|o| o.owner == *owner),
                    Block::Missing(_) => false,
                }) { result.insert(owner.dependency()); }
            }
        }
    }
    Ok(result)
}

fn rows<'a>(input: &'a SuccessorInputs<'a>) -> impl Iterator<Item = &'a OwnedRow> {
    input.blocks.iter().flat_map(|b| match b { Block::Closed(b) => b.rows, _ => &[] })
}
fn aliases<'a>(input: &'a SuccessorInputs<'a>) -> impl Iterator<Item = &'a Alias> {
    input.blocks.iter().flat_map(|b| match b { Block::Closed(b) => b.aliases, _ => &[] })
}
fn obligations<'a>(input: &'a SuccessorInputs<'a>) -> impl Iterator<Item = &'a OwnerObligation> {
    input.blocks.iter().flat_map(|b| match b { Block::Closed(b) => b.obligations, _ => &[] })
}

fn resolve(input: &SuccessorInputs<'_>, id: SiteId, depth: usize) -> Result<Payer, CompositionError> {
    if let Some(row) = rows(input).find(|row| row.id == id) { return Ok(row.payer); }
    if depth > aliases(input).count() { return Err(CompositionError::CyclicAlias(id)); }
    let alias = aliases(input).find(|alias| alias.id == id).ok_or(CompositionError::UnknownAlias(id))?;
    let expected = id.contract().ok_or(CompositionError::InvalidSite(id))?.1;
    if alias.owners.is_empty() { return Err(CompositionError::UnknownAlias(id)); }
    for owner in alias.owners {
        if resolve(input, *owner, depth.checked_add(1).ok_or(CompositionError::ArithmeticOverflow)?)? != expected {
            return Err(CompositionError::PayerMismatch(id));
        }
    }
    Ok(expected)
}

// Mandatory aggregate coverage, independently of whether some other nonempty
// block happens to use the same payer. T13 aliases occupy no arithmetic row.
pub(super) const REQUIRED_ROWS: [SiteId; 47] = {
    use SiteId::*;
    [T00, T01, ExternalEntry, T02, T03, T04, T05, T05P, T06, T07, T07P, T08,
        T09, T09P, T10Receive, T10Return, FinishInitial(1), FinishInitial(2),
        FinishInitial(3), FinishInitial(4), FinishInitial(5),
        FinishLocalComplete(1), FinishLocalComplete(2), FinishLocalComplete(3), FinishLocalComplete(4),
        Spend(0), Spend(1), Spend(2), Spend(3), Spend(4), Spend(5), Spend(6),
        Spend(7), Spend(8), Spend(9), Spend(10), Spend(11),
        RetirementInitial(1), RetirementInitial(2), RetirementInitial(3),
        RetirementInitial(4), RetirementInitial(5), RetirementComplete(1),
        RetirementComplete(2), RetirementComplete(3), RetirementComplete(4), InheritedCleanup]
};
const REQUIRED_ALIASES: [SiteId; 6] = [SiteId::T10FinishBoundary, SiteId::T11C1,
    SiteId::T13I6, SiteId::T13OldPhase, SiteId::T13C4, SiteId::T11Reborrows];

fn alias_owners(id: SiteId) -> &'static [SiteId] {
    use SiteId::*;
    match id {
        T10FinishBoundary => &[FinishInitial(1)], T11C1 => &[Spend(0)],
        T13I6 => &[FinishInitial(1), FinishInitial(2), FinishInitial(4), FinishInitial(5)],
        T13OldPhase => &[FinishLocalComplete(4)], T13C4 => &[Spend(11)],
        T11Reborrows => &[Spend(0), Spend(11)], _ => &[],
    }
}

fn validate(input: &SuccessorInputs<'_>) -> Result<(), CompositionError> {
    for (index, block) in input.blocks.iter().enumerate() {
        let Block::Closed(block) = block else { continue };
        for row in block.rows {
            let (dependency, payer, alias) = row.id.contract().ok_or(CompositionError::InvalidSite(row.id))?;
            if dependency != BLOCKS[index] || alias { return Err(CompositionError::InvalidSite(row.id)); }
            if payer != row.payer { return Err(CompositionError::PayerMismatch(row.id)); }
            if row.id == SiteId::FinishLocalComplete(1) && row.row != (0, 0, 0, 0) {
                return Err(CompositionError::InvalidSite(row.id));
            }
            if rows(input).filter(|r| r.id == row.id).count() != 1 || aliases(input).any(|a| a.id == row.id) {
                return Err(CompositionError::DuplicateRowOwner(row.id));
            }
            // Inherited payments and externally authorized execution cannot be
            // smuggled into a new fee or supply a subtraction credit.
            if matches!(payer, Payer::Inherited | Payer::External) && row.row != (0, 0, 0, 0) {
                return Err(CompositionError::PayerMismatch(row.id));
            }
        }
        for alias in block.aliases {
            let (dependency, _, is_alias) = alias.id.contract().ok_or(CompositionError::InvalidSite(alias.id))?;
            if dependency != BLOCKS[index] || !is_alias { return Err(CompositionError::InvalidSite(alias.id)); }
            if aliases(input).filter(|a| a.id == alias.id).count() != 1 {
                return Err(CompositionError::DuplicateRowOwner(alias.id));
            }
            resolve(input, alias.id, 0)?;
            if alias.owners != alias_owners(alias.id) { return Err(CompositionError::AliasOwnership(alias.id)); }
        }
        for obligation in block.obligations {
            if obligation.owner.dependency() != BLOCKS[index] { return Err(CompositionError::OwnerBlock(obligation.owner)); }
            if obligations(input).filter(|o| o.owner == obligation.owner).count() != 1 {
                return Err(CompositionError::DuplicateOwner(obligation.owner));
            }
            resolve(input, obligation.acquisition, 0).map_err(|_| CompositionError::MissingAcquisition(obligation.owner))?;
            let payer = resolve(input, obligation.retirement, 0)
                .map_err(|_| CompositionError::MissingRetirement(obligation.owner))?;
            if payer != obligation.payer { return Err(CompositionError::PayerMismatch(obligation.retirement)); }
            if (obligation.acquisition, obligation.retirement) != obligation.owner.endpoints() {
                return Err(CompositionError::EndpointOwnership(obligation.owner));
            }
        }
    }
    for id in REQUIRED_ROWS {
        if !rows(input).any(|row| row.id == id) { return Err(CompositionError::MissingSite(id)); }
    }
    for id in REQUIRED_ALIASES { resolve(input, id, 0)?; }
    for owner in REQUIRED_OWNERS {
        if !obligations(input).any(|o| o.owner == owner) { return Err(CompositionError::MissingOwner(owner)); }
    }
    let inherited = input.inherited.ok_or(CompositionError::InvalidInheritedContract)?;
    if (inherited.seed, inherited.terminal) != legacy() || inherited.shared_bodies != SHARED_BODIES {
        return Err(CompositionError::InvalidInheritedContract);
    }
    Ok(())
}

fn add(a: Row, b: Row) -> Result<Row, CompositionError> {
    let overflow = CompositionError::ArithmeticOverflow;
    Ok((a.0.checked_add(b.0).ok_or(overflow)?, a.1.checked_add(b.1).ok_or(overflow)?,
        a.2.checked_add(b.2).ok_or(overflow)?, a.3.checked_add(b.3).ok_or(overflow)?))
}
fn work(row: Row) -> Result<u64, CompositionError> {
    row.0.checked_add(row.1).and_then(|kv| kv.checked_add(row.2)).ok_or(CompositionError::ArithmeticOverflow)
}
fn sum(terms: &[usize]) -> Result<usize, CompositionError> {
    terms.iter().try_fold(0usize, |n, term| n.checked_add(*term).ok_or(CompositionError::ArithmeticOverflow))
}

pub(super) fn compose(input: &SuccessorInputs<'_>) -> Result<ClosedSuccessorQuote, CompositionError> {
    let missing = missing(input)?;
    if missing != MissingSet::default() { return Err(CompositionError::Missing(missing)); }
    validate(input)?;
    let mut initial = (0, 0, 0, 0);
    let mut complete = (0, 0, 0, 0);
    for row in rows(input) {
        match row.payer {
            Payer::Initial => initial = add(initial, row.row)?,
            Payer::Complete => complete = add(complete, row.row)?,
            Payer::External | Payer::Inherited => {},
        }
    }
    // All operands were collected before validation; no partial quote escapes.
    let operand = |v: Option<usize>| v.ok_or(CompositionError::ArithmeticOverflow);
    let l = input.layout;
    let inherited = input.inherited.ok_or(CompositionError::InvalidInheritedContract)?;
    let token_payload = sum(&[operand(l.whole_token)?, operand(l.token_fields)?, complete.3])?;
    let manifest_payload = sum(&[operand(l.manifest)?, operand(l.schema_length)?, operand(l.config_max)?])?
        .max(operand(l.manifest_floor)?);
    let q = operand(l.charge)?;
    Ok(ClosedSuccessorQuote {
        initial_extra: initial, complete,
        initial_seed: inherited.seed.checked_add(work(initial)?).ok_or(CompositionError::ArithmeticOverflow)?,
        successor_complete: work(complete)?,
        terminal_payload: sum(&[inherited.terminal, operand(l.whole_t)?, operand(l.t_fields)?,
            operand(l.prepare_args)?, initial.3, complete.3])?,
        token_payload, token_child: sum(&[token_payload, q])?,
        manifest_payload, manifest_child: sum(&[manifest_payload, q])?,
        collection_payload: 0, collection_child: q, copy_window: operand(l.config_max)?,
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PeakFacts {
    pub(super) used_after_header_guards: usize,
    pub(super) used_after_working_cover: usize,
    pub(super) used_at_model_quote: usize,
    pub(super) post_split_bootstrap_charged: usize,
    pub(super) replacement_working_charged: usize,
    pub(super) used_before_header_copy: usize,
    pub(super) program_cap: usize, pub(super) native_cap: usize,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FitError { Overflow(u8), Underflow, ProgramCap(u8), NativeCap(u8) }

/// Supplied observations only: no native admission, reservation, observation or
/// chronology authority. Actual producers must still call native admit_peak.
pub(super) fn check_peak_arithmetic(q: &ClosedSuccessorQuote, f: PeakFacts) -> Result<[usize; 4], FitError> {
    let p05 = f.used_after_working_cover.checked_add(q.copy_window).ok_or(FitError::Overflow(5))?;
    let remaining = f.used_at_model_quote.checked_sub(f.post_split_bootstrap_charged).ok_or(FitError::Underflow)?;
    let p07 = remaining.checked_add(f.replacement_working_charged)
        .and_then(|p| p.checked_add(q.copy_window)).ok_or(FitError::Overflow(7))?;
    let p09 = f.used_before_header_copy.checked_add(q.copy_window).ok_or(FitError::Overflow(9))?;
    let peaks = [f.used_after_header_guards, p05, p07, p09];
    for (site, peak) in [4, 5, 7, 9].into_iter().zip(peaks) {
        if peak > f.program_cap { return Err(FitError::ProgramCap(site)); }
        if peak > f.native_cap { return Err(FitError::NativeCap(site)); }
    }
    Ok(peaks)
}

#[cfg(test)]
#[path = "whole_composition_tests.rs"]
mod tests;
