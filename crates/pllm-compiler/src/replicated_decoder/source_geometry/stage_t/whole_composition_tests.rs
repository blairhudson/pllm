//! Ordinary independent arithmetic/descriptor oracles. Synthetic closure here
//! proves no source authority, sponsorship, custody, admission or workload fit.
use super::*;
use super::finish_census;
use crate::original_source;

struct Fixture {
    rows: [Vec<OwnedRow>; 12],
    owners: [Vec<OwnerObligation>; 12],
    aliases: Vec<Alias>,
    layout: SuccessorLayout,
}

fn owner_cases() -> Vec<(usize, OwnerId, SiteId, SiteId, Payer)> {
    use OwnerId::*;
    use Payer::*;
    use SiteId::*;
    vec![
        (0, CallerCreation, T00, RetirementInitial(1), Initial),
        (0, CallerRefusal, T01, RetirementInitial(1), Initial),
        (0, CallerUnwind, T00, RetirementInitial(1), Initial),
        (1, ExperimentInstall, T02, RetirementInitial(5), Initial),
        (1, ExperimentLoan, T03, RetirementInitial(5), Initial),
        (2, HeaderGuardRefusal, T04, RetirementInitial(2), Initial),
        (2, HeaderGuardUnwind, T04, RetirementInitial(2), Initial),
        (3, WorkingRefusal, T05, RetirementInitial(2), Initial),
        (3, CoverRefusal, T05, RetirementInitial(2), Initial),
        (4, PreparedRefusal, T06, RetirementInitial(3), Initial),
        (4, DebitRefusal, T06, RetirementInitial(3), Initial),
        (5, TokenLocalRefusal, T07, RetirementComplete(1), Complete),
        (5, QuoteRefusal, T07, RetirementComplete(2), Complete),
        (5, ConstructReturnedFailure, T07, RetirementComplete(2), Complete),
        (6, PostInstallPremintRefusal, T08, RetirementComplete(2), Complete),
        (6, TokenMintSuccess, T08, RetirementComplete(3), Complete),
        (6, TokenMintUnwind, T08, RetirementComplete(3), Complete),
        (7, HeaderReturnedSuccess, T09, T10Receive, Initial),
        (7, HeaderReturnedRefusal, T09, RetirementInitial(4), Initial),
        (7, HeaderReturnedUnwind, T09, RetirementInitial(4), Initial),
        (8, HeaderInstall, T10Receive, RetirementInitial(4), Initial),
        (8, ProducerReturn, T10Return, RetirementInitial(1), Initial),
        (9, FinishBorrowedInitial, FinishInitial(3), FinishInitial(5), Initial),
        (9, FinishMappedError, FinishLocalComplete(2), FinishLocalComplete(4), Complete),
        (9, FinishPhaseReplacement, FinishLocalComplete(3), FinishLocalComplete(4), Complete),
        (9, SpendLocals, Spend(0), Spend(11), Complete),
        (10, FinalHeader, T10Receive, RetirementInitial(4), Initial),
        (10, FinalExperiment, T02, RetirementInitial(5), Initial),
        (10, FinalTokenRootBeforeCharge, T08, RetirementComplete(3), Complete),
        (10, FinalPhase, T01, RetirementInitial(5), Initial),
        (10, FinalSAdmissionSourceBeforeCoverTerminal, T07, RetirementInitial(5), Initial),
        (10, FinalOuter, T00, RetirementInitial(1), Initial),
        (10, FinalResidentUnwind, T00, RetirementInitial(1), Initial),
        (11, InheritedPrepared, InheritedCleanup, InheritedCleanup, Inherited),
        (11, InheritedQuote, InheritedCleanup, InheritedCleanup, Inherited),
        (11, InheritedReturnedSource, InheritedCleanup, InheritedCleanup, Inherited),
        (11, InheritedImport, InheritedCleanup, InheritedCleanup, Inherited),
    ]
}

impl Fixture {
    fn arithmetic_only() -> Self {
        use Payer::*;
        use SiteId::*;
        // Independent literal graph, not production REQUIRED_ROWS/OWNERS.
        let groups: [Vec<(SiteId, Payer)>; 12] = [
            vec![(T00, Initial), (T01, Initial), (ExternalEntry, External)],
            vec![(T02, Initial), (T03, Initial)],
            vec![(T04, Initial)], vec![(T05, Initial), (T05P, Initial)],
            vec![(T06, Initial)], vec![(T07, Complete), (T07P, Initial)],
            vec![(T08, Complete)], vec![(T09, Initial), (T09P, Initial)],
            vec![(T10Receive, Initial), (T10Return, Initial)],
            (1..=5).map(|n| (FinishInitial(n), Initial))
                .chain((1..=4).map(|n| (FinishLocalComplete(n), Complete)))
                .chain((0..12).map(|n| (Spend(n), Complete))).collect(),
            (1..=5).map(|n| (RetirementInitial(n), Initial))
                .chain((1..=4).map(|n| (RetirementComplete(n), Complete))).collect(),
            vec![(InheritedCleanup, Inherited)],
        ];
        let mut sequence = 0u64;
        let rows = groups.map(|group| group.into_iter().map(|(id, payer)| {
            sequence += 1;
            let row = if matches!(payer, External | Inherited) || id == FinishLocalComplete(1) {
                (0, 0, 0, 0)
            } else { (sequence, sequence + 2, sequence + 5, sequence as usize + 7) };
            OwnedRow { id, payer, row }
        }).collect());
        let mut owners: [Vec<OwnerObligation>; 12] = std::array::from_fn(|_| Vec::new());
        for (block, owner, acquisition, retirement, payer) in owner_cases() {
            owners[block].push(OwnerObligation { owner, acquisition, retirement, payer });
        }
        Self { rows, owners, aliases: vec![
            Alias { id: T10FinishBoundary, owners: &[FinishInitial(1)] },
            Alias { id: T11C1, owners: &[Spend(0)] },
            Alias { id: T13I6, owners: &[FinishInitial(1), FinishInitial(2), FinishInitial(4), FinishInitial(5)] },
            Alias { id: T13OldPhase, owners: &[FinishLocalComplete(4)] },
            Alias { id: T13C4, owners: &[Spend(11)] },
            Alias { id: T11Reborrows, owners: &[Spend(0), Spend(11)] },
        ], layout: SuccessorLayout {
            whole_t: Some(101), t_fields: Some(93), whole_token: Some(47),
            token_fields: Some(41), prepare_args: Some(127), charge: Some(29),
            config_max: Some(16), schema_length: Some(23), manifest: Some(59),
            manifest_floor: Some(103),
        } }
    }

    fn input(&self) -> SuccessorInputs<'_> {
        static SHARED: [InheritedBody; 6] = [InheritedBody::BootstrapQuery, InheritedBody::Cover,
            InheritedBody::Quote, InheritedBody::Resources, InheritedBody::Construct, InheritedBody::ImportCleanup];
        SuccessorInputs {
            blocks: std::array::from_fn(|n| Block::Closed(ClosedBlock {
                rows: &self.rows[n], aliases: if n == 9 { &self.aliases } else { &[] },
                obligations: &self.owners[n], open_backing: &[],
            })),
            layout: self.layout,
            inherited: Some(InheritedContract {
                seed: original_source::STAGE_S_INITIAL_SEED,
                terminal: super::super::super::bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD,
                shared_bodies: &SHARED,
            }),
        }
    }
}

#[test]
fn whole_composition_header_borrowed_source_u128_partition_oracle() {
    use header_source::{composition_callable,composition_callable_site,composition_metadata,
        callable_site_index,lookup_site_index,index,cell_paths,Site};
    fn add_site(out:&mut [u128;4],s:Site,n:usize) {
        let mut row=[s.2[0] as u128,s.2[1] as u128,s.2[2] as u128,s.3 as u128];
        for c in &s.4[..s.5] {
            row[0]+=1;row[1]+=u128::from(c.4);row[2]+=2*c.2 as u128;row[3]+=c.2 as u128;
        }
        for lane in 0..4 {out[lane]+=n as u128*row[lane];}
    }
    let m=composition_metadata();let mut expected=[[0u128;4];2];
    let mut imports=std::collections::BTreeSet::new();
    for (tables,instances,original) in [(m.original_tables,m.original_imports,true),(m.tables,m.imports,false)] {
        for &(instance,table,n) in instances {
            assert!(imports.insert((original,instance)));
            for &s in tables[table] {
                let peak=match instance {
                    "HC03.owned.budget.used"|"HC03.owned.budget.peak"|"HC03.used"|"HC03.admit"|"HC03.peak.ok_or"=>true,
                    "HC"=>s.0.starts_with("HC03."),_=>false,
                };
                add_site(&mut expected[usize::from(peak)],s,n);
                let meta=index(instance,s);
                assert_eq!((meta.instance,meta.local,meta.primitive),(instance,s.0,s.1));
                assert_ne!(meta.paths,0);assert!(!meta.owner.is_empty());assert!(!meta.delegation.is_empty());
                for role in 0..s.5 {
                    assert_ne!(cell_paths(instance,s,role,0),0);
                    if n>1 {assert_ne!(cell_paths(instance,s,role,n-1),0);}
                }
            }
        }
    }
    for key in 0..5 {
        assert_eq!(header_source::KEYS[key].len(),header_source::LENGTHS[key]);
        for &(family,sites) in header_source::LOOKUP_TEMPLATES {
            let n=match family {"F"|"endpoints"=>1,"E"=>header_source::NODES,
                "J"=>header_source::NODES+1,"U"=>header_source::NODES*header_source::LENGTHS[key],_=>panic!("unknown family")};
            for &s in sites {
                add_site(&mut expected[0],s,n);
                let meta=lookup_site_index(key,s);
                assert_eq!((meta.instance,meta.local),(header_source::KEYS[key],s.0));assert_ne!(meta.paths,0);
            }
        }
    }
    let mut callable_endpoints=std::collections::BTreeSet::new();
    for callable in 0..11 {
        let w=composition_callable(callable).expect("all eleven source witnesses required");
        assert!(w.adapter[1].is_power_of_two());assert!(w.invocation[1].is_power_of_two());
        let count=match callable {3=>10,9=>6,_=>12};
        for site in 0..count {
            let s=composition_callable_site(callable,site).unwrap();
            add_site(&mut expected[usize::from(callable==1)],s,1);
            let meta=callable_site_index(callable,s);
            assert_eq!(meta.instance,header_source::CALLABLE_SITES[callable]);assert_ne!(meta.paths,0);
            for role in 0..s.5 {assert!(callable_endpoints.insert((callable,meta.instance,meta.local,role)));}
        }
        assert!(composition_callable_site(callable,count).is_none());
    }
    let mut deep=std::collections::BTreeSet::new();
    for &s in m.allocations.iter().chain(m.deep_endpoints) {
        assert!(deep.insert(s.0));add_site(&mut expected[0],s,1);
    }
    for (row,oracle) in header_source_rows().into_iter().zip(expected) {
        assert_eq!([row.row.0 as u128,row.row.1 as u128,row.row.2 as u128,row.row.3 as u128],oracle);
        assert_eq!(row.payer,Payer::Initial);
    }
    assert_eq!(m.original_abi,original_source::HEADER_ORIGINAL_ABI);
    assert_eq!(m.original_poison,&original_source::HEADER_ORIGINAL_POISON);
    assert_eq!(m.frontiers.len(),47);assert_eq!(m.failure_index.len(),46);
    assert_eq!(m.guard_custody.len(),2);assert_eq!(m.guard_custody[0].1,1<<19);
    assert_eq!(m.guard_custody[1].1&(1<<19),0);
    assert_eq!(m.refusal_order,&["config.Vec.if.acquired","collection.Q","manifest.Q"]);
    assert_eq!(m.success_order.len(),14);assert_eq!(m.custody.len(),11);
    assert!(!m.q_paths.is_empty());assert!(!m.backing_delegation.is_empty());assert!(!m.native_boundaries.is_empty());
    assert!(m.aliases.contains(&("T09.caller.question","OUTSIDE: future caller Q(H,D), not bridge")));
    assert!(m.aliases.contains(&("T13.I4","HC08.H/Manifest/Q endpoints")));
    assert!(m.aliases.contains(&("HC00.call","HB06/HC00.call.owned.by.HB06")));
}

#[test]
fn whole_composition_header_caller_assembly_and_ownership_oracle() {
    let source=header_source::COMPOSITION_SOURCE;
    let base=header_source_rows();let caller=(3,5,7,11);
    let assembly=assemble_header(caller);let descriptor=assembly.descriptor();
    assert_eq!(descriptor.rows.len(),2);assert!(descriptor.aliases.is_empty());
    assert_eq!((base[0].id,base[1].id),(SiteId::T09,SiteId::T09P));
    assert_eq!(base[0].row,source.t09);assert_eq!(base[1].row,source.t09p);
    assert_eq!(descriptor.rows[0].row,(source.t09.0+3,source.t09.1+5,source.t09.2+7,source.t09.3+11));
    assert_eq!(descriptor.rows[1].row,source.t09p);
    for row in descriptor.rows {assert_eq!(row.payer,Payer::Initial);}
    let expected=[(OwnerId::HeaderReturnedSuccess,SiteId::T10Receive),
        (OwnerId::HeaderReturnedRefusal,SiteId::RetirementInitial(4)),
        (OwnerId::HeaderReturnedUnwind,SiteId::RetirementInitial(4))];
    assert_eq!(descriptor.obligations.len(),3);
    for (o,(owner,retirement)) in descriptor.obligations.iter().zip(expected) {
        assert_eq!((o.owner,o.acquisition,o.retirement,o.payer),(owner,SiteId::T09,retirement,Payer::Initial));
    }
    assert_eq!(descriptor.open_backing,&[OwnerId::FinalHeader,OwnerId::FinalExperiment,
        OwnerId::FinalSAdmissionSourceBeforeCoverTerminal,OwnerId::FinalTokenRootBeforeCharge,
        OwnerId::FinalPhase,OwnerId::FinalOuter,OwnerId::InheritedReturnedSource,OwnerId::InheritedImport]);
    let fixture=Fixture::arithmetic_only();let mut input=fixture.input();
    input.blocks[7]=Block::Closed(descriptor);
    let quote=compose(&input).unwrap();
    let mut initial=[0u128;4];
    for row in rows(&input).filter(|r|r.payer==Payer::Initial) {
        for (lane,value) in [row.row.0 as u128,row.row.1 as u128,row.row.2 as u128,row.row.3 as u128].into_iter().enumerate() {initial[lane]+=value;}
    }
    assert_eq!([quote.initial_extra.0 as u128,quote.initial_extra.1 as u128,
        quote.initial_extra.2 as u128,quote.initial_extra.3 as u128],initial);
    let h=source.manifest+source.schema_length+source.config_max;
    assert_eq!(quote.manifest_payload,(fixture.layout.manifest.unwrap()+fixture.layout.schema_length.unwrap()
        +fixture.layout.config_max.unwrap()).max(fixture.layout.manifest_floor.unwrap()));
    assert!(h.max(source.manifest_floor)>=h);
    for owner in descriptor.open_backing {
        let mut missing=Fixture::arithmetic_only();
        for obligations in &mut missing.owners {obligations.retain(|o|o.owner!=*owner);}
        let mut input=missing.input();input.blocks[7]=Block::Closed(descriptor);
        assert!(compose(&input).is_err(),"open header backing {owner:?}");
    }
    let mut missing_endpoint=Fixture::arithmetic_only();
    missing_endpoint.rows[10].retain(|r|r.id!=SiteId::RetirementInitial(4));
    let mut input=missing_endpoint.input();input.blocks[7]=Block::Closed(descriptor);
    assert_eq!(compose(&input),Err(CompositionError::MissingRetirement(OwnerId::HeaderReturnedRefusal)));
    let mut current=current_source_inputs();current.blocks[7]=Block::Closed(descriptor);
    assert!(matches!(compose(&current),Err(CompositionError::Missing(_))));
}

#[test]
fn whole_composition_header_caller_overflow_and_layout_oracle() {
    let source=header_source::COMPOSITION_SOURCE;
    for caller in [(u64::MAX,0,0,0),(0,u64::MAX,0,0),(0,0,u64::MAX,0),(0,0,0,usize::MAX)] {
        assert!(std::panic::catch_unwind(||assemble_header(caller)).is_err());
    }
    let input=current_source_inputs();
    assert_eq!(input.layout.schema_length,Some(source.schema_length));
    assert_eq!(input.layout.manifest_floor,Some(source.manifest_floor));
    assert_eq!(input.layout.manifest,Some(source.manifest));assert_eq!(input.layout.charge,Some(source.charge));
    assert!(matches!(input.blocks[7],Block::Missing(Dependency::SpecializedHeader)));
    // Same-unit source capacity operands, not default/test equality claims.
    assert_eq!(source.manifest,std::mem::size_of::<super::super::Manifest>());
    assert_eq!(source.charge,std::mem::size_of::<super::super::OwnedExternalCharge>());
    let fixture=Fixture::arithmetic_only();let mut complete=fixture.input();
    complete.layout.manifest=Some(source.manifest);complete.layout.schema_length=Some(source.schema_length);
    complete.layout.config_max=Some(source.config_max);complete.layout.manifest_floor=Some(source.manifest_floor);
    complete.layout.charge=Some(source.charge);
    let q=compose(&complete).unwrap();
    assert_eq!(q.manifest_payload,(source.manifest+source.schema_length+source.config_max).max(source.manifest_floor));
    assert_eq!(q.manifest_child,q.manifest_payload+source.charge);
    assert_eq!((q.collection_payload,q.collection_child,q.copy_window),(0,source.charge,source.config_max));
}

#[test]
fn whole_composition_current_dependency_oracle() {
    use Dependency::*;
    let expected = [ProducerEntry, RetainedExperimentAndInputs, HeaderReservation,
        WorkingCoverAndPeak, ConsumePrefixAndDebit, TokenSplitAndModelPeak, Mint,
        SpecializedHeader, HeaderInstallAndReturn, ResidentRetirement,
        InheritedPaymentsAndCleanup, LayoutTokenFields, LayoutPrepareArgs, InheritedContract];
    let all = [ProducerEntry, RetainedExperimentAndInputs, HeaderReservation,
        WorkingCoverAndPeak, ConsumePrefixAndDebit, TokenSplitAndModelPeak, Mint,
        SpecializedHeader, HeaderInstallAndReturn, FinishSpend, ResidentRetirement,
        InheritedPaymentsAndCleanup, LayoutWholeT, LayoutTFields, LayoutWholeToken,
        LayoutTokenFields, LayoutPrepareArgs, LayoutCharge, LayoutConfigMax,
        LayoutSchemaLength, LayoutManifest, LayoutManifestFloor, InheritedContract];
    let Err(CompositionError::Missing(set)) = current_source_quote() else { panic!("actual source must remain unresolved") };
    assert_eq!(set.0.count_ones(), 14, "eleven blocks + two layouts + inherited contract");
    assert_eq!(set.0, expected.iter().fold(0u64, |bits, dependency| bits | (1u64 << *dependency as u8)));
    for dependency in all { assert_eq!(set.contains(dependency), expected.contains(&dependency), "{dependency:?}"); }

    // An accepted synthetic header cannot accidentally close T00--T08/T10/T13.
    let fixture = Fixture::arithmetic_only();
    let accepted = fixture.input();
    let mut current = current_source_inputs();
    current.blocks[7] = accepted.blocks[7];
    let Err(CompositionError::Missing(after_header)) = compose(&current) else { panic!("header is not whole composition") };
    assert_eq!(after_header.0, set.0 & !(1u64 << SpecializedHeader as u8));
    for dependency in all {
        assert_eq!(after_header.contains(dependency), expected.contains(&dependency) && dependency != SpecializedHeader);
    }
}

#[test]
fn whole_composition_synthetic_u128_oracle_arithmetic_only() {
    let fixture = Fixture::arithmetic_only();
    let quote = compose(&fixture.input()).unwrap();
    let mut expected = [[0u128; 4]; 2];
    for row in fixture.rows.iter().flatten() {
        let partition = match row.payer { Payer::Initial => 0, Payer::Complete => 1, _ => continue };
        for (n, value) in [row.row.0 as u128, row.row.1 as u128, row.row.2 as u128, row.row.3 as u128].into_iter().enumerate() {
            expected[partition][n] += value;
        }
    }
    let observed = |r: Row| [r.0 as u128, r.1 as u128, r.2 as u128, r.3 as u128];
    assert_eq!(observed(quote.initial_extra), expected[0]);
    assert_eq!(observed(quote.complete), expected[1]);
    assert_eq!(quote.initial_seed as u128, original_source::STAGE_S_INITIAL_SEED as u128 + expected[0][..3].iter().sum::<u128>());
    assert_eq!(quote.successor_complete as u128, expected[1][..3].iter().sum::<u128>());
    assert_eq!(quote.token_payload as u128, 47 + 41 + expected[1][3]);
    assert_eq!(quote.token_child as u128, 47 + 41 + expected[1][3] + 29);
    assert_eq!(quote.terminal_payload as u128,
        super::super::super::bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD as u128 + 101 + 93 + 127 + expected[0][3] + expected[1][3]);
    assert_eq!((quote.manifest_payload, quote.manifest_child), (103, 132));
    assert_eq!((quote.collection_payload, quote.collection_child, quote.copy_window), (0, 29, 16));
    let mut larger_manifest = fixture.input();
    larger_manifest.layout.manifest_floor = Some(1);
    assert_eq!(compose(&larger_manifest).unwrap().manifest_payload, 59 + 23 + 16);
}

#[test]
fn whole_composition_each_dependency_and_owner_endpoint_required() {
    let fixture = Fixture::arithmetic_only();
    for (n, dependency) in [Dependency::ProducerEntry, Dependency::RetainedExperimentAndInputs,
        Dependency::HeaderReservation, Dependency::WorkingCoverAndPeak,
        Dependency::ConsumePrefixAndDebit, Dependency::TokenSplitAndModelPeak,
        Dependency::Mint, Dependency::SpecializedHeader, Dependency::HeaderInstallAndReturn,
        Dependency::FinishSpend, Dependency::ResidentRetirement, Dependency::InheritedPaymentsAndCleanup].into_iter().enumerate() {
        let mut input = fixture.input();
        input.blocks[n] = Block::Missing(dependency);
        assert_eq!(compose(&input), Err(CompositionError::Missing(MissingSet(1u64 << dependency as u8))));
    }
    for (block, owner, _, _, _) in owner_cases() {
        let mut fixture = Fixture::arithmetic_only();
        fixture.owners[block].retain(|o| o.owner != owner);
        assert_eq!(compose(&fixture.input()), Err(CompositionError::MissingOwner(owner)));
        for acquisition in [true, false] {
            let mut fixture = Fixture::arithmetic_only();
            let obligation = fixture.owners[block].iter_mut().find(|o| o.owner == owner).unwrap();
            if acquisition { obligation.acquisition = SiteId::Spend(255); }
            else { obligation.retirement = SiteId::Spend(255); }
            let expected = if acquisition { CompositionError::MissingAcquisition(owner) }
                else { CompositionError::MissingRetirement(owner) };
            assert_eq!(compose(&fixture.input()), Err(expected));
        }
    }
    for block in 0..12 {
        for n in 0..fixture.rows[block].len() {
            let mut missing = Fixture::arithmetic_only();
            missing.rows[block].remove(n);
            assert!(compose(&missing.input()).is_err(), "required row {block}/{n}");
        }
    }
}

#[test]
fn whole_composition_each_layout_and_inherited_exact_missing_set() {
    use Dependency::*;
    let fixture = Fixture::arithmetic_only();
    assert!(compose(&fixture.input()).is_ok(), "otherwise complete arithmetic fixture");
    for (index, dependency) in [LayoutWholeT, LayoutTFields, LayoutWholeToken, LayoutTokenFields,
        LayoutPrepareArgs, LayoutCharge, LayoutConfigMax, LayoutSchemaLength, LayoutManifest, LayoutManifestFloor]
        .into_iter().enumerate() {
        let mut input = fixture.input();
        let slots = [&mut input.layout.whole_t, &mut input.layout.t_fields,
            &mut input.layout.whole_token, &mut input.layout.token_fields,
            &mut input.layout.prepare_args, &mut input.layout.charge,
            &mut input.layout.config_max, &mut input.layout.schema_length,
            &mut input.layout.manifest, &mut input.layout.manifest_floor];
        *slots.into_iter().nth(index).unwrap() = None;
        assert_eq!(compose(&input), Err(CompositionError::Missing(MissingSet(1u64 << dependency as u8))),
            "only {dependency:?} removed");
    }
    let mut input = fixture.input();
    input.inherited = None;
    assert_eq!(compose(&input), Err(CompositionError::Missing(MissingSet(1u64 << InheritedContract as u8))));
}

// Independent aggregate expressions from finish's literal body types. Neither
// adapter rows, LOCAL_ROWS, census helpers nor anonymous ABI leaves feed this
// oracle. The existing finish_census::tests checks individual lexical sites;
// these separately derived expressions protect the composition adapter itself.
fn literal_finisher_groups() -> [[u128; 4]; 9] {
    use super::super::{Error, OwnedCharged, RawHeaderStage, StageTOwner, StageTPhase, json};
    use std::{convert::Infallible, mem::size_of, ops::ControlFlow};
    type Res = Result<(), Error>;
    type Residual = Result<Infallible, Error>;
    type Flow = ControlFlow<Residual, ()>;
    fn b<T>() -> u128 { size_of::<T>() as u128 }
    fn z<T>() -> u128 { size_of::<&mut T>() as u128 }
    // Seven independently listed Option-loan expansions. I is the Option loan,
    // R its projected reference. Twenty endpoints move to INITIAL I5, not C4.
    fn slot<I, R>() -> ([u128; 4], [u128; 4]) {
        let endpoints = 3 * z::<I>() + 2 * z::<(I,)>() + 7 * z::<Option<R>>()
            + 6 * z::<R>() + 2 * z::<bool>();
        ([1, 9, 3 * b::<I>() + 2 * b::<(I,)>() + 9 * b::<Option<R>>() + 6 * b::<R>() + 4 * b::<bool>(),
            3 * b::<I>() + 2 * b::<(I,)>() + 7 * b::<Option<R>>() + 6 * b::<R>() + 2 * b::<bool>()],
            [20, 7, 2 * endpoints, endpoints])
    }
    fn mapper<F: FnOnce(original_source::Error) -> Error>(_: &F) -> [[u128; 4]; 9] {
        type O = original_source::Error;
        let a = b::<(&mut StageTOwner,)>();
        let r = b::<Res>();
        let d = b::<Error>();
        let phase = b::<StageTPhase>();
        let boolean = b::<bool>();
        let i1_z = 2 * z::<(&mut StageTOwner,)>() + 2 * z::<Res>() + 2 * z::<&mut StageTOwner>();
        let i2_z = z::<StageTPhase>() + 5 * z::<bool>() + 2 * z::<Error>() + 2 * z::<Res>();
        let i1 = [7, 4, 2 * (a + r) + 2 * b::<&mut StageTOwner>() + 2 * r + 2 * i1_z,
            2 * (a + r) + 2 * b::<&mut StageTOwner>() + i1_z];
        let i2 = [10, 11, 2 * phase + 8 * boolean + 2 * d + 4 * r + 2 * i2_z,
            phase + 5 * boolean + 2 * d + 2 * r + i2_z];
        let slots = [
            slot::<&Option<RawHeaderStage>, &RawHeaderStage>(),
            slot::<&Option<OwnedCharged<json::ImportedValue>>, &OwnedCharged<json::ImportedValue>>(),
            slot::<&Option<original_source::SourceAdmission>, &original_source::SourceAdmission>(),
            slot::<&Option<original_source::FundedRequestSource>, &original_source::FundedRequestSource>(),
            slot::<&Option<original_source::EarlyRequestCover>, &original_source::EarlyRequestCover>(),
            slot::<&Option<super::super::OwnedExternalCharge>, &super::super::OwnedExternalCharge>(),
            slot::<&mut Option<original_source::PrepaidSuccessor>, &mut original_source::PrepaidSuccessor>(),
        ];
        let mut i3 = [0; 4];
        let mut i5 = [0; 4];
        for (control, endpoints) in slots {
            for lane in 0..4 { i3[lane] += control[lane]; i5[lane] += endpoints[lane]; }
        }
        // Seven missing-slot Binding/Err/return paths, each with four owned
        // logical error/Result endpoints. Phase refusal remains wholly in I2.
        let i4_z = 2 * z::<Error>() + 2 * z::<Res>();
        let i4 = [28, 42, 7 * (2 * d + 4 * r + 2 * i4_z), 7 * (2 * d + 2 * r + i4_z)];
        let adapter_args = b::<(Result<(), O>, F)>();
        let invoke_args = b::<(F, (O,))>();
        let forward_args = b::<(O,)>();
        // map_err item/adapter/match, both Result arms, invoke/direct helper,
        // actual owned O parameter, ?, and refusal return. No SP work here.
        let c2 = [3, 10,
            b::<F>() + 2 * adapter_args + b::<Result<(), O>>() + 2 * boolean + 2 * b::<O>()
                + 2 * invoke_args + 2 * forward_args + 9 * r + 9 * d
                + 2 * b::<Flow>() + b::<()>() + 2 * b::<Residual>(),
            b::<F>() + 2 * adapter_args + b::<Result<(), O>>() + boolean
                + 2 * invoke_args + 2 * forward_args + 6 * r + 7 * d
                + b::<Flow>() + b::<Residual>() + b::<()>()];
        let c3 = [0, 3, 3 * phase + 2 * b::<()>() + 2 * r,
            2 * phase + 2 * b::<()>() + 2 * r];
        // C2 contributes 26 endpoints/17 enum visits; C3 contributes seven/five.
        // Old resident phase has one Z, never a second phase construction.
        let c2_z = z::<F>() + 2 * z::<(Result<(), O>, F)>() + 6 * z::<Res>()
            + z::<Result<(), O>>() + z::<bool>() + 2 * z::<(F, (O,))>()
            + 7 * z::<Error>() + 2 * z::<(O,)>() + z::<O>()
            + z::<Flow>() + z::<Residual>() + z::<()>();
        let c3_z = 3 * z::<StageTPhase>() + 2 * z::<()>() + 2 * z::<Res>();
        let c4 = [33, 22, 2 * (c2_z + c3_z), c2_z + c3_z];
        [i1, i2, i3, i4, i5, [0; 4], c2, c3, c4]
    }
    mapper(&super::super::successor_error)
}

#[test]
fn whole_composition_finish_spend_import_and_alias_oracle() {
    use SiteId::*;
    let descriptor = finish_census::whole_composition_descriptor();
    assert_eq!(descriptor.rows.len(), 21);
    assert_eq!(descriptor.aliases.len(), 6);
    assert_eq!(descriptor.open_backing, &[OwnerId::FinalHeader, OwnerId::FinalExperiment,
        OwnerId::FinalSAdmissionSourceBeforeCoverTerminal, OwnerId::FinalTokenRootBeforeCharge, OwnerId::FinalPhase]);
    let local = literal_finisher_groups();
    let identities = [(FinishInitial(1), Payer::Initial), (FinishInitial(2), Payer::Initial),
        (FinishInitial(3), Payer::Initial), (FinishInitial(4), Payer::Initial),
        (FinishInitial(5), Payer::Initial), (FinishLocalComplete(1), Payer::Complete),
        (FinishLocalComplete(2), Payer::Complete), (FinishLocalComplete(3), Payer::Complete),
        (FinishLocalComplete(4), Payer::Complete)];
    for (n, (id, payer)) in identities.into_iter().enumerate() {
        let row = descriptor.rows[n];
        assert_eq!((row.id, row.payer), (id, payer));
        assert_eq!([row.row.0 as u128, row.row.1 as u128, row.row.2 as u128, row.row.3 as u128], local[n], "{id:?}");
    }
    assert_eq!(local[5], [0; 4]);
    for group in &local[6..9] { assert!(group.iter().any(|lane| *lane != 0)); }
    for n in 0..12 {
        assert_eq!(descriptor.rows[9 + n].id, Spend(n as u8));
        assert_eq!(descriptor.rows[9 + n].payer, Payer::Complete);
        assert_eq!(descriptor.rows[9 + n].row, original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS[n]);
    }
    let fixture = Fixture::arithmetic_only();
    let mut input = fixture.input();
    input.blocks[9] = Block::Closed(descriptor);
    let quote = compose(&input).unwrap();
    let mut finisher = [[0u128; 4]; 2];
    for (n, group) in local.into_iter().enumerate() {
        for lane in 0..4 { finisher[usize::from(n >= 5)][lane] += group[lane]; }
    }
    // Spend owner remains private. Import its already reviewed complete rows,
    // exactly once, independently of the adapter's list and its aggregate.
    for spend in original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS {
        for (lane, value) in [spend.0 as u128, spend.1 as u128, spend.2 as u128, spend.3 as u128].into_iter().enumerate() {
            finisher[1][lane] += value;
        }
    }
    let mut expected = finisher;
    for row in fixture.rows.iter().enumerate().filter(|(n, _)| *n != 9).flat_map(|(_, rows)| rows) {
        let partition = match row.payer { Payer::Initial => 0, Payer::Complete => 1, _ => continue };
        for (lane, value) in [row.row.0 as u128, row.row.1 as u128, row.row.2 as u128, row.row.3 as u128].into_iter().enumerate() {
            expected[partition][lane] += value;
        }
    }
    assert_eq!([quote.initial_extra.0 as u128, quote.initial_extra.1 as u128,
        quote.initial_extra.2 as u128, quote.initial_extra.3 as u128], expected[0]);
    assert_eq!([quote.complete.0 as u128, quote.complete.1 as u128,
        quote.complete.2 as u128, quote.complete.3 as u128], expected[1]);
    assert_eq!(quote.initial_seed as u128,
        original_source::STAGE_S_INITIAL_SEED as u128 + expected[0][..3].iter().sum::<u128>());
    assert_eq!(quote.successor_complete as u128, expected[1][..3].iter().sum::<u128>());
    for alias in descriptor.aliases {
        assert!(!descriptor.rows.iter().any(|r| r.id == alias.id));
    }
    // Alias target retirement coverage is already in row sums, never another Z.
    let mut doubled = Fixture::arithmetic_only();
    let spend = *doubled.rows[9].iter().find(|r| r.id == Spend(0)).unwrap();
    doubled.rows[9].push(spend);
    assert_eq!(compose(&doubled.input()), Err(CompositionError::DuplicateRowOwner(Spend(0))));
    let mut duplicate_boundary = Fixture::arithmetic_only();
    duplicate_boundary.rows[9].iter_mut().find(|r| r.id == FinishLocalComplete(1)).unwrap().row = (1, 1, 1, 1);
    assert_eq!(compose(&duplicate_boundary.input()), Err(CompositionError::InvalidSite(FinishLocalComplete(1))));
    let mut unknown = Fixture::arithmetic_only();
    unknown.aliases[0].owners = &[Spend(255)];
    assert_eq!(compose(&unknown.input()), Err(CompositionError::UnknownAlias(Spend(255))));
    let mut cyclic = Fixture::arithmetic_only();
    cyclic.aliases[0].owners = &[T10FinishBoundary];
    assert!(matches!(compose(&cyclic.input()), Err(CompositionError::CyclicAlias(_))));
    let mut wrong_owner = Fixture::arithmetic_only();
    wrong_owner.aliases[0].owners = &[FinishInitial(2)];
    assert_eq!(compose(&wrong_owner.input()), Err(CompositionError::AliasOwnership(T10FinishBoundary)));
    let mut wrong_payer = Fixture::arithmetic_only();
    wrong_payer.rows[7][0].payer = Payer::Complete;
    assert_eq!(compose(&wrong_payer.input()), Err(CompositionError::PayerMismatch(T09)));
    let mut wrong_boundary = Fixture::arithmetic_only();
    wrong_boundary.aliases[0].owners = &[Spend(0)];
    assert_eq!(compose(&wrong_boundary.input()), Err(CompositionError::PayerMismatch(T10FinishBoundary)));
}

#[test]
fn whole_composition_complete_work_exact_u64_boundary_oracle() {
    let limit = u64::MAX as u128;
    // Each case keeps every individual lane representable; the oracle separately
    // identifies overflow at K+V versus the following (K+V)+P operation.
    for (k, v, p, accepted, kv_overflow) in [
        (limit - 2, 1, 1, true, false),
        (limit, 1, 0, false, true),
        (limit - 1, 1, 1, false, false),
    ] {
        let mut fixture = Fixture::arithmetic_only();
        for row in fixture.rows.iter_mut().flatten() { row.row = (0, 0, 0, 0); }
        fixture.rows[6][0].row = (u64::try_from(k).unwrap(), u64::try_from(v).unwrap(), u64::try_from(p).unwrap(), 0);
        assert_eq!(k + v > limit, kv_overflow);
        assert_eq!(k + v + p <= limit, accepted);
        let result = compose(&fixture.input());
        if accepted {
            let quote = result.unwrap();
            assert_eq!(quote.successor_complete as u128, k + v + p);
            assert_eq!(quote.successor_complete, u64::MAX);
        } else {
            assert_eq!(k + v + p, limit + 1);
            assert_eq!(result, Err(CompositionError::ArithmeticOverflow));
        }
    }
}

#[test]
fn whole_composition_initial_seed_exact_u64_boundary_oracle() {
    let limit = u64::MAX as u128;
    let seed = original_source::STAGE_S_INITIAL_SEED as u128;
    let increment = limit - seed;
    for extra in [0u128, 1] {
        let mut fixture = Fixture::arithmetic_only();
        for row in fixture.rows.iter_mut().flatten() { row.row = (0, 0, 0, 0); }
        fixture.rows[0][0].row = (u64::try_from(increment - 2).unwrap(), 1,
            u64::try_from(1 + extra).unwrap(), 0);
        let oracle_work = (increment - 2) + 1 + (1 + extra);
        assert!(oracle_work <= limit, "work itself must not overflow");
        assert_eq!(seed + oracle_work, limit + extra);
        let result = compose(&fixture.input());
        if extra == 0 {
            assert_eq!(result.unwrap().initial_seed as u128, seed + oracle_work);
        } else { assert_eq!(result, Err(CompositionError::ArithmeticOverflow)); }
    }
}

#[test]
fn whole_composition_payload_and_typed_child_exact_usize_boundary_oracle() {
    let limit = usize::MAX as u128;
    let mut fixture = Fixture::arithmetic_only();
    for row in fixture.rows.iter_mut().flatten() { row.row = (0, 0, 0, 0); }
    // Synthetic layout operands are arithmetic fixtures only. They never reserve
    // these sizes or replace the current source owner's missing layout adapter.
    for extra in [0u128, 1] {
        let mut token_child = fixture.input();
        let whole = limit - 41 - 29 + extra;
        token_child.layout.whole_token = Some(usize::try_from(whole).unwrap());
        let payload = whole + 41;
        let child = payload + 29;
        assert!(payload <= limit);
        assert_eq!(child, limit + extra);
        let result = compose(&token_child);
        if extra == 0 {
            let quote = result.unwrap();
            assert_eq!(quote.token_payload as u128, payload);
            assert_eq!(quote.token_child as u128, child);
        } else { assert_eq!(result, Err(CompositionError::ArithmeticOverflow)); }

        let mut token_payload = fixture.input();
        token_payload.layout.charge = Some(0);
        let whole = limit - 41 + extra;
        token_payload.layout.whole_token = Some(usize::try_from(whole).unwrap());
        assert_eq!(whole + 41, limit + extra);
        let result = compose(&token_payload);
        if extra == 0 {
            let quote = result.unwrap();
            assert_eq!(quote.token_payload as u128, whole + 41);
            assert_eq!(quote.token_child as u128, whole + 41);
        } else { assert_eq!(result, Err(CompositionError::ArithmeticOverflow)); }

        let mut terminal = fixture.input();
        let inherited = super::super::super::bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD as u128;
        let whole = limit - inherited - 93 - 127 + extra;
        terminal.layout.whole_t = Some(usize::try_from(whole).unwrap());
        let oracle = inherited + whole + 93 + 127;
        assert_eq!(oracle, limit + extra);
        let result = compose(&terminal);
        if extra == 0 { assert_eq!(result.unwrap().terminal_payload as u128, oracle); }
        else { assert_eq!(result, Err(CompositionError::ArithmeticOverflow)); }

        let mut manifest_child = fixture.input();
        let manifest = limit - 23 - 16 - 29 + extra;
        manifest_child.layout.manifest = Some(usize::try_from(manifest).unwrap());
        let payload = (manifest + 23 + 16).max(103);
        let child = payload + 29;
        assert!(payload <= limit);
        assert_eq!(child, limit + extra);
        let result = compose(&manifest_child);
        if extra == 0 {
            let quote = result.unwrap();
            assert_eq!(quote.manifest_payload as u128, payload);
            assert_eq!(quote.manifest_child as u128, child);
        } else { assert_eq!(result, Err(CompositionError::ArithmeticOverflow)); }

        let mut manifest_payload = fixture.input();
        manifest_payload.layout.charge = Some(0);
        let manifest = limit - 23 - 16 + extra;
        manifest_payload.layout.manifest = Some(usize::try_from(manifest).unwrap());
        let payload = (manifest + 23 + 16).max(103);
        assert_eq!(payload, limit + extra);
        let result = compose(&manifest_payload);
        if extra == 0 {
            let quote = result.unwrap();
            assert_eq!(quote.manifest_payload as u128, payload);
            assert_eq!(quote.manifest_child as u128, payload);
        } else { assert_eq!(result, Err(CompositionError::ArithmeticOverflow)); }
    }
}

#[test]
fn whole_composition_overflow_and_inherited_contract_oracle() {
    for partition in [0, 6] {
        for component in 0..4 {
            let mut fixture = Fixture::arithmetic_only();
            let r = &mut fixture.rows[partition][0].row;
            match component { 0 => r.0 = u64::MAX, 1 => r.1 = u64::MAX,
                2 => r.2 = u64::MAX, _ => r.3 = usize::MAX }
            assert_eq!(compose(&fixture.input()), Err(CompositionError::ArithmeticOverflow));
        }
    }
    let fixture = Fixture::arithmetic_only();
    for operand in 0..10 {
        let mut input = fixture.input();
        let slots = [&mut input.layout.whole_t, &mut input.layout.t_fields,
            &mut input.layout.whole_token, &mut input.layout.token_fields,
            &mut input.layout.prepare_args, &mut input.layout.charge,
            &mut input.layout.config_max, &mut input.layout.schema_length,
            &mut input.layout.manifest, &mut input.layout.manifest_floor];
        *slots.into_iter().nth(operand).unwrap() = Some(usize::MAX);
        // A maximum floor can be represented, but its typed child cannot.
        assert_eq!(compose(&input), Err(CompositionError::ArithmeticOverflow));
    }
    let mut changed_seed = fixture.input();
    changed_seed.inherited.as_mut().unwrap().seed += 1;
    assert_eq!(compose(&changed_seed), Err(CompositionError::InvalidInheritedContract));
    let mut changed_terminal = fixture.input();
    changed_terminal.inherited.as_mut().unwrap().terminal += 1;
    assert_eq!(compose(&changed_terminal), Err(CompositionError::InvalidInheritedContract));
    let mut changed_shared = fixture.input();
    changed_shared.inherited.as_mut().unwrap().shared_bodies = &[];
    assert_eq!(compose(&changed_shared), Err(CompositionError::InvalidInheritedContract));
    let mut wrong_endpoint = Fixture::arithmetic_only();
    wrong_endpoint.owners[10][0].retirement = SiteId::T00;
    assert_eq!(compose(&wrong_endpoint.input()), Err(CompositionError::EndpointOwnership(OwnerId::FinalHeader)));

    // Separate row-component overflow from work(K+V+P) and seed+work overflow.
    for initial in [true, false] {
        let mut isolated = Fixture::arithmetic_only();
        for row in isolated.rows.iter_mut().flatten() { row.row = (0, 0, 0, 0); }
        if initial { isolated.rows[0][0].row = (u64::MAX, 0, 0, 0); }
        else { isolated.rows[6][0].row = (u64::MAX, 1, 0, 0); }
        assert_eq!(compose(&isolated.input()), Err(CompositionError::ArithmeticOverflow));
    }
}

#[test]
fn whole_composition_all_layout_missing_and_invalid_descriptor_oracle() {
    use Dependency::*;
    let fixture = Fixture::arithmetic_only();
    let mut input = fixture.input();
    input.layout = SuccessorLayout::default();
    let Err(CompositionError::Missing(set)) = compose(&input) else { panic!("missing layout operands") };
    for dependency in [LayoutWholeT, LayoutTFields, LayoutWholeToken, LayoutTokenFields,
        LayoutPrepareArgs, LayoutCharge, LayoutConfigMax, LayoutSchemaLength, LayoutManifest, LayoutManifestFloor] {
        assert!(set.contains(dependency), "{dependency:?}");
    }
    let mut invalid = Fixture::arithmetic_only();
    invalid.rows[0][2].row = (1, 0, 0, 0);
    assert_eq!(compose(&invalid.input()), Err(CompositionError::PayerMismatch(SiteId::ExternalEntry)));
    let mut inherited = Fixture::arithmetic_only();
    inherited.rows[11][0].row = (0, 0, 1, 0);
    assert_eq!(compose(&inherited.input()), Err(CompositionError::PayerMismatch(SiteId::InheritedCleanup)));
    let mut duplicate = Fixture::arithmetic_only();
    let first_owner = duplicate.owners[0][0];
    duplicate.owners[0].push(first_owner);
    assert_eq!(compose(&duplicate.input()), Err(CompositionError::DuplicateOwner(OwnerId::CallerCreation)));
    let mut alias_duplicate = Fixture::arithmetic_only();
    alias_duplicate.aliases.push(alias_duplicate.aliases[0]);
    assert_eq!(compose(&alias_duplicate.input()), Err(CompositionError::DuplicateRowOwner(SiteId::T10FinishBoundary)));
    let mut alias_missing = Fixture::arithmetic_only();
    alias_missing.aliases.remove(0);
    assert_eq!(compose(&alias_missing.input()), Err(CompositionError::UnknownAlias(SiteId::T10FinishBoundary)));
}

#[test]
fn whole_composition_owner_paths_and_resident_order_oracle() {
    let fixture = Fixture::arithmetic_only();
    let input = fixture.input();
    assert!(compose(&input).is_ok());
    // Distinct endpoints for owned Q, prepared/quote/returned F, premint and H
    // refusal are not inferred from a successful final-owner drop.
    for owner in [OwnerId::HeaderGuardRefusal, OwnerId::HeaderGuardUnwind,
        OwnerId::WorkingRefusal, OwnerId::CoverRefusal, OwnerId::PreparedRefusal,
        OwnerId::DebitRefusal, OwnerId::TokenLocalRefusal, OwnerId::QuoteRefusal,
        OwnerId::ConstructReturnedFailure, OwnerId::PostInstallPremintRefusal,
        OwnerId::HeaderReturnedRefusal, OwnerId::HeaderReturnedUnwind,
        OwnerId::FinalTokenRootBeforeCharge, OwnerId::FinalSAdmissionSourceBeforeCoverTerminal] {
        assert_eq!(fixture.owners.iter().flatten().filter(|o| o.owner == owner).count(), 1);
    }
    // This descriptor cut does not execute owner destruction. Source-order
    // assertions only protect existing no-extraction residence and slot census.
    let owner = include_str!("../stage_t.rs");
    let positions = ["header: Option<", "experiment: Option<", "successor: Option<",
        "phase: StageTPhase,", "initial: StageSOwner,"].map(|field| owner.find(field).unwrap());
    assert!(positions.windows(2).all(|p| p[0] < p[1]));
    for slot in ["self.header.as_ref()", "self.experiment.as_ref()",
        "self.initial.admission.as_ref()", "self.initial.source.as_ref()",
        "self.initial.cover.as_ref()", "self.initial.terminal.as_ref()",
        "self.successor.as_mut()"] { assert_eq!(owner.matches(slot).count(), 1); }
    assert!(owner.find("successor.spend(admission, source)").unwrap()
        < owner.find("self.phase = StageTPhase::Finished").unwrap());
}

fn facts() -> PeakFacts {
    // Model observation includes retained E=100, token=60, header guards=80,
    // other=420, remaining working=340. Split transfers 60, not new backing.
    PeakFacts { used_after_header_guards: 1000, used_after_working_cover: 984,
        used_at_model_quote: 1000, post_split_bootstrap_charged: 340,
        replacement_working_charged: 324, used_before_header_copy: 984,
        program_cap: 1000, native_cap: 1000 }
}

#[test]
fn whole_composition_four_peak_arithmetic_oracle() {
    let fixture = Fixture::arithmetic_only();
    let q = compose(&fixture.input()).unwrap();
    assert_eq!(check_peak_arithmetic(&q, facts()), Ok([1000; 4]));
    // Isolate each observation so each one-short failure identifies its site.
    for site in [4, 5, 7, 9] {
        let mut f = facts();
        match site { 4 => f.used_after_header_guards += 1,
            5 => f.used_after_working_cover += 1,
            7 => f.replacement_working_charged += 1,
            _ => f.used_before_header_copy += 1 }
        assert_eq!(check_peak_arithmetic(&q, f), Err(FitError::ProgramCap(site)));
        f.program_cap = usize::MAX;
        assert_eq!(check_peak_arithmetic(&q, f), Err(FitError::NativeCap(site)));
    }
    let mut underflow = facts();
    underflow.post_split_bootstrap_charged = 1001;
    assert_eq!(check_peak_arithmetic(&q, underflow), Err(FitError::Underflow));
    for addition in 0..4 {
        let mut f = facts();
        let site = match addition {
            0 => { f.used_after_working_cover = usize::MAX; 5 },
            1 => { f.replacement_working_charged = usize::MAX; 7 },
            2 => { f.replacement_working_charged = usize::MAX - 660; 7 },
            _ => { f.used_before_header_copy = usize::MAX; 9 },
        };
        assert_eq!(check_peak_arithmetic(&q, f), Err(FitError::Overflow(site)));
    }
    // Wrong earlier snapshot silently underestimates retained token inventory.
    // Arithmetic alone cannot authenticate chronology: independent oracle must.
    let mut before_split = facts();
    before_split.post_split_bootstrap_charged = 400;
    let wrong = check_peak_arithmetic(&q, before_split).unwrap();
    assert_eq!(wrong[2], 940);
    assert_ne!(wrong[2], 100 + 60 + 80 + 420 + 324 + 16);
    let f = facts();
    let independent = [f.used_after_header_guards as u128,
        f.used_after_working_cover as u128 + 16,
        f.used_at_model_quote as u128 - f.post_split_bootstrap_charged as u128 + f.replacement_working_charged as u128 + 16,
        f.used_before_header_copy as u128 + 16];
    assert_eq!(independent, [1000; 4]);
}

#[test]
fn whole_composition_inactive_source_barrier() {
    let evaluator = include_str!("whole_composition.rs");
    for forbidden in ["Arc<", "OwnedBudget", ".spend(", ".prepay_policy(",
        "charge_external(", "admit_peak(", "new_stage_t(", "impl StageTOwner", "fn mint", "fn consume"] {
        assert!(!evaluator.contains(forbidden), "inactive evaluator introduced {forbidden}");
    }
    // Source owner body and payer mechanisms remain in their existing files.
    // No literal specialization counts or default/test ABI decimals asserted.
    assert_eq!(std::mem::size_of::<Row>(), std::mem::size_of::<(u64, u64, u64, usize)>());
}
