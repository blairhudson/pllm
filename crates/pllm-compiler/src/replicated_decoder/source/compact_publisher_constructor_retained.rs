//! Empty-collector constructor accounting. The initial reservation charges `known`;
//! the other terms are individual accounting witnesses.
//!
//! Inputs are the immutable prefill operation count and the existing combined
//! sum of operation-ID plus weight/bias-name lengths, AFTER the paid constructor
//! census. This scalar helper does not repeat that walk or inspect a plan.
//!
//! `source_shapes_from_plan` inserts at most one borrowed ID per operation into
//! `BTreeMap<&str, usize>`. Its `known` map overlaps the growing `shapes` map,
//! but is gone before requests, ordered-vector and snapshot construction. This
//! term must not be carried into those later phases as another retained owner.
//! `known` owns no ID backing. The existing paid `names` census still includes
//! operation IDs plus weight/bias names for OTHER constructor owners.
//!
//! Rust 1.85.1 assumptions: BTreeMap uses B=6, up to 11 key/value slots and 12
//! child edges per internal node; insertion splits full nodes, possibly adding
//! a root. The shared full-node-per-entry allowance includes unused slots,
//! edges and split/construction overlap. For (&str, usize), its logical policy
//! is 16 * (size_of::<(&str, usize)>() + size_of::<usize>()) + 128:
//! 640 bytes on 64-bit. The fat borrowed key occupies TWO words, not one.
//! Pinned node.rs stores 11 keys, 11 values, a parent pointer, two u16 fields
//! and (internally) 12 thin child pointers. These fit the shared hull; we do not
//! replace its split allowance with one exact leaf/internal node layout.
//! It is NOT an allocator layout or physical-memory claim.
//! Empty known maps allocate no node; do not round zero entries up to one.
//!
//! Duplicate IDs retain the first borrowed key and replace its width with the
//! last reached occurrence's width. Insertion follows both weight and bias:
//! even a self-reused ID reads its strict-prefix predecessor. No cloned ID or
//! incoming duplicate string backing exists. Returned shapes still own names
//! through name.into(); Rust 1.85.1 copies their live bytes, not spare capacity.
//!
//! The map's source-level inline header is separate from the heap-node
//! allowance; it is not a SourceHeaderEntry or another copy of the original
//! plan's strings. Other constructor owners need their own nonoverlapping terms.
//! No allocator physical bytes, allocator/call/control/drop work, admission,
//! authorization or executable funding follows. No installed tariff/cap changes.
//!
//! Ordered and snapshot arrays below use their actual element layouts, not a
//! guessed pointer-width multiplier. Paid-census `records` bounds either requested
//! extent: each weight/bias occurrence inserts at most one shape. After the builder
//! returns, actual `shapes.len()` gives the exact extent instead of that bound.
//! These are requested backing bytes, not allocator rounding/physical bytes or
//! guarantees about std Vec reservation. Original reserve/extend checks stay put.
//! Ordered slots contain moved String/Vec headers, not new nested name/dimension
//! backing. Snapshot reservation has zero initialized Snapshot elements: no file,
//! backing handle or element payload is acquired by this scalar term.
//!
//! Downstream overlap is R+D+P+max(T,S): retained downstream registries, including
//! requests/gamma keys (R), moved nested shape backing (D), ordered slots (P),
//! and either residual shapes-tree backing (T) during
//! extend or empty snapshot slots (S) after extend consumes shapes. `known` is
//! already gone. R's heap-only bound below leaves its headers and construction
//! transients unresolved; the separate D/T bounds below do not close a total peak.
//!
//! Requests+gamma retained heap: `records * max(request_node, set_node) + names`.
//! Request keys come only from Linear weight/bias occurrences reached by rotary
//! projection; gamma keys only from RmsNorm weight occurrences. Those occurrence
//! classes are disjoint even if key strings alias. Retained unique keys can each
//! be assigned a distinct occurrence within their class, so their combined count
//! and cloned live bytes fit the existing paid records/names census. The request
//! value is an inline triple, not a retained Vec. No map/set headers included.
//!
//! Gamma now uses ordered explicit next/insert, not FromIterator's Vec/sort/bulk
//! path. Each String/SetValZST node fits the shared String insertion-tree hull
//! (11 key slots, zero-sized values, 12 edges and bookkeeping within 16 slots
//! plus 128 bytes). Empty traversal returns BTreeSet::new, no retained root.
//! Reviewed sources: https://github.com/rust-lang/rust/tree/1.85.1/library/alloc/src/collections/btree
//!
//! Test-only one-candidate extension: retained heap + names. At either request
//! `result.insert(key.to_owned(), geometry)` or gamma `keys.insert(key.to_owned())`,
//! one incoming owned String can overlap an incumbent with the same key. Each
//! borrowed key comes from one paid weight/bias occurrence, so its length is at
//! most `names`. The clone has no source spare capacity. Rotary traversal can
//! revisit the SAME Linear occurrence arbitrarily: `records` bounds retained
//! unique keys, NOT attempts. A request candidate is consumed (retained or dropped)
//! by insert before the next loop iteration; requests returns before gamma starts.
//! Gamma likewise consumes its candidate before next(). These two candidates
//! never coexist. Charging one additional `names` covers either, not both.
//!
//! Retained unique-key counts and occurrence-based node allowance are distinct:
//! the shared full-node/split hull is charged ONCE per paid record, not once per
//! attempt or again for the candidate. Only candidate String backing is added;
//! its inline header is excluded. No compound constructor peak is supplied:
//! other owners/transients remain unresolved. This logical byte hull excludes
//! allocator footprint and insertion/cleanup work. It is separate
//! from funded_reverse_quote's resolver scratch and requests_envelope's metadata/
//! geometry envelope, not a replacement for either or a new live-admission sum.
//!
//! Shapes-stage terms use the SAME paid records/names census pinned below.
//! Each reached weight/bias occurrence constructs at most one rank-1/2 Vec.
//! Across retained values, an incoming duplicate and an evicted/rejected value,
//! within each allocation kind (name or dimensions), live allocations belong to
//! distinct occurrences; one occurrence may own both kinds. Summing ALL
//! occurrences once per kind bounds overlapping nested backing too.
//! Weight conflict rejects its candidate
//! Vec BEFORE cloning its name; bias replacement may overlap old/new dimensions
//! and incoming name. Retained old keys and incoming duplicate keys belong to
//! separate occurrences. Unsupported operators construct no candidate Vec.
//! `names` includes operation IDs: safe slack, not another source-name owner.
//!
//! Tree heap counts full (String, Vec<usize>) slots, including INLINE String/Vec
//! headers; nested bytes count ONLY copied name bytes and requested dimensions,
//! not those headers again. Tree header is returned separately and belongs once
//! to the builder's local map, never to each node or ordered element. Candidate
//! inline headers, known-map overlap, error Strings and other construction
//! transients are excluded: these terms are not a complete shape-stage peak.
//! Vec literals request exactly their rank; this uses exact_buffer's checked
//! two-element layout as a requested-byte bound, not a claim that std Vec uses
//! ExactBuffer, nor an allocator-footprint or work quote. The aggregate is a sum
//! of separate small allocations, not one isize-limited contiguous allocation.
use super::{source_registry, Error};
use std::{collections::BTreeMap, mem::size_of};

pub(super) fn ordered_backing_bytes(shape_count: usize) -> Result<usize, Error> {
    pllm_core::exact_buffer::layout_bytes::<(String, Vec<usize>)>(shape_count)
        .map_err(|_| Error::Bounds)
}

pub(super) fn snapshot_backing_bytes(shape_count: usize) -> Result<usize, Error> {
    pllm_core::exact_buffer::layout_bytes::<super::Snapshot>(shape_count)
        .map_err(|_| Error::Bounds)
}

pub(super) fn requests_gamma_retained_heap_bytes(records: usize, names: usize) -> Result<usize, Error> {
    let request = source_registry::tree_entry_bytes::<(String, (usize, usize, usize))>()?;
    let gamma = source_registry::tree_entry_bytes::<String>()?;
    records.checked_mul(request.max(gamma))
        .and_then(|bytes| bytes.checked_add(names)).ok_or(Error::Bounds)
}

/// Detached, test-only retained heap plus either insertion's one owned key.
#[cfg(test)]
fn requests_gamma_one_candidate_heap_bytes(records: usize, names: usize) -> Result<usize, Error> {
    requests_gamma_retained_heap_bytes(records, names)?
        .checked_add(names).ok_or(Error::Bounds)
}

pub(super) const fn shapes_tree_header_bytes() -> usize {
    size_of::<BTreeMap<String, Vec<usize>>>()
}

/// Empty map has no heap node. Shared insertion hull includes split overlap.
pub(super) fn shapes_tree_heap_bytes(records: usize) -> Result<usize, Error> {
    records.checked_mul(source_registry::tree_entry_bytes::<(String, Vec<usize>)>()?)
        .ok_or(Error::Bounds)
}

/// Occurrence-wide name/dimension backing, including replacement/refusal prefix.
pub(super) fn shapes_nested_backing_bytes(records: usize, names: usize) -> Result<usize, Error> {
    let rank_two = pllm_core::exact_buffer::layout_bytes::<usize>(2)
        .map_err(|_| Error::Bounds)?;
    records.checked_mul(rank_two).and_then(|bytes| bytes.checked_add(names))
        .ok_or(Error::Bounds)
}

// Keep the paid-census call shape; borrowed keys own none of its name backing.
pub(super) fn known_retained_bytes(n: usize, _names: usize) -> Result<usize, Error> {
    let nodes = n.checked_mul(source_registry::tree_entry_bytes::<(&str, usize)>()?)
        .ok_or(Error::Bounds)?;
    size_of::<BTreeMap<&str, usize>>().checked_add(nodes).ok_or(Error::Bounds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{program, WeightMode};

    // Incremental requested-backing witness, AFTER the existing paid census,
    // for the same immutable plan. No plan walk here. K excludes the known-map
    // inline header; T includes node slots, D only nested name/dimension backing.
    // R is retained requests+gamma, C is R plus ONE serial candidate (inclusive,
    // never R+C). P/S use records, not a guessed actual unique shape count.
    //
    // Q is the existing same-config funded reverse peak, used ONCE during
    // requests. It includes modeled typed controls/headers as well as scratch
    // backing; it is intentionally conservative, NOT another heap owner. Its
    // test hooks are excluded by that quote. No production visibility is added.
    // Armed observe_real_collector handoff-test hooks (and their allocations or
    // mutations) are outside this witness, including the hook before disk tail.
    // Test/unix Snapshot instead uses RawSnapshot and EncodedSnapshot enums, so
    // S must use this compilation's actual layout; no production substitution.
    //
    // Shape refusal can create one builder error String while known/shapes
    // are live. The maps drop before allocation consumes the String.
    // Requests returns (dropping resolver scratch)
    // before envelope and gamma. Envelope add/mul's 35-byte String is consumed
    // by allocation. Gamma candidates are serial with request candidates.
    // ordered.extend moves nested backing: D survives ONCE while T drains;
    // shapes is consumed before S is requested. S has no initialized snapshots.
    // Disk-tail payload mapper (<=36) and lazy disk overflow (35) are alternative
    // exits while the completed collection remains live, hence max, not sum.
    //
    // Collect failure is a SEPARATE scope: builder locals/temporary Strings
    // have retired before the outer compact_norm_error copy (<=36). We do not
    // assert which constructor allocations collect itself retains on failure.
    // Pre-census begin/randomness/output checks, census errors/layout wrappers,
    // and root/directory acquisition are outside this witness. No absolute
    // heap/allocator/root/header/stack/caller-lifetime/work/fit claim follows;
    // Q's inherited typed extent is not a claim about physical stack bytes.
    // No admission, debit or cap integration.
    #[derive(Clone, Copy, Debug)]
    struct ConstructorBackingTerms {
        k: usize,
        t: usize,
        d: usize,
        q: usize,
        r: usize,
        c: usize,
        p: usize,
        s: usize,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ConstructorBackingPhase {
        ShapeRefusal,
        Requests,
        Envelope,
        Gamma,
        OrderedMove,
        Success,
        DiskRefusal,
    }

    const CONSTRUCTOR_BACKING_PHASES: [ConstructorBackingPhase; 7] = [
        ConstructorBackingPhase::ShapeRefusal,
        ConstructorBackingPhase::Requests,
        ConstructorBackingPhase::Envelope,
        ConstructorBackingPhase::Gamma,
        ConstructorBackingPhase::OrderedMove,
        ConstructorBackingPhase::Success,
        ConstructorBackingPhase::DiskRefusal,
    ];

    impl ConstructorBackingTerms {
        fn from_paid_census(n: usize, records: usize, names: usize, max_id_bytes: usize)
            -> Result<Self, Error>
        {
            let q = super::super::source_norms::funded_reverse_quote(n, max_id_bytes)?.peak_bytes;
            Ok(Self {
                k: known_retained_bytes(n, names)?
                    .checked_sub(size_of::<BTreeMap<&str, usize>>()).ok_or(Error::Bounds)?,
                t: shapes_tree_heap_bytes(records)?,
                d: shapes_nested_backing_bytes(records, names)?,
                q,
                r: requests_gamma_retained_heap_bytes(records, names)?,
                c: requests_gamma_one_candidate_heap_bytes(records, names)?,
                p: ordered_backing_bytes(records)?,
                s: snapshot_backing_bytes(records)?,
            })
        }

        fn phase(self, phase: ConstructorBackingPhase) -> Result<usize, Error> {
            use ConstructorBackingPhase::*;
            let terms = match phase {
                ShapeRefusal => [self.k, self.t, self.d, 64, 0],
                Requests => [self.t, self.d, self.q, self.c, 0],
                Envelope => [self.t, self.d, self.r, 35, 0],
                Gamma => [self.t, self.d, self.c, 0, 0],
                OrderedMove => [self.r, self.d, self.p, self.t, 0],
                Success => [self.r, self.d, self.p, self.s, 0],
                DiskRefusal => [self.r, self.d, self.p, self.s, 36usize.max(35)],
            };
            terms.into_iter().try_fold(0usize, |sum, term|
                sum.checked_add(term).ok_or(Error::Bounds))
        }

        fn peak(self) -> Result<usize, Error> {
            CONSTRUCTOR_BACKING_PHASES.into_iter().try_fold(0usize, |peak, phase|
                Ok(peak.max(self.phase(phase)?)))
        }
    }

    // Deliberately independent u128 phase equations, not the checked fold.
    fn phase_oracle(v: ConstructorBackingTerms) -> [u128; 7] {
        let ConstructorBackingTerms { k, t, d, q, r, c, p, s } = v;
        let (k, t, d, q, r, c, p, s) =
            (k as u128, t as u128, d as u128, q as u128,
             r as u128, c as u128, p as u128, s as u128);
        [k + t + d + 64, t + d + q + c, t + d + r + 35,
         t + d + c, r + d + p + t, r + d + p + s,
         r + d + p + s + 36]
    }

    #[test]
    fn incremental_constructor_each_phase_wide_arithmetic_and_checked_boundary() {
        let zero = ConstructorBackingTerms { k: 0, t: 0, d: 0, q: 0,
            r: 0, c: 0, p: 0, s: 0 };
        for v in [zero, ConstructorBackingTerms { k: 71, t: 131, d: 17,
            q: 239, r: 83, c: 102, p: 47, s: 53 }] {
            let expected = phase_oracle(v);
            for (phase, wide) in CONSTRUCTOR_BACKING_PHASES.into_iter().zip(expected) {
                assert_eq!(v.phase(phase).unwrap() as u128, wide);
            }
            assert_eq!(v.peak().unwrap() as u128, *expected.iter().max().unwrap());
        }
        // D participates exactly once in EVERY phase, so independently bring
        // each equation to usize::MAX and one past it. No array allocation.
        for (index, phase) in CONSTRUCTOR_BACKING_PHASES.into_iter().enumerate() {
            let fixed = phase_oracle(zero)[index] as usize;
            let boundary = ConstructorBackingTerms { d: usize::MAX - fixed, ..zero };
            assert_eq!(boundary.phase(phase), Ok(usize::MAX));
            let overflow = if fixed == 0 {
                ConstructorBackingTerms { t: 1, r: 1, ..boundary }
            } else {
                ConstructorBackingTerms { d: boundary.d + 1, ..boundary }
            };
            assert!(phase_oracle(overflow)[index] > usize::MAX as u128);
            assert_eq!(overflow.phase(phase), Err(Error::Bounds));
            assert_eq!(overflow.peak(), Err(Error::Bounds));
        }
    }

    #[test]
    fn incremental_constructor_representative_phase_maxima() {
        let base = ConstructorBackingTerms { k: 0, t: 0, d: 0, q: 0,
            r: 0, c: 0, p: 0, s: 0 };
        // Synthetic term vectors exercise the maximum selection independently.
        // They are not claims about which phases win for a particular plan.
        for (v, winner) in [
            (ConstructorBackingTerms { k: 10_000, ..base }, ConstructorBackingPhase::ShapeRefusal),
            (ConstructorBackingTerms { q: 10_000, ..base }, ConstructorBackingPhase::Requests),
            (ConstructorBackingTerms { t: 10_000, p: 1_000, ..base },
                ConstructorBackingPhase::OrderedMove),
            (ConstructorBackingTerms { s: 10_000, ..base }, ConstructorBackingPhase::DiskRefusal),
        ] {
            let expected = phase_oracle(v);
            assert_eq!(v.peak(), v.phase(winner));
            assert_eq!(v.peak().unwrap() as u128, *expected.iter().max().unwrap());
        }
    }

    #[test]
    fn incremental_constructor_paid_fixture_terms_and_actual_array_boundaries() {
        let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
        let plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
        let (n, names) = census(&plan);
        let records = plan.prefill.operations.iter().map(|op|
            ["weight", "bias"].into_iter().filter(|attribute|
                op.attributes.get(*attribute).and_then(|v| v.as_str()).is_some()).count()
        ).sum::<usize>();
        let max_id_bytes = plan.prefill.operations.iter().map(|op| op.id.len()).max().unwrap_or(0);
        assert_eq!((n, records, names), (678, 291, 23_404));
        let v = ConstructorBackingTerms::from_paid_census(n, records, names, max_id_bytes).unwrap();
        assert_eq!(v.k as u128, n as u128 * node_oracle::<(&str, usize)>());
        assert_eq!(v.t as u128, records as u128 * node_oracle::<(String, Vec<usize>)>());
        assert_eq!(v.d as u128, records as u128 * 2 * size_of::<usize>() as u128 + names as u128);
        let r = records as u128 * node_oracle::<(String, (usize, usize, usize))>()
            .max(node_oracle::<String>()) + names as u128;
        assert_eq!(v.r as u128, r);
        assert_eq!(v.c as u128, r + names as u128);
        assert_eq!(v.p as u128, records as u128 * size_of::<(String, Vec<usize>)>() as u128);
        assert_eq!(v.s as u128, records as u128 * size_of::<super::super::Snapshot>() as u128);
        // Q is intentionally opaque: existing resolver quote owns its arithmetic
        // and test-hook exclusions. No duplicate formula or scratch add here.
        for (phase, wide) in CONSTRUCTOR_BACKING_PHASES.into_iter().zip(phase_oracle(v)) {
            assert_eq!(v.phase(phase).unwrap() as u128, wide);
        }
        assert_eq!(v.peak().unwrap() as u128, *phase_oracle(v).iter().max().unwrap());
        assert_eq!(v.phase(ConstructorBackingPhase::DiskRefusal).unwrap()
            - v.phase(ConstructorBackingPhase::Success).unwrap(), 36);
        check_array::<(String, Vec<usize>)>(ordered_backing_bytes);
        check_array::<super::super::Snapshot>(snapshot_backing_bytes);
        // Separate array checks above prove each actual isize/layout boundary.
        // The composed witness below may reject earlier (e.g. tree overflow);
        // its refusal alone is not evidence that array validation was reached.
        for size in [size_of::<(String, Vec<usize>)>(), size_of::<super::super::Snapshot>()] {
            let records = isize::MAX as usize / size + 1;
            assert!(matches!(ConstructorBackingTerms::from_paid_census(0, records, 0, 0),
                Err(Error::Bounds)));
        }
        for args in [(usize::MAX, 0, 0, 0), (0, usize::MAX, 0, 0),
            (0, 0, usize::MAX, 0), (1, 0, 0, usize::MAX)] {
            assert!(matches!(ConstructorBackingTerms::from_paid_census(
                args.0, args.1, args.2, args.3), Err(Error::Bounds)));
        }
    }

    #[test]
    fn incremental_constructor_literal_owners_and_scope_pins() {
        let program = include_str!("../program.rs");
        let builder = program.split_once("pub(super) fn source_shapes_from_plan(").unwrap().1
            .split_once("pub(super) struct ValidatedSourceDescriptors").unwrap().0;
        // Raw bytes, not tokens(): whitespace inside each literal matters.
        let errors = [
            ("missing complete head", 21),
            ("source-FP32 operators have no replicated decoder source contract", 64),
            ("missing linear input", 20),
            ("unsupported replicated source operator", 38),
            ("conflicting replicated source shape", 35),
            ("replicated source payload limit", 31),
        ];
        for (literal, len) in errors {
            assert_eq!(literal.len(), len);
            assert_eq!(builder.matches(&format!("\"{literal}\"")).count(), 1);
        }
        let literals: Vec<_> = builder.split('"').enumerate()
            .filter_map(|(i, s)| (i % 2 == 1).then_some(s)).collect();
        assert_eq!(literals.iter().map(|s| s.len()).max(), Some(64));
        assert_eq!(literals.into_iter().filter(|s| !["weight", "bias"].contains(s))
            .collect::<Vec<_>>(), errors.map(|(s, _)| s));
        let builder = tokens(builder);
        assert!(builder.contains("letmutknown=const{BTreeMap::<&str,usize>::new()};"));
        assert!(builder.ends_with("Ok((shapes,vocabulary))}"));
        assert!(!builder.contains("Ok((shapes,known"));

        let publisher = include_str!("compact_publisher.rs");
        for name in ["add", "mul"] {
            let arithmetic = publisher.split_once(&format!("fn {name}(")).unwrap().1
                .split_once("\n}").unwrap().0;
            assert!(arithmetic.contains(r#".ok_or_else(|| "compact publisher capacity overflow".into())"#));
        }
        assert_eq!("compact publisher capacity overflow".len(), 35);
        assert!(tokens(publisher).contains("fnallocation(_:implstd::fmt::Display)->Error{Error::Bounds}"));
        let build = publisher.split_once("macro_rules! compact_build_body {").unwrap().1
            .split_once("fn seeded_build_factory(").unwrap().0;
        let mut cursor = 0;
        for site in [
            "program::source_shapes_from_plan($original.plan(), WeightMode::Public)",
            ".map_err(allocation)?;",
            "let requests = source_norms::requests_funded(&$original.plan().prefill)?;",
            "let envelope = source_norms::requests_envelope(&requests)?;",
            "if envelope.total_bytes",
            "let gamma_keys = gamma_keys_from_operations(&$original.plan().prefill.operations)?;",
            "ordered.try_reserve_exact(shapes.len()).map_err(allocation)?;",
            "ordered.extend(shapes);",
            "snapshots.try_reserve_exact(ordered.len()).map_err(allocation)?;",
            "Ok(Collection {",
        ] {
            cursor += build[cursor..].find(site).unwrap() + site.len();
        }
        assert!(build.contains("shapes: ordered, requests, gamma_keys, snapshots,"));
        assert!(!build.contains("snapshots.push"));
        let ordinary = publisher.split_once("fn construct(").unwrap().1
            .split_once("pub(super) fn retained(").unwrap().0;
        assert!(tokens(ordinary).contains(&tokens(r#"
            #[cfg(test)]
            tests::structural_puma_seam::before_manifest_reservation_collect(&header, manifest_bytes);
            #[cfg(test)]
            let (constructor_manifest_bytes, constructor_initial_collection_bytes) =
                dense_constructor_operand_tests::operands(
                    &header, records, width, norm_bytes, manifest_bytes, collection_bytes,
                    initial_collection_bytes, visits, initial_visits, (count, max_id_bytes))?;
            let owner = header
                .collect({
                    #[cfg(test)]
                    { tests::structural_puma_seam::manifest_reservation_operand(constructor_manifest_bytes) }
                    #[cfg(not(test))]
                    { manifest_bytes }
                }, {
                    #[cfg(test)]
                    { constructor_initial_collection_bytes }
                    #[cfg(not(test))]
                    { initial_collection_bytes }
                }, initial_visits, |original, _| {
                    #[cfg(test)]
                    dense_constructor_operand_tests::before_body();
                    compact_build_body!(original,directory,root,norm_scan,norm_bytes,names)
                })
                .map_err(compact_norm_error)?;
        "#)));
        let disk = publisher.split_once("macro_rules! compact_disk_tail {").unwrap().1
            .split_once("// Borrow only shapes;").unwrap().0;
        assert_eq!(tokens(disk), tokens(r#"
            ($owner:ident,$disk_bytes:ident,$map:ident,$overflow:expr) => {
                let $disk_bytes = checked_disk_demand(&$owner.payload().map_err($map)?.shapes)
                    .ok_or_else(|| $overflow)?;
            };
        }
        "#));
        assert!(ordinary.contains(r#"compact_disk_tail!(owner,disk_bytes,compact_norm_error,String::from("compact publisher capacity overflow"));"#));
        let mapper_source = include_str!("compact_publisher_scan.rs");
        let mapper = mapper_source.split_once("pub(super) fn compact_norm_error(").unwrap().1
            .split_once("fn compact_write_error_typed(").unwrap().0;
        let messages: Vec<_> = mapper.split('"').enumerate()
            .filter_map(|(i, s)| (i % 2 == 1).then_some(s)).collect();
        assert_eq!(messages.len(), 8);
        assert_eq!(messages.iter().map(|s| s.len()).max(), Some(36));
        assert_eq!(mapper.matches("String::from(message)").count(), 1);
        assert!(!mapper.contains("format!"));
        // Failure conversion belongs outside collect, not simultaneously with
        // the builder's shape/envelope String. No whole collect-failure sum.
        for error in [Error::Bounds, Error::Allocation, Error::Binding, Error::Role,
            Error::Phase, Error::Shape, Error::Entropy, Error::Retired] {
            assert!(super::super::compact_norm_error(error).len() <= 36);
        }
    }

    #[test]
    fn incremental_constructor_same_config_reverse_peak_and_layout_scope_pins() {
        let norms = include_str!("../source_norms.rs");
        let scratch = norms.split_once("struct ScratchBuffers {").unwrap().1
            .split_once("\n}").unwrap().0;
        assert_eq!(tokens(scratch), tokens(r#"
            links: Vec<Link>,
            memo: Vec<MemoState>,
            path: Vec<usize>,
        "#));
        // Unlike Snapshot's unix test variant, resolver backing-owner layout
        // has no cfg(test) fields. ReserveFault is a separate borrowed hook.
        assert!(norms.contains("fn new(n: usize, #[cfg(test)] mut hooks: Option<&mut ReserveFault>)"));
        let funded = norms.split_once("macro_rules! funded_requests_body {").unwrap().1
            .split_once("pub(super) fn requests_funded(").unwrap().0;
        assert!(funded.contains("let mut buffers = ScratchBuffers::new("));
        assert!(funded.contains("resolver: Resolver::new(&buffers.links, &mut buffers.memo, &mut buffers.path)"));
        let reverse = norms.split_once("pub(super) fn funded_reverse_quote(").unwrap().1
            .split_once("impl ProducerQuery for FundedQuery").unwrap().0;
        assert!(reverse.contains("size_of::<FundedQuery<'static>>()"));
        assert!(reverse.contains("let scratch_bytes = reverse_sum([size_of::<ScratchBuffers>(), backings])?;"));
        assert!(reverse.contains("scratch_bytes, size_of::<FundedQuery<'static>>()"));
        // Q uses the existing resolver quote's layout even under tests; it is
        // not silently rebuilt from a test ScratchBuffers size or an array sum.
        let this = include_str!("compact_publisher_constructor_retained.rs");
        let implementation = this.split_once("impl ConstructorBackingTerms {").unwrap().1
            .split_once("// Deliberately independent").unwrap().0;
        assert_eq!(implementation.matches("funded_reverse_quote(n, max_id_bytes)").count(), 1);
        assert!(tokens(implementation).contains(&tokens(r#"
            let q = super::super::source_norms::funded_reverse_quote(n, max_id_bytes)?.peak_bytes;
        "#)));
        assert_eq!(implementation.matches("self.q").count(), 1);
        assert!(implementation.contains("snapshot_backing_bytes(records)?"));
        assert!(!implementation.contains("ScratchBuffers"));
        let publisher = include_str!("compact_publisher.rs");
        assert!(!publisher.contains("ConstructorBackingTerms"));
        assert!(publisher.contains(r#"source_norms::funded_reverse_quote($count, $max_id_bytes)"#));
        let snapshot = publisher.split_once("struct Snapshot {").unwrap().1
            .split_once("impl EncodedSnapshot {").unwrap().0;
        assert!(snapshot.contains("#[cfg(not(all(test, unix)))]\n    encoded: PublicFile,"));
        assert!(snapshot.contains("#[cfg(all(test, unix))]\n    encoded: EncodedSnapshot,"));
        assert!(snapshot.contains("Legacy(PublicFile),"));
        assert!(snapshot.contains("Bytes(PublicByteFile),"));
        assert!(tokens(snapshot).contains(&tokens(r#"
            #[cfg(all(test, not(unix)))]
            type EncodedSnapshot = PublicFile;
            #[cfg(all(test, unix))]
            enum EncodedSnapshot {
                Legacy(PublicFile),
                Bytes(PublicByteFile),
            }
        "#)));
        assert!(tokens(publisher).contains(&tokens(r#"
            #[cfg(not(all(test, unix)))]
            type RawSnapshot = PublicFile;
            #[cfg(all(test, unix))]
            enum RawSnapshot {
                Legacy(PublicFile),
                Bytes(PublicByteFile),
            }
        "#)));
        assert!(snapshot.contains("raw: RawSnapshot,"));
        #[cfg(unix)]
        {
            // Compile-time use of the test/unix enum, not a guessed pointer hull.
            let _: Option<super::super::RawSnapshot> = None;
            let _: Option<super::super::EncodedSnapshot> = None;
            assert_eq!(snapshot_backing_bytes(1), Ok(size_of::<super::super::Snapshot>()));
        }
    }

    // Independent wide arithmetic: no production tree/array/add helper.
    fn oracle(n: usize, _names: usize) -> u128 {
        size_of::<BTreeMap<&str, usize>>() as u128
            + n as u128 * (16 * (size_of::<(&str, usize)>() as u128
                + size_of::<usize>() as u128) + 128)
    }

    #[test]
    fn known_retained_arithmetic_empty_pinned_and_overflow() {
        let header = size_of::<BTreeMap<&str, usize>>();
        assert_eq!(known_retained_bytes(0, 0), Ok(header));
        for (n, names) in [(0, 31), (1, 0), (1, 17), (2, 17), (678, 23_404)] {
            assert_eq!(known_retained_bytes(n, names).unwrap() as u128, oracle(n, names));
        }
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<&str>(), 16);
            // Rust 1.85.1 node.rs geometry, not a thin-pointer key estimate.
            // Pad parent + two u16 fields to the key/value alignment.
            let bookkeeping = (size_of::<usize>() + 2 * size_of::<u16>() + 7) / 8 * 8;
            let leaf = bookkeeping + 11 * (size_of::<&str>() + size_of::<usize>());
            let internal = leaf + 12 * size_of::<usize>();
            let hull = 16 * (size_of::<(&str, usize)>() + size_of::<usize>()) + 128;
            assert_eq!((leaf, internal, hull), (280, 376, 640));
            assert!(internal <= hull);
            assert_eq!(known_retained_bytes(678, 23_404), Ok(header + 433_920));
        }
        let node = (oracle(1, 0) - header as u128) as usize;
        let largest_n = (usize::MAX - header) / node;
        assert_eq!(known_retained_bytes(largest_n, usize::MAX),
            Ok(header + largest_n * node));
        assert_eq!(known_retained_bytes(largest_n + 1, 0), Err(Error::Bounds));
        assert_eq!(known_retained_bytes(usize::MAX / node + 1, 0), Err(Error::Bounds));
        assert_eq!(known_retained_bytes(0, usize::MAX), Ok(header));
    }

    // Independent size/alignment/isize arithmetic, no Layout or layout helper.
    fn check_array<T>(quote: fn(usize) -> Result<usize, Error>) {
        let size = size_of::<T>();
        let alignment = std::mem::align_of::<T>();
        assert!(size > 0);
        assert_eq!(size % alignment, 0);
        for n in [0usize, 1, 290, 291] {
            assert_eq!(quote(n).unwrap() as u128, n as u128 * size as u128);
        }
        let last = isize::MAX as usize / size;
        assert_eq!(quote(last), Ok(last * size));
        assert!((last as u128 + 1) * size as u128 <= usize::MAX as u128);
        assert_eq!(quote(last + 1), Err(Error::Bounds)); // isize/layout, not usize overflow.
        assert_eq!(quote(usize::MAX / size + 1), Err(Error::Bounds));
        assert_eq!(quote(usize::MAX), Err(Error::Bounds));
    }

    #[test]
    fn constructor_array_requested_backing_zero_pinned_and_type_specific_overflow() {
        check_array::<(String, Vec<usize>)>(ordered_backing_bytes);
        check_array::<super::super::Snapshot>(snapshot_backing_bytes);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<(String, Vec<usize>)>(), 48);
            assert_eq!(ordered_backing_bytes(290), Ok(13_920));
            assert_eq!(ordered_backing_bytes(291), Ok(13_968));
        }
    }

    fn node_oracle<T>() -> u128 {
        16 * (size_of::<T>() as u128 + size_of::<usize>() as u128) + 128
    }

    #[test]
    fn requests_gamma_retained_heap_arithmetic_zero_and_overflow() {
        let node = node_oracle::<(String, (usize, usize, usize))>()
            .max(node_oracle::<String>());
        for (records, names) in [(0usize, 0usize), (0, 17), (1, 0), (1, 17), (291, 23_404)] {
            assert_eq!(requests_gamma_retained_heap_bytes(records, names).unwrap() as u128,
                records as u128 * node + names as u128);
        }
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(node_oracle::<String>(), 640);
            assert_eq!(node, 1_024);
            assert_eq!(requests_gamma_retained_heap_bytes(291, 23_404), Ok(321_388));
        }
        let node = usize::try_from(node).unwrap();
        let last = usize::MAX / node;
        let remaining = usize::MAX - last * node;
        assert_eq!(requests_gamma_retained_heap_bytes(last, remaining), Ok(usize::MAX));
        assert_eq!(requests_gamma_retained_heap_bytes(last, remaining + 1), Err(Error::Bounds));
        assert_eq!(requests_gamma_retained_heap_bytes(last + 1, 0), Err(Error::Bounds));
        assert_eq!(requests_gamma_retained_heap_bytes(0, usize::MAX), Ok(usize::MAX));
        assert_eq!(requests_gamma_retained_heap_bytes(1, usize::MAX), Err(Error::Bounds));
    }

    #[test]
    fn requests_gamma_one_candidate_arithmetic_zero_and_overflow() {
        let node = node_oracle::<(String, (usize, usize, usize))>()
            .max(node_oracle::<String>());
        for (records, names) in [(0usize, 0usize), (0, 17), (1, 0), (1, 17), (291, 23_404)] {
            assert_eq!(requests_gamma_one_candidate_heap_bytes(records, names).unwrap() as u128,
                records as u128 * node + 2 * names as u128);
        }
        #[cfg(target_pointer_width = "64")]
        assert_eq!(requests_gamma_one_candidate_heap_bytes(291, 23_404), Ok(344_792));
        let node = usize::try_from(node).unwrap();
        let last = usize::MAX / node;
        let remainder = usize::MAX - last * node;
        let names = remainder / 2;
        assert_eq!(requests_gamma_one_candidate_heap_bytes(last, names),
            Ok(last * node + 2 * names));
        assert_eq!(requests_gamma_one_candidate_heap_bytes(last, names + 1), Err(Error::Bounds));
        assert_eq!(requests_gamma_one_candidate_heap_bytes(last + 1, 0), Err(Error::Bounds));
        assert_eq!(requests_gamma_one_candidate_heap_bytes(0, usize::MAX / 2),
            Ok(usize::MAX - 1));
        assert_eq!(requests_gamma_one_candidate_heap_bytes(0, usize::MAX / 2 + 1),
            Err(Error::Bounds));
        assert_eq!(requests_gamma_one_candidate_heap_bytes(0, usize::MAX), Err(Error::Bounds));
    }

    #[test]
    fn requests_gamma_duplicate_candidates_and_rotary_revisits() {
        use pllm_models::ModelOperator as Op;
        let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
        let mut plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
        let records = plan.prefill.operations.iter().map(|op|
            ["weight", "bias"].into_iter().filter(|attribute|
                op.attributes.get(*attribute).and_then(|v| v.as_str()).is_some()).count()
        ).sum::<usize>();
        let (_, names) = census(&plan);
        let requests = super::super::source_norms::requests_funded(&plan.prefill).unwrap();
        let gamma = super::super::gamma_keys_from_operations(&plan.prefill.operations).unwrap();
        let retained_names = requests.keys().chain(gamma.iter())
            .map(|key| key.capacity() as u128).sum::<u128>();
        assert!(retained_names <= names as u128);
        let retained_nodes = requests.len() as u128
            * node_oracle::<(String, (usize, usize, usize))>()
            + gamma.len() as u128 * node_oracle::<String>();
        assert!(requests.len() + gamma.len() <= records);
        assert!(retained_nodes <= records as u128
            * node_oracle::<(String, (usize, usize, usize))>().max(node_oracle::<String>()));
        // Two independent scenarios, never two live candidates. Clone duplicate
        // before insert while original key remains retained. No node measurement.
        for key in requests.keys().chain(gamma.iter()) {
            let candidate = key.as_str().to_owned();
            assert_eq!(candidate.capacity(), key.len());
            assert!(candidate.capacity() <= names);
            assert!(retained_nodes + retained_names + candidate.capacity() as u128
                <= requests_gamma_one_candidate_heap_bytes(records, names).unwrap() as u128);
        }
        let mut request_duplicates = requests.clone();
        for (key, geometry) in &requests {
            let candidate = key.as_str().to_owned();
            assert!(request_duplicates.contains_key(&candidate));
            assert_eq!(request_duplicates.insert(candidate, *geometry), Some(*geometry));
        }
        assert_eq!(request_duplicates, requests);
        let mut gamma_duplicates = gamma.clone();
        for key in &gamma {
            let candidate = key.as_str().to_owned();
            assert!(gamma_duplicates.contains(&candidate));
            assert!(!gamma_duplicates.insert(candidate));
        }
        assert_eq!(gamma_duplicates, gamma);
        // Revisit same Linear attributes more often than records: candidate
        // lifetimes remain serial; no attempt-count assumption can enter proof.
        let rotary = plan.prefill.operations.iter()
            .find(|op| op.operator == Op::RotaryEmbedding).unwrap().clone();
        assert!(["weight", "bias"].into_iter()
            .all(|attribute| rotary.attributes.get(attribute).and_then(|v| v.as_str()).is_none()));
        plan.prefill.operations.extend(std::iter::repeat(rotary).take(records + 1));
        assert_eq!(super::super::source_norms::requests_funded(&plan.prefill).unwrap(), requests);
        assert_eq!(super::super::gamma_keys_from_operations(&plan.prefill.operations).unwrap(), gamma);
        // Original census already bounds these unchanged keys and each candidate;
        // a fresh paid census could only add operation-ID slack.
    }

    #[test]
    fn shapes_backing_separate_header_heap_nested_zero_pinned_and_overflow() {
        let node = node_oracle::<(String, Vec<usize>)>();
        let dimensions = 2 * size_of::<usize>() as u128;
        assert_eq!(shapes_tree_header_bytes(), size_of::<BTreeMap<String, Vec<usize>>>());
        for (records, names) in [(0usize, 0usize), (0, 17), (1, 0), (1, 17), (291, 23_404)] {
            assert_eq!(shapes_tree_heap_bytes(records).unwrap() as u128,
                records as u128 * node);
            assert_eq!(shapes_nested_backing_bytes(records, names).unwrap() as u128,
                records as u128 * dimensions + names as u128);
        }
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(node, 1_024);
            assert_eq!(shapes_tree_heap_bytes(291), Ok(297_984));
            assert_eq!(shapes_nested_backing_bytes(291, 23_404), Ok(28_060));
        }
        let node = usize::try_from(node).unwrap();
        let last = usize::MAX / node;
        assert_eq!(shapes_tree_heap_bytes(last), Ok(last * node));
        assert_eq!(shapes_tree_heap_bytes(last + 1), Err(Error::Bounds));
        let dimensions = usize::try_from(dimensions).unwrap();
        let last = usize::MAX / dimensions;
        let remainder = usize::MAX - last * dimensions;
        assert_eq!(shapes_nested_backing_bytes(last, remainder), Ok(usize::MAX));
        assert_eq!(shapes_nested_backing_bytes(last, remainder + 1), Err(Error::Bounds));
        assert_eq!(shapes_nested_backing_bytes(last + 1, 0), Err(Error::Bounds));
        assert_eq!(shapes_nested_backing_bytes(0, usize::MAX), Ok(usize::MAX));
        assert_eq!(shapes_nested_backing_bytes(1, usize::MAX), Err(Error::Bounds));
    }

    #[test]
    fn shapes_backing_real_builder_duplicate_and_rejected_candidate() {
        use pllm_models::ModelOperator as Op;
        let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
        let mut plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
        let records = |plan: &pllm_models::DecoderPlan| plan.prefill.operations.iter().map(|op|
            ["weight", "bias"].into_iter().filter(|attribute|
                op.attributes.get(*attribute).and_then(|v| v.as_str()).is_some()).count()
        ).sum::<usize>();
        let bound_records = records(&plan);
        let (_, names) = census(&plan);
        assert_eq!((bound_records, names), (291, 23_404));
        let (shapes, vocabulary) = program::source_shapes_from_plan(&plan, WeightMode::Public).unwrap();
        assert_eq!(shapes.len(), 290);
        let nested: usize = shapes.iter().map(|(key, shape)| {
            assert_eq!(key.capacity(), key.len());
            assert!((1..=2).contains(&shape.len()));
            assert_eq!(shape.capacity(), shape.len());
            key.capacity() + shape.capacity() * size_of::<usize>()
        }).sum();
        assert!(nested <= shapes_nested_backing_bytes(bound_records, names).unwrap());
        assert!(shapes.len() as u128 * node_oracle::<(String, Vec<usize>)>()
            <= shapes_tree_heap_bytes(bound_records).unwrap() as u128);

        // Real builder: same-name/same-shape replacement retains original map;
        // changing candidate width refuses before name.into(), while old map
        // and newly allocated rank-one dimensions overlap.
        let duplicate = plan.prefill.operations.iter().find(|op| op.operator == Op::RmsNorm)
            .unwrap().clone();
        plan.prefill.operations.push(duplicate);
        assert_eq!(records(&plan), bound_records + 1);
        assert_eq!(program::source_shapes_from_plan(&plan, WeightMode::Public),
            Ok((shapes, vocabulary)));
        let (_, duplicate_names) = census(&plan);
        assert!(duplicate_names > names);
        assert!(shapes_nested_backing_bytes(records(&plan), duplicate_names).unwrap()
            >= nested + size_of::<usize>());
        *plan.prefill.operations.last_mut().unwrap().output_shape.last_mut().unwrap() += 1;
        assert_eq!(program::source_shapes_from_plan(&plan, WeightMode::Public),
            Err("conflicting replicated source shape".into()));
        // Rank-two allowance also reserves rejected rank-one candidate backing.
        assert!(shapes_nested_backing_bytes(records(&plan), duplicate_names).unwrap()
            >= nested + size_of::<usize>());
    }

    #[test]
    fn requests_gamma_retained_fixture_disjoint_occurrences_and_explicit_keys() {
        use pllm_models::ModelOperator as Op;
        use std::collections::BTreeSet;
        let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
        let plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
        let (_, names) = census(&plan);
        let mut records = 0;
        let mut linear = BTreeMap::<&str, (usize, &str)>::new();
        let mut rms = BTreeMap::<&str, (usize, &str)>::new();
        for (index, op) in plan.prefill.operations.iter().enumerate() {
            for attribute in ["weight", "bias"] {
                if let Some(key) = op.attributes.get(attribute).and_then(|v| v.as_str()) {
                    records += 1;
                    if op.operator == Op::Linear {
                        linear.entry(key).or_insert((index, attribute));
                    } else if op.operator == Op::RmsNorm && attribute == "weight" {
                        rms.entry(key).or_insert((index, attribute));
                    }
                }
            }
        }
        let requests = super::super::source_norms::requests_funded(&plan.prefill).unwrap();
        let gamma = super::super::gamma_keys_from_operations(&plan.prefill.operations).unwrap();
        assert_eq!(gamma, old_gamma_bulk_oracle(&plan.prefill.operations).unwrap());
        assert_eq!((records, names), (291, 23_404));
        assert_eq!((requests.len(), gamma.len()), (96, 49));
        let request_occurrences: BTreeSet<_> = requests.keys()
            .map(|key| *linear.get(key.as_str()).unwrap()).collect();
        let gamma_occurrences: BTreeSet<_> = gamma.iter()
            .map(|key| *rms.get(key.as_str()).unwrap()).collect();
        assert_eq!(request_occurrences.len(), requests.len());
        assert_eq!(gamma_occurrences.len(), gamma.len());
        assert!(request_occurrences.is_disjoint(&gamma_occurrences));
        assert!(requests.len() + gamma.len() <= records);
        let key_bytes = requests.keys().chain(gamma.iter()).map(|key| {
            assert_eq!(key.capacity(), key.len());
            key.capacity() as u128
        }).sum::<u128>();
        assert!(key_bytes <= names as u128);
        let retained_oracle = requests.len() as u128
            * node_oracle::<(String, (usize, usize, usize))>()
            + gamma.len() as u128 * node_oracle::<String>() + key_bytes;
        assert!(retained_oracle <= requests_gamma_retained_heap_bytes(records, names).unwrap() as u128);
        // Compare direct insertion with independent old bulk oracle, including
        // duplicates and node boundaries. No allocator/work observation claim.
        let rms_op = plan.prefill.operations.iter().find(|op| op.operator == Op::RmsNorm).unwrap();
        for n in [0usize, 1, 11, 12, 144] {
            let operations: Vec<_> = (0..n).flat_map(|i| {
                let mut op = rms_op.clone();
                op.attributes = serde_json::json!({"weight": format!("gamma-{i}")});
                [op.clone(), op]
            }).collect();
            let set = super::super::gamma_keys_from_operations(&operations).unwrap();
            assert_eq!(set.len(), n);
            assert_eq!(set, old_gamma_bulk_oracle(&operations).unwrap());
        }
    }

    fn old_gamma_bulk_oracle(operations: &[pllm_models::ModelOperation])
        -> Result<std::collections::BTreeSet<String>, Error>
    {
        operations.iter()
            .filter(|op| op.operator == pllm_models::ModelOperator::RmsNorm)
            .map(|op| op.attributes["weight"].as_str().ok_or(Error::Binding).map(str::to_owned))
            .collect::<Result<_, _>>()
    }

    #[test]
    fn gamma_explicit_malformed_rms_non_rms_skip_and_prefix_refusal() {
        use pllm_models::ModelOperator as Op;
        let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
        let plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
        let rms = plan.prefill.operations.iter().find(|op| op.operator == Op::RmsNorm).unwrap();
        let mut skip = rms.clone();
        skip.operator = Op::Linear;
        skip.attributes = serde_json::Value::Null;
        assert!(super::super::gamma_keys_from_operations(&[skip.clone()]).unwrap().is_empty());
        for attributes in [serde_json::Value::Null, serde_json::json!({}),
            serde_json::json!({"weight": 7})] {
            let mut malformed = rms.clone();
            malformed.attributes = attributes;
            // Independent old path returns same refusal for every reached prefix.
            // The source pin below proves `?` precedes insertion/next suffix;
            // no extra traversal hook or cleanup policy is introduced.
            let operations = [skip.clone(), rms.clone(), malformed, rms.clone()];
            for end in 0..=operations.len() {
                assert_eq!(super::super::gamma_keys_from_operations(&operations[..end]),
                    old_gamma_bulk_oracle(&operations[..end]));
            }
            assert_eq!(super::super::gamma_keys_from_operations(&operations), Err(Error::Binding));
        }
    }

    fn census(plan: &pllm_models::DecoderPlan) -> (usize, usize) {
        let mut names = 0;
        for op in &plan.prefill.operations {
            names += op.id.len();
            for attribute in ["weight", "bias"] {
                if let Some(name) = op.attributes.get(attribute).and_then(|v| v.as_str()) {
                    names += name.len();
                }
            }
        }
        (plan.prefill.operations.len(), names)
    }

    #[test]
    fn known_retained_real_builder_pinned_names_empty_duplicates_and_spare_strings() {
        let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
        let mut plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
        let (n, names) = census(&plan);
        assert_eq!((n, names), (678, 23_404));
        assert_eq!(known_retained_bytes(n, names).unwrap() as u128, oracle(n, names));
        let expected = program::source_shapes_from_plan(&plan, WeightMode::Public).unwrap();
        let records = plan.prefill.operations.iter().map(|op|
            ["weight", "bias"].into_iter().filter(|attribute|
                op.attributes.get(*attribute).and_then(|v| v.as_str()).is_some()).count()
        ).sum::<usize>();
        assert_eq!((expected.0.len(), records), (290, 291));
        for (quote, slot_size) in [
            (ordered_backing_bytes as fn(usize) -> Result<usize, Error>,
                size_of::<(String, Vec<usize>)>()),
            (snapshot_backing_bytes as fn(usize) -> Result<usize, Error>,
                size_of::<super::super::Snapshot>()),
        ] {
            assert_eq!(quote(expected.0.len()).unwrap() as u128, 290 * slot_size as u128);
            assert_eq!(quote(records).unwrap() as u128, 291 * slot_size as u128);
            assert!(quote(expected.0.len()).unwrap() < quote(records).unwrap());
        }

        // Duplicate the last operation: no new missing producer/input, same
        // shapes and vocabulary, but one extra occurrence in the scalar bound.
        let duplicate = plan.prefill.operations.last().unwrap().clone();
        plan.prefill.operations.push(duplicate);
        for op in &mut plan.prefill.operations {
            op.id.reserve(1_024);
            assert!(op.id.capacity() > op.id.len());
            for attribute in ["weight", "bias"] {
                if let Some(serde_json::Value::String(name)) = op.attributes.get_mut(attribute) {
                    name.reserve(1_024);
                    assert!(name.capacity() > name.len());
                    assert_eq!(name.clone().capacity(), name.len());
                    assert_eq!(String::from(name.as_str()).capacity(), name.len());
                }
            }
        }
        let (duplicate_n, duplicate_names) = census(&plan);
        assert_eq!(duplicate_n, n + 1);
        assert!(duplicate_names > names);
        let observed = program::source_shapes_from_plan(&plan, WeightMode::Public).unwrap();
        assert_eq!(observed, expected);
        for (key, _) in &observed.0 { assert_eq!(key.capacity(), key.len()); }
        // Capacity observations only. No existing compiler allocation-measurement
        // harness: do not install a global allocator or claim measured node bytes.
        let mut known = BTreeMap::<&str, usize>::new();
        for op in &plan.prefill.operations {
            known.insert(op.id.as_str(), *op.output_shape.last().unwrap() as usize);
        }
        assert_eq!(known.len(), n);
        for key in known.keys() {
            let first = plan.prefill.operations.iter().find(|op| op.id == *key).unwrap();
            assert!(std::ptr::eq(*key, first.id.as_str()));
        }
        assert_eq!(known_retained_bytes(duplicate_n, duplicate_names).unwrap() as u128,
            oracle(duplicate_n, duplicate_names));

        // Real returned shapes, not the modeled map: repeated self-inputs read
        // distinct predecessor widths before publishing their own width.
        let operation = |id: &str, operator, width, input: Option<&str>, attributes| {
            pllm_models::ModelOperation {
                id: id.into(), operator, layer: None, state_kind: None,
                inputs: input.into_iter().map(str::to_owned).collect(),
                output_shape: vec![1, width], attributes,
            }
        };
        use pllm_models::ModelOperator as Op;
        plan.prefill.operations = vec![
            operation("same", Op::TokenLookup, 3, None, serde_json::Value::Null),
            operation("same", Op::Linear, 7, Some("same"),
                serde_json::json!({"weight": "first", "bias": "first-bias"})),
            operation("same", Op::Linear, 11, Some("same"),
                serde_json::json!({"weight": "second"})),
            operation("head", Op::OutputHead, 13, Some("same"),
                serde_json::json!({"weight": "head"})),
        ];
        let expected = BTreeMap::from([
            ("first".into(), vec![7, 3]),
            ("first-bias".into(), vec![7]),
            ("second".into(), vec![11, 7]),
            ("head".into(), vec![13, 11]),
        ]);
        for weights in [WeightMode::Public, WeightMode::Private] {
            assert_eq!(program::source_shapes_from_plan(&plan, weights),
                Ok((expected.clone(), 13)));
        }
        plan.prefill.operations.remove(0);
        assert_eq!(program::source_shapes_from_plan(&plan, WeightMode::Public),
            Err("missing linear input".into()));

        plan.prefill.operations.clear();
        assert_eq!(census(&plan), (0, 0));
        assert_eq!(program::source_shapes_from_plan(&plan, WeightMode::Public),
            Err("missing complete head".into()));
        // Header-only scalar result is not authorization to build an empty plan.
        assert_eq!(known_retained_bytes(0, 0), Ok(size_of::<BTreeMap<&str, usize>>()));
    }

    fn tokens(text: &str) -> String {
        text.lines().map(|line| line.split("//").next().unwrap()).collect::<String>()
            .chars().filter(|c| !c.is_whitespace()).collect()
    }

    #[test]
    fn requests_gamma_pins_emitter_projection_funded_ownership_and_explicit_insert_route() {
        let norms = include_str!("../source_norms.rs");
        let (scan, wrapper) = norms.split_once("macro_rules! request_scan {").unwrap().1
            .split_once("fn requests_with(").unwrap();
        assert_eq!(tokens(scan), tokens(r#"
            ($graph:ident, $query:ident, $key:ident, $geometry:ident, $emit:block) => {
                for rotary in $graph.operations.iter()
                    .filter(|op| op.operator == Op::RotaryEmbedding) {
                    if rotary.output_shape.len() != 4 { return Err(Error::Shape); }
                    let width = usize::try_from(rotary.output_shape[3]).map_err(|_| Error::Bounds)?;
                    let source = rotary.inputs.first().ok_or(Error::Binding)?.as_str();
                    let op = &$graph.operations[$query.projection(source)?];
                    let key = op.attributes.get("weight").and_then(|v| v.as_str())
                        .ok_or(Error::Binding)?;
                    let input = &$graph.operations[$query.lookup(
                        op.inputs.first().ok_or(Error::Binding)?.as_str(),
                    )?];
                    let rows = usize::try_from(*op.output_shape.last().ok_or(Error::Shape)?)
                        .map_err(|_| Error::Bounds)?;
                    let columns = usize::try_from(*input.output_shape.last().ok_or(Error::Shape)?)
                        .map_err(|_| Error::Bounds)?;
                    if rows % width.max(1) != 0 { return Err(Error::Shape); }
                    BlockScan::payload_bytes(rows, columns, width)?;
                    for ($key, $geometry) in std::iter::once((key, (rows, columns, width))).chain(
                        op.attributes.get("bias").and_then(|v| v.as_str())
                            .map(|key| (key, (rows, 1, width))),
                    ) {
                        $emit
                    }
                }
            };
        }
        "#));
        let wrapper = wrapper.split_once("struct SearchCtl").unwrap().0;
        assert_eq!(tokens(wrapper), tokens(r#"
            graph: &DecoderGraph,
            query: &mut impl ProducerQuery,
        ) -> Result<BTreeMap<String, (usize, usize, usize)>, Error> {
            let mut result = BTreeMap::new();
            request_scan!(graph, query, key, geometry, {
                #[cfg(test)]
                let previous_len = result.len();
                if result.insert(key.to_owned(), geometry).is_some_and(|old| old != geometry) {
                    return Err(Error::Binding);
                }
                #[cfg(test)]
                if result.len() != previous_len {
                    let retained = result.get_key_value(key).expect("successful request insertion").0;
                    query.inserted(retained.capacity(), geometry);
                }
            });
            Ok(result)
        }
        "#));
        let classification = norms.split_once("fn build_links(&mut self, operations: &[ModelOperation])")
            .unwrap().1.split_once("match op.operator {").unwrap().1
            .split_once("self.links[control.cursor]").unwrap().0;
        assert_eq!(tokens(classification), tokens(r#"
            Op::Linear => control.link = Link::Terminal,
            Op::Reshape | Op::RmsNorm => {
                if let Some(input) = op.inputs.first() {
                    control.target = reverse_lookup(operations, input.as_str());
                    if let Some(target) = control.target { control.link = Link::Next(target); }
                }
            }
            _ => {}
        }
        "#));
        let funded = norms.split_once("macro_rules! funded_requests_body {").unwrap().1
            .split_once("pub(super) fn requests_funded(").unwrap();
        assert_eq!(tokens(funded.0), tokens(r#"
            ($graph:ident, $query:pat, $finish:expr) => {{
                let mut buffers = ScratchBuffers::new($graph.operations.len(), #[cfg(test)] None)?;
                buffers.build_links(&$graph.operations);
                let $query = FundedQuery {
                    operations: &$graph.operations,
                    resolver: Resolver::new(&buffers.links, &mut buffers.memo, &mut buffers.path)
                        .map_err(|_| Error::Bounds)?,
                };
                $finish
            }};
        }
        "#));
        assert!(tokens(funded.1).starts_with(&tokens(r#"
            graph: &DecoderGraph,
        ) -> Result<BTreeMap<String, (usize, usize, usize)>, Error> {
            funded_requests_body!(graph, mut query, requests_with(graph, &mut query))
        }
        "#)));
        let publisher = include_str!("compact_publisher.rs");
        let gamma = publisher.split_once("let gamma_keys =").unwrap().1
            .split_once("let mut ordered =").unwrap().0;
        assert_eq!(tokens(gamma), tokens(r#"
            gamma_keys_from_operations(&$original.plan().prefill.operations)?;
        "#));
        // Pin the complete shared statement expansion and its adjacent typed
        // production function. No closure, second pass, or moved iterator scope.
        let scan = publisher.split_once("macro_rules! gamma_scan {").unwrap().1
            .split_once("fn gamma_keys_from_operations(").unwrap();
        assert_eq!(tokens(scan.0), tokens(r#"
            ($source:ident, $operations:ident, $op:ident, $key:ident, $emit:block) => {
                let mut $operations = $source.iter();
                while let Some($op) = $operations.next() {
                    if $op.operator != pllm_models::ModelOperator::RmsNorm {
                        continue;
                    }
                    let $key = $op.attributes["weight"].as_str().ok_or(Error::Binding)?;
                    $emit
                }
            };
        }
        "#));
        let helper = scan.1
            .split_once("// Shared lexical collection constructor.").unwrap().0;
        assert_eq!(tokens(helper), tokens(r#"
            operations: &[pllm_models::ModelOperation])
                -> Result<std::collections::BTreeSet<String>, Error>
            {
                let mut keys = std::collections::BTreeSet::new();
                gamma_scan!(operations, operations, op, key, {
                    keys.insert(key.to_owned());
                });
                Ok(keys)
            }
        "#));
        assert!(tokens(publisher).contains("gamma_keys:std::collections::BTreeSet<String>,"));
        assert!(tokens(publisher).contains("requests:BTreeMap<String,(usize,usize,usize)>,"));
        assert!(!publisher.contains("requests_gamma_retained_heap_bytes("));
        assert!(!publisher.contains("requests_gamma_one_candidate_heap_bytes("));
        // Full emitter/helper pins above keep to_owned() inside a synchronous
        // consuming insert: no saved candidate, batch, or next-iteration overlap.
        // Caller pin keeps requests completed and retained when gamma begins.
        let build = publisher.split_once("macro_rules! compact_build_body {").unwrap().1;
        let lifetimes = build.split_once("let requests =").unwrap().1
            .split_once("let mut ordered =").unwrap().0;
        assert_eq!(tokens(lifetimes), tokens(r#"
            source_norms::requests_funded(&$original.plan().prefill)?;
            let envelope = source_norms::requests_envelope(&requests)?;
            if envelope.total_bytes
                > mul(4, add($norm_scan, add($norm_bytes, $names).map_err(allocation)?)
                    .map_err(allocation)?,).map_err(allocation)?
            { return Err(Error::Bounds); }
            let gamma_keys = gamma_keys_from_operations(&$original.plan().prefill.operations)?;
        "#));
        // Scalar extension cannot walk, add nodes again, or lose checked add.
        let candidate = include_str!("compact_publisher_constructor_retained.rs")
            .split_once("fn requests_gamma_one_candidate_heap_bytes(").unwrap().1
            .split_once("pub(super) const fn shapes_tree_header_bytes(").unwrap().0;
        assert_eq!(tokens(candidate), tokens(r#"
            records: usize, names: usize) -> Result<usize, Error> {
                requests_gamma_retained_heap_bytes(records, names)?
                    .checked_add(names).ok_or(Error::Bounds)
            }
        "#));
    }

    #[test]
    fn known_retained_pins_builder_census_lifetimes_caps_and_no_helper_walk() {
        let publisher = include_str!("compact_publisher.rs");
        let builder = tokens(include_str!("../program.rs").split_once(
            "pub(super) fn source_shapes_from_plan(").unwrap().1
            .split_once("pub(super) struct ValidatedSourceDescriptors").unwrap().0);
        // Pin the actual builder, not a modeled copy executed instead of it.
        // New clones, inserts, early retention or cap substitutions need review.
        assert_eq!(builder, tokens(r#"
            plan: &pllm_models::DecoderPlan,
            weights: WeightMode,
        ) -> Result<(BTreeMap<String, Vec<usize>>, usize), String> {
            let vocabulary = first_output_head(&plan.prefill.operations)
                .ok_or("missing complete head")?.output_shape[1] as usize;
            let mut shapes = const { BTreeMap::new() };
            let mut known = const { BTreeMap::<&str, usize>::new() };
            let mut cursor = plan.prefill.operations.as_slice();
            while let [op, tail @ ..] = cursor {
                if let Some(name) = op.attributes.get("weight").and_then(|v| v.as_str()) {
                    let shape = match op.operator {
                        Op::GeluErf | Op::Tanh | Op::AttentionMask => return Err("source-FP32 operators have no replicated decoder source contract".into()),
                        Op::TokenLookup => vec![vocabulary, *op.output_shape.last().unwrap() as usize],
                        Op::RmsNorm => vec![*op.output_shape.last().unwrap() as usize],
                        Op::Linear | Op::OutputHead => vec![
                            *op.output_shape.last().unwrap() as usize,
                            *known.get(op.inputs[0].as_str()).ok_or("missing linear input")?,
                        ],
                        _ => return Err("unsupported replicated source operator".into()),
                    };
                    if shapes.get(name).is_some_and(|s| s != &shape) {
                        return Err("conflicting replicated source shape".into());
                    }
                    shapes.insert(name.into(), shape);
                }
                if let Some(name) = op.attributes.get("bias").and_then(|v| v.as_str()) {
                    shapes.insert(name.into(), vec![*op.output_shape.last().unwrap() as usize]);
                }
                known.insert(op.id.as_str(), *op.output_shape.last().unwrap() as usize);
                cursor = tail;
            }
            let count = shapes.values().try_fold(0usize, |total, shape| {
                let n = shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d))?;
                total.checked_add(n)
            });
            if count.is_none_or(|n| {
                n > if weights == WeightMode::Public {
                    MAX_PUBLIC_SOURCE_VALUES
                } else {
                    MAX_VALUES
                }
            }) {
                return Err("replicated source payload limit".into());
            }
            Ok((shapes, vocabulary))
        }
        "#));
        assert_eq!(crate::replicated_decoder::MAX_PUBLIC_SOURCE_VALUES, 1 << 29);
        assert_eq!(crate::replicated_decoder::MAX_VALUES, 1 << 20);
        let body = tokens(publisher.split_once("macro_rules! compact_build_body {").unwrap().1
            .split_once("fn seeded_build_factory(").unwrap().0);
        let positions = [
            "program::source_shapes_from_plan(",
            "letrequests=source_norms::requests_funded(",
            "ifenvelope.total_bytes",
            "letgamma_keys=gamma_keys_from_operations(",
            "letmutordered=Vec::new();",
            "letmutsnapshots=Vec::new();",
        ].map(|needle| body.find(needle).unwrap());
        assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
        let arrays = body.split_once("letmutordered=Vec::new();").unwrap().1
            .split_once("Ok(Collection{").unwrap().0;
        assert_eq!(arrays, tokens(r#"
            ordered.try_reserve_exact(shapes.len()).map_err(allocation)?;
            ordered.extend(shapes);
            let mut snapshots = Vec::new();
            snapshots.try_reserve_exact(ordered.len()).map_err(allocation)?;
            if snapshots.capacity() != ordered.len() || ordered.capacity() != ordered.len() {
                return Err(Error::Bounds);
            }
        "#));
        let census = tokens(publisher.split_once("macro_rules! compact_constructor_census {").unwrap().1
            .split_once("macro_rules! compact_disk_tail {").unwrap().0);
        assert!(census.contains("let$count=$header.original().plan().prefill.operations.len();"));
        assert!(census.find("$header.admit_collection(").unwrap()
            < census.find("foropin&plan.prefill.operations{").unwrap());
        let survey = census.split_once("letplan=$header.original().plan();").unwrap().1
            .split_once("lettree=").unwrap().0;
        assert_eq!(survey, tokens(r#"
            let mut $names = 0usize;
            let mut $width = 1usize;
            let mut $records = 0usize;
            let mut $max_id_bytes = 0usize;
            let mut storage = SourceStorageShape::default();
            for op in &plan.prefill.operations {
                $names = $add($names, op.id.len())?;
                $max_id_bytes = $max_id_bytes.max(op.id.len());
                let lanes = usize::try_from(*op.output_shape.last().ok_or($shape_error)?)
                    .map_err(|_| $width_error)?;
                $width = $width.max(lanes);
                if op.operator == pllm_models::ModelOperator::RotaryEmbedding {
                    let width = lanes.max(1);
                    storage.rotary_width = Some(storage.rotary_width.map_or(width, |old| old.min(width)));
                }
                for attribute in ["weight", "bias"] {
                    if let Some(key) = op.attributes.get(attribute).and_then(|v| v.as_str()) {
                        $names = $add($names, key.len())?;
                        $records = $add($records, 1)?;
                        storage.record(op.operator, attribute, lanes).map_err($map)?;
                    }
                }
            }
        "#));
        // Charge the temporary borrowed-ID map once during initial construction.
        assert_eq!(publisher.matches("constructor_retained::known_retained_bytes(").count(), 1);
        assert!(census.contains(
            "let$initial_collection_bytes=$add($collection_bytes,$add(reverse.peak_bytes,known)?)?;"
        ));
        assert!(!publisher.contains("ordered_backing_bytes("));
        assert!(!publisher.contains("snapshot_backing_bytes("));
        assert!(!publisher.contains("shapes_tree_header_bytes("));
        assert!(!publisher.contains("shapes_tree_heap_bytes("));
        assert!(!publisher.contains("shapes_nested_backing_bytes("));
        let helper = include_str!("compact_publisher_constructor_retained.rs")
            .split_once("pub(super) fn known_retained_bytes(").unwrap().1
            .split_once("#[cfg(test)]").unwrap().0;
        assert_eq!(tokens(helper), tokens(r#"
            n: usize, _names: usize) -> Result<usize, Error> {
                let nodes = n.checked_mul(source_registry::tree_entry_bytes::<(&str, usize)>()?)
                    .ok_or(Error::Bounds)?;
                size_of::<BTreeMap<&str, usize>>().checked_add(nodes).ok_or(Error::Bounds)
            }
        "#));
    }
}
