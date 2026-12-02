//! Inactive, partial source-work envelope for authentic epoch 0 / cursor 0.
//!
//! No per-operation inspection is used to discover the initial bound. Header
//! reads and this evaluator itself still need an original prepaid entry owner;
//! computing a number cannot pay its own prefix. No production caller exists.
//! In particular, none of this relaxes lower_next's authenticated-entry refusal.
use super::*;

/// First authoritative cardinalities available without walking an operation,
/// attribute, source record, native program or pending ticket. Not authority.
struct ScalarPrefix {
    operations: usize,
    imported_nodes: usize,
    bound_imports: usize,
    source_records: usize,
    tokens: usize,
}

impl ScalarPrefix {
    fn capture<G: ControllerAccounting>(graph: &CompactGraph<'_, '_, G>) -> Result<Self, Error> {
        let context = graph.request_admission.ok_or(Error::Binding)?;
        // This confines the observation to the original initial graph. It is
        // NOT a replacement for check_open/check_active or epoch authentication.
        // In particular these tests must not be marketed as a payment witness.
        if context.request_epoch() != 0 || graph.cursor != 0 || !graph.ops.is_empty()
            || graph.previous_epoch.is_some()
            || context.history_input().is_some() || graph.failed
            || !graph.imports.public_weights || graph.imports.lookup != LookupPolicy::PerToken
            || !std::ptr::eq(graph.frontier.semantic_graph(), &context.plan().plan().prefill)
        {
            return Err(Error::Binding);
        }
        let (_, tokens, _) = context.initial_input();
        Ok(Self {
            operations: graph.frontier.semantic_graph().operations.len(),
            imported_nodes: graph.imports.nodes.len(),
            bound_imports: graph.bound_imports.len(),
            source_records: graph.sources.len(),
            tokens,
        })
    }

    /// Cardinality envelope BEFORE pending_contraction_work may inspect op[0].
    /// These are candidate VISITS, not invented per-visit prices. Each biased
    /// projection can search imports then semantic producers. Map/string lookup
    /// internals and every candidate's body remain separate unpriced lanes.
    fn pending_scan(&self) -> Result<PendingScan, Error> {
        Ok(PendingScan {
            token_import_candidates: self.imported_nodes,
            operation_candidates: self.operations,
            biased_input_candidates: self.operations.checked_mul(
                add_bytes(self.imported_nodes, self.operations)?).ok_or(Error::Bounds)?,
            global_input_candidates: self.bound_imports,
            source_key_candidates_per_lookup: self.source_records,
        })
    }
}

struct PendingScan {
    token_import_candidates: usize,
    operation_candidates: usize,
    biased_input_candidates: usize,
    global_input_candidates: usize,
    source_key_candidates_per_lookup: usize,
}

/// Scalar geometry only. Caller must bind V/W to the original weight and T to
/// ScalarPrefix.tokens under a separately paid inspection. No source key/digest,
/// caller label or these numbers can manufacture that binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Geometry {
    tokens: usize,
    vocabulary: usize,
    width: usize,
    full_lanes: usize,
    full_per_token: usize,
    tail_lanes: usize,
    full_invocations: u64,
    tail_invocations: u64,
    native_factories: u64,
    selector_lanes: usize,
    output_lanes: usize,
    table_lanes: usize,
    raw_dot_terms: usize,
    virtual_nodes: usize,
}

impl Geometry {
    fn new(tokens: usize, vocabulary: usize, width: usize) -> Result<Self, Error> {
        if tokens == 0 || vocabulary == 0 || width == 0
            || tokens > MAX_VALUES || vocabulary > MAX_VALUES || width > MAX_VALUES
        {
            return Err(Error::Shape);
        }
        let full_lanes = vocabulary.min(128);
        let full_per_token = vocabulary / full_lanes;
        let tail_lanes = vocabulary % full_lanes;
        let selector_lanes = tokens.checked_mul(vocabulary).ok_or(Error::Bounds)?;
        let output_lanes = tokens.checked_mul(width).ok_or(Error::Bounds)?;
        let table_lanes = vocabulary.checked_mul(width).ok_or(Error::Bounds)?;
        // Source table is a borrowed public-file owner, NOT a MAX_VALUES-sized
        // secret value. The pinned 151936*896 table legitimately exceeds that
        // cap; only each selector/output view is subject to it.
        if output_lanes > MAX_VALUES {
            return Err(Error::Bounds);
        }
        Ok(Self {
            tokens, vocabulary, width, full_lanes, full_per_token, tail_lanes,
            full_invocations: u64::try_from(tokens).map_err(|_| Error::Bounds)?
                .checked_mul(u64::try_from(full_per_token).map_err(|_| Error::Bounds)?)
                .ok_or(Error::Bounds)?,
            tail_invocations: if tail_lanes == 0 { 0 } else {
                u64::try_from(tokens).map_err(|_| Error::Bounds)?
            },
            native_factories: 1 + u64::from(tail_lanes != 0),
            selector_lanes, output_lanes, table_lanes,
            raw_dot_terms: selector_lanes.checked_mul(width).ok_or(Error::Bounds)?,
            virtual_nodes: tokens.checked_mul(3).ok_or(Error::Bounds)?,
        })
    }

    /// Numeric execution work, unchanged native equality API and per-token tail
    /// resets. Raw PUBLIC contractions add no secret product/rescale WorkBudget.
    fn numeric_work(self, input: Interval) -> Result<WorkBudget, Error> {
        CompactTokenLookup::pending_work(self.vocabulary, self.tokens, input)
    }

    /// Only constructor/finish logical events, including native exclusive
    /// failure/cleanup bounds. At cursor 0 no prior compact equality Arcs exist:
    /// one full factory plus optional tail, NOT one factory per invocation.
    /// WorkPreflight price/query, Program::resources and compiler Arc interning
    /// are NOT included by Construction::logical_events.
    fn native_construction_events(self) -> Result<tensor::LogicalEvents, Error> {
        let mut events = tensor::Construction::EqualZero { lanes: self.full_lanes }
            .logical_events()?;
        if self.tail_lanes != 0 {
            events = events.checked_add(
                tensor::Construction::EqualZero { lanes: self.tail_lanes }.logical_events()?
            )?;
        }
        Ok(events)
    }

    /// Separate from numeric invocations and constructor/finish work. These
    /// counts are for CompactTokenLookup::lower, not the preceding graph scan.
    /// Success counts also bound any prefix that stops before retirement.
    fn native_body(self) -> Result<NativeBody, Error> {
        let parts = self.native_factories;
        // The initial pending_work walk supplies the later emitted-work check.
        // Each part's preflight calls price_core, which runs equal_zero_work
        // once more. Execution work pays for neither compiler-time query.
        let numeric_recipe_queries = parts.checked_mul(2).ok_or(Error::Bounds)?;
        // make() validates each template once. The retain fold reuses the
        // validated size. At cursor zero both parts are new (a tail has a
        // different width than the full part).
        let resource_queries = parts;
        let resource_validation_visits = resource_queries
            .checked_mul(tensor::Program::equal_zero_resource_validation_visits()?)
            .ok_or(Error::Bounds)?;
        Ok(NativeBody {
            preflight_tickets: parts,
            numeric_recipe_queries,
            resource_queries,
            resource_validation_visits,
        })
    }

    /// Exact selected SUCCESS-PATH driver hook counts; not whole helper-body
    /// event counts or a refusal-path tariff.
    /// public_selectors initializes the plan once; all T tokens still validate
    /// their owner mapping and emit selectors -> raw matrix -> restore -> append.
    fn driver_calls(self) -> DriverCalls {
        DriverCalls {
            table_bounds: 1, lookup_plan: 1, token_word: self.tokens,
            token_word_recheck: self.tokens, public_selectors: self.tokens,
            selector_view: self.tokens, raw_matrix: self.tokens,
            restore_table_bounds: self.tokens, append_row: self.tokens,
            final_view: 1,
        }
    }

    /// Selected native owner/buffer overlap above an independently retained
    /// baseline. Query and construction are sequential, not additive peaks.
    /// `contraction_controls` comes from the real contraction_control helper;
    /// it is not synthesized using a different anonymous token iterator.
    fn live_bytes(self, contraction_controls: usize) -> Result<LiveBytes, Error> {
        let query = add_bytes(contraction_controls, lookup_work_query_bytes()?)?;
        let construction = add_bytes(contraction_controls, add_bytes(
            CompactTokenLookup::quote(self.vocabulary, true, self.tail_lanes != 0, 0)?,
            lookup_work_build_controls_bytes()?,
        )?)?;
        let full = native_construction_quote(
            tensor::Construction::EqualZero { lanes: self.full_lanes })?;
        // The native quote already includes the Arc allocation's counters.
        let mut retained = full.immutable_template_bytes;
        if self.tail_lanes != 0 {
            let tail = native_construction_quote(
                tensor::Construction::EqualZero { lanes: self.tail_lanes })?;
            retained = add_bytes(retained, tail.immutable_template_bytes)?;
        }
        Ok(LiveBytes { query, construction, retained_native: retained,
            selected_peak: query.max(construction).max(retained) })
    }
}

struct DriverCalls {
    table_bounds: usize,
    lookup_plan: usize,
    token_word: usize,
    token_word_recheck: usize,
    public_selectors: usize,
    selector_view: usize,
    raw_matrix: usize,
    restore_table_bounds: usize,
    append_row: usize,
    final_view: usize,
}

struct LiveBytes {
    query: usize,
    construction: usize,
    retained_native: usize,
    selected_peak: usize,
}

struct NativeBody {
    preflight_tickets: u64,
    numeric_recipe_queries: u64,
    resource_queries: u64,
    resource_validation_visits: u64,
}

/// Checked, deliberately PARTIAL envelope. No whole-path total is offered while
/// UNPRICED is nonempty. Building this record neither walks the model nor debits
/// a ledger. Geometry still needs paid original-source correspondence checking.
struct Envelope {
    preinspection: PendingScan,
    contraction: Geometry,
    driver: DriverCalls,
    native_construction: tensor::LogicalEvents,
    native_body: NativeBody,
    live: LiveBytes,
}

impl Envelope {
    fn from_scalars(prefix: &ScalarPrefix, vocabulary: usize, width: usize,
        contraction_controls: usize) -> Result<Self, Error>
    {
        // Establish all candidate cardinalities before asking a native helper
        // for any detailed inventory. No operation/source lookup occurs here.
        let preinspection = prefix.pending_scan()?;
        let contraction = Geometry::new(prefix.tokens, vocabulary, width)?;
        Ok(Self {
            preinspection,
            contraction,
            driver: contraction.driver_calls(),
            native_construction: contraction.native_construction_events()?,
            native_body: contraction.native_body()?,
            live: contraction.live_bytes(contraction_controls)?,
        })
    }
}

/// Existing request slices kept distinct. They are metadata numeric data, NOT
/// transferable credits: construction here means source RECORD construction,
/// not native equality construction. dispatch/census are whole-request totals.
struct ExistingSlices {
    entry_one_operation: u64,
    dispatch_all: u64,
    census_all: u64,
    source_record_constructor_one_epoch: u64,
    additional_all: u64,
}

impl ExistingSlices {
    fn from_quote(quote: &pllm_models::source_work::RequestSourceWork) -> Self {
        Self {
            entry_one_operation: quote.entry_work_per_operation,
            dispatch_all: quote.dispatch_work,
            census_all: quote.census_work,
            source_record_constructor_one_epoch: quote.constructor_work,
            additional_all: quote.additional_work,
        }
    }

    /// The ONLY numerical comparison: a hypothetical unit-weight projection
    /// of the covered native-construction upper bound versus existing entry.
    /// true does NOT prove underfunding (upper bound != lower bound); false does
    /// NOT prove coverage. Categories, call paths, and prepaid custody differ.
    fn native_bound_not_dominated_by_entry(&self, geometry: Geometry) -> Result<bool, Error> {
        Ok(geometry.native_construction_events()?.total()? > self.entry_one_operation)
    }
}

/// Explicit gaps, never zero-valued stand-ins and never a whole-path total.
/// In particular source_work's 576/names/inputs entry, 64 dispatch, 3456 census,
/// and record-constructor slices do not establish payment of these lanes.
const UNPRICED: &[&str] = &[
    "authoritative header acquisition, scalar arithmetic, quote/result transfer",
    "original root entry, attempt installation, debit and refusal/unwind custody",
    "pending contraction scans and driver weight attribute/source-key comparisons",
    "dispatch/view validation, source identity search and public matrix bounds",
    "native preflight bind/price/query, work debit and admitted-part transfer",
    "resources caller controls, digest interning and compiler Arc publication/drop",
    "frontier publication, diagnostics, outer retirement and pending-owner release",
    "retained graph/source/semantic backing, physical callframes and execution scratch",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_and_pinned_counts_keep_factories_separate_from_invocations() {
        let generated = Geometry::new(4, 3, 2).unwrap();
        assert_eq!((generated.full_lanes, generated.full_per_token, generated.tail_lanes), (3, 1, 0));
        assert_eq!((generated.full_invocations, generated.tail_invocations,
            generated.native_factories, generated.virtual_nodes), (4, 0, 1, 12));
        assert_eq!((generated.selector_lanes, generated.output_lanes,
            generated.table_lanes, generated.raw_dot_terms), (12, 8, 6, 24));
        // Pinned Qwen geometry: V=151936, W=896, T=4. 1187 exact
        // 128-lane invocations/token, no invented tail or merged PRSS fill.
        let pinned = Geometry::new(4, 151_936, 896).unwrap();
        assert_eq!((pinned.full_per_token, pinned.tail_lanes,
            pinned.full_invocations, pinned.tail_invocations), (1187, 0, 4748, 0));
        assert_eq!((pinned.native_factories, pinned.selector_lanes,
            pinned.output_lanes, pinned.table_lanes, pinned.raw_dot_terms),
            (1, 607_744, 3584, 136_134_656, 544_538_624));
        assert_eq!(pinned.native_construction_events().unwrap(),
            tensor::Construction::EqualZero { lanes: 128 }.logical_events().unwrap());
        let calls = pinned.driver_calls();
        assert_eq!((calls.lookup_plan, calls.public_selectors, calls.raw_matrix,
            calls.restore_table_bounds, calls.append_row), (1, 4, 4, 4, 4));
    }

    #[test]
    fn tail_is_per_token_but_constructed_once_and_overflow_refuses() {
        let g = Geometry::new(4, 259, 2).unwrap();
        assert_eq!((g.full_per_token, g.tail_lanes, g.full_invocations,
            g.tail_invocations, g.native_factories), (2, 3, 8, 4, 2));
        assert_eq!(g.numeric_work(Interval::new(0, 258).unwrap()).unwrap(),
            CompactTokenLookup::pending_work(259, 4, Interval::new(0, 258).unwrap()).unwrap());
        assert_eq!(g.native_construction_events().unwrap(),
            tensor::Construction::EqualZero { lanes: 128 }.logical_events().unwrap()
                .checked_add(tensor::Construction::EqualZero { lanes: 3 }
                    .logical_events().unwrap()).unwrap());
        assert_eq!(Geometry::new(0, 3, 2), Err(Error::Shape));
        assert!(Geometry::new(usize::MAX, 3, 2).is_err());
        let prefix = ScalarPrefix { operations: usize::MAX, imported_nodes: 1,
            bound_imports: 1, source_records: 1, tokens: 4 };
        assert!(prefix.pending_scan().is_err());
    }

    #[test]
    fn lookup_native_body_separates_validation_visits_from_execution_work() {
        let input = Interval::new(0, 258).unwrap();
        let offsets = Interval::new(-258, 258).unwrap();
        let prefix = ScalarPrefix {
            operations: 1,
            imported_nodes: 1,
            bound_imports: 1,
            source_records: 1,
            tokens: 4,
        };
        let mut workspace = tensor::WorkPreflightWorkspace::empty();
        let ticket_work = |lanes, count, workspace: &mut tensor::WorkPreflightWorkspace| {
            tensor::Construction::EqualZero { lanes }
                .bind(tensor::FactoryParameters::EqualZero { input: offsets })
                .unwrap()
                .preflight(count, workspace)
                .unwrap()
                .summary()
                .work
        };
        let full = ticket_work(128, 8, &mut workspace);
        let tail = ticket_work(3, 4, &mut workspace);
        let quote = Envelope::from_scalars(&prefix, 259, 2, 0).unwrap();
        assert_eq!(quote.contraction.numeric_work(input).unwrap(), full.checked_add(tail).unwrap());
        let body = quote.native_body;
        assert_eq!(body.preflight_tickets, 2);
        assert_eq!(body.numeric_recipe_queries, 4);
        assert_eq!(body.resource_queries, 2);
        assert_eq!(body.resource_validation_visits, 22_144);

        // Multiplicity changes execution credit, not template validation work.
        let no_tail = Geometry::new(32, 151_936, 896).unwrap().native_body().unwrap();
        assert_eq!(no_tail.preflight_tickets, 1);
        assert_eq!(no_tail.numeric_recipe_queries, 2);
        assert_eq!(no_tail.resource_queries, 1);
        assert_eq!(no_tail.resource_validation_visits, 11_072);
    }

    #[test]
    fn selected_live_phases_are_not_summed_or_promoted_to_admission() {
        let full = native_construction_quote(tensor::Construction::EqualZero { lanes: 128 })
            .unwrap().immutable_template_bytes;
        let tail = native_construction_quote(tensor::Construction::EqualZero { lanes: 3 })
            .unwrap().immutable_template_bytes;
        let no_tail = Geometry::new(4, 256, 2).unwrap().live_bytes(17).unwrap();
        assert_eq!(no_tail.retained_native, full);
        let g = Geometry::new(4, 259, 2).unwrap();
        let live = g.live_bytes(17).unwrap();
        assert_eq!(live.retained_native, full + tail);
        assert_eq!(live.query, 17 + lookup_work_query_bytes().unwrap());
        assert_eq!(live.selected_peak,
            live.query.max(live.construction).max(live.retained_native));
        assert!(g.live_bytes(usize::MAX).is_err());
        assert!(!UNPRICED.is_empty());
    }

    #[test]
    fn upper_bound_comparison_does_not_transfer_other_request_slices() {
        let geometry = Geometry::new(4, 3, 2).unwrap();
        let mut slices = ExistingSlices {
            entry_one_operation: 0, dispatch_all: u64::MAX,
            census_all: u64::MAX, source_record_constructor_one_epoch: u64::MAX,
            additional_all: u64::MAX,
        };
        assert!(slices.native_bound_not_dominated_by_entry(geometry).unwrap());
        slices.entry_one_operation = u64::MAX;
        assert!(!slices.native_bound_not_dominated_by_entry(geometry).unwrap());
        // Neither result is an admission decision. The unpriced entry/debit/
        // transfer/refusal/retirement obligations remain identical in both.
        assert_eq!(UNPRICED.len(), 8);
    }
}
