//! Tiny generated imports only. Source pins cover frames and packet counts by
//! selection/node. The public schedule supplies PCs and order independently
//! of dealer callbacks; neither packet contents nor keys are retained.
use super::{mixed_gate_builder, BASE_COSINE, BASE_EMBEDDING};
use crate::fss_decoder::{
    import::FloorTransportQuote,
    program::Code,
    sdk,
    transport::tests::exact_energy_completion::{
        scan_ordinary_source, ImportedCandidateRefusal, OrdinaryQuotePins, QuoteTimings,
    },
    transport::{self, DealerTransport, MaterialRequest},
    Error, MaterialVisitor, OnlineSchedule,
};
use pllm_garble::{
    fusefss_backend::composition::{wavefront, Plan},
    shared_rescale_reference::Context,
};
use pllm_types::Digest;
use sha2::{Digest as _, Sha256};
use std::collections::BTreeMap;

#[derive(serde::Deserialize)]
struct Pin(
    String, Digest, String, i64, i64, usize, usize, usize, usize, usize, usize,
    String, String,
);

struct Step {
    ordinal: usize,
    operation: [u8; 32],
    plan: [u8; 32],
    pc: usize,
    bound: usize,
}

struct Walk {
    root: Context,
    nodes: Vec<Code>,
    kernels: usize,
    quote: FloorTransportQuote,
    frames: BTreeMap<(usize, usize), usize>,
    histogram: BTreeMap<(usize, usize, usize), usize>,
    steps: Vec<Step>,
}

impl MaterialVisitor for Walk {
    fn visit(&mut self, context: Context, plan: &Plan<'_>) -> Result<(), Error> {
        // Invocation IDs use the post-charge kernel count, dealer ordinals
        // are zero-based. The final validity mask is node N of selection 1.
        let ordinal = self.kernels;
        self.kernels += 1;
        let (selection, node) = (0usize..2)
            .flat_map(|s| (0..self.nodes.len() + s).map(move |n| (s, n)))
            .find(|&(s, n)| {
                let id: [u8; 32] = Sha256::new()
                    .chain_update(b"pllm.fss-decoder.invocation.v1\0")
                    .chain_update(self.root.plan)
                    .chain_update(self.root.operation)
                    .chain_update((s as u64).to_le_bytes())
                    .chain_update((n as u64).to_le_bytes())
                    .chain_update((self.kernels as u64).to_le_bytes())
                    .finalize()
                    .into();
                id == context.operation
            })
            .ok_or(Error::Context)?;
        let wave = (!plan.is_atomic_vector()).then(|| wavefront::Schedule::new(plan)).transpose()?;
        let before = self.quote.peer_frames_per_holder;
        self.quote.kernel(plan, wave.as_ref().map(|w| w.resources()), self.nodes.get(node).copied())?;
        *self.frames.entry((selection, node)).or_default() +=
            self.quote.peer_frames_per_holder - before;
        let mut record = |pc| -> Result<(), Error> {
            let bound = plan.step_transport_resources(pc)?.packet_bytes_bound;
            *self.histogram.entry((selection, node, bound)).or_default() += 1;
            self.steps.push(Step {
                ordinal, operation: context.operation, plan: plan.digest(), pc, bound,
            });
            Ok(())
        };
        if let Some(w) = wave {
            w.material_steps().try_for_each(&mut record)?;
        } else {
            plan.material_steps().try_for_each(&mut record)?;
        }
        Ok(())
    }

    fn cancel(&mut self) {
        self.steps.clear();
    }
}

impl Walk {
    fn matches(&self, index: usize, request: MaterialRequest) -> bool {
        let k = request.kernel;
        self.steps.get(index / 2).is_some_and(|step| {
            request.role as usize == index % 2
                && k.ordinal == step.ordinal
                && k.plan_digest == step.plan
                && k.context.plan == self.root.plan
                && k.context.session == self.root.session
                && k.context.first_tensor_index == self.root.first_tensor_index
                && k.context.operation == step.operation
                && request.pc == step.pc
                && request.packet_bytes_bound == step.bound
        })
    }
}

struct Check<'a> {
    walk: &'a Walk,
    index: usize,
    payload: [usize; 2],
    finished: bool,
    equal_size_control: bool,
}

impl DealerTransport for Check<'_> {
    fn deliver(&mut self, request: MaterialRequest, packet: &[u8]) -> Result<(), Error> {
        // Shared material_wire envelope: namespace[8], kind, recipient.
        if !self.walk.matches(self.index, request)
            || packet.len() != request.packet_bytes_bound
            || packet.get(9) != Some(&request.role)
        {
            return Err(Error::Context);
        }
        // Swapping holders or moving a record across equal-priced PCs
        // preserves all byte totals. Both must fail the same comparator.
        assert!(!self.walk.matches(self.index ^ 1, request));
        if self.index >= 2 {
            let previous = &self.walk.steps[self.index / 2 - 1];
            if previous.ordinal == request.kernel.ordinal && previous.bound == packet.len() {
                assert!(!self.walk.matches(self.index - 2, request));
                self.equal_size_control = true;
            }
        }
        self.payload[request.role as usize] += packet.len();
        self.index += 1;
        Ok(())
    }

    fn finish(&mut self) -> Result<(), Error> {
        if self.index != 2 * self.walk.steps.len() {
            return Err(Error::Context);
        }
        self.finished = true;
        Ok(())
    }

    fn cancel(&mut self) {
        self.finished = false;
    }
}

fn ordinary(profile: &str, schedule: OnlineSchedule) -> bool {
    profile == sdk::DENSE_ROPE_CHECKED_ENERGY_NUMERIC && schedule == OnlineSchedule::TensorV1
}

#[test]
fn ordinary_tensor_holder_census() {
    let pins: [Pin; 3] = serde_json::from_str(include_str!(
        "../../tests/fixtures/fss_decoder/tensor_tape_census.json"
    )).unwrap();
    assert!(!ordinary(sdk::GENERATED_EXACT_ENERGY_NUMERIC, OnlineSchedule::TensorV1));
    assert!(!ordinary(sdk::DENSE_ROPE_CHECKED_ENERGY_NUMERIC, OnlineSchedule::WavefrontV1));
    for Pin(word, program, ledger, lo, hi, c, w, records, frames, payload, overhead, _, _) in pins {
        let gate = u32::from_str_radix(&word, 16).unwrap();
        let p = mixed_gate_builder(BASE_EMBEDDING, BASE_COSINE, 6, gate)
            .seal_with_schedule(OnlineSchedule::TensorV1).unwrap().program;
        assert!(ordinary(p.profile(), p.online_schedule()));
        assert_eq!(Digest::from_sha256(p.digest()).as_str(), program.as_str());
        let mut inputs = p.nodes.iter().filter_map(|n| match n.code {
            Code::Activation { silu: true, input } => Some(p.nodes[input].range),
            _ => None,
        });
        let range = inputs.next().unwrap();
        assert!(inputs.next().is_none());
        assert_eq!((range.lo, range.hi), (lo, hi));
        let (a, b) = (range.lo >> 6, range.hi >> 6);
        let clamp = usize::from(a < -1023 || b > 1023);
        let bits = (65 - b.max(!a).leading_zeros() as usize).max(10);
        assert_eq!((clamp, (bits - 10) * (1 + clamp)), (c, w));

        let root = Context {
            plan: p.digest(), session: [3; 32], operation: [4; 32], first_tensor_index: 0,
        };
        let mut walk = Walk {
            root, nodes: p.nodes.iter().map(|node| node.code).collect(), kernels: 0, quote: FloorTransportQuote::default(),
            frames: BTreeMap::new(), histogram: BTreeMap::new(), steps: Vec::new(),
        };
        p.visit_material(root, &mut walk).unwrap();
        let groups = walk.quote.peer_frames_by_operator;
        assert_eq!(groups.validity_mask, walk.frames[&(1, p.nodes.len())]);
        assert!(groups.validity_mask > 0);
        let norm_frames: usize = walk.frames.iter().filter_map(|(&(_, node), &count)| {
            matches!(walk.nodes.get(node), Some(Code::Norm { .. })).then_some(count)
        }).sum();
        assert!(norm_frames > 0);
        assert_eq!(groups.norm, norm_frames);
        let mut hash = Sha256::new();
        for (&(selection, node, size), &count) in &walk.histogram {
            if let Some(rounds) = walk.frames.remove(&(selection, node)) {
                for field in [selection, node, rounds] {
                    hash.update((field as u64).to_le_bytes());
                }
            }
            for field in [selection, node, size, count] {
                hash.update((field as u64).to_le_bytes());
            }
        }
        assert!(walk.frames.is_empty());
        assert_eq!(Digest::from_sha256(hash.finalize().into()).as_str(), ledger.as_str());
        let quote = walk.quote;
        assert_eq!(walk.steps.len(), records);
        assert_eq!(quote.records_per_holder, records);
        assert_eq!(quote.peer_frames_per_holder, frames);
        assert_eq!(quote.packet_bytes_per_holder_bound, payload);
        assert_eq!(quote.largest_packet_bytes_bound, 43_256);
        assert_eq!(quote.replay_guard_disk_bytes_per_holder(p.capacity()).unwrap(), 270_336);
        let scan = transport::admit(&p, root).unwrap();
        assert_eq!(scan.kernels(), walk.kernels);
        assert_eq!(scan.primitive_requests_per_party(), records);
        assert_eq!(scan.frames_per_party(), frames);
        assert_eq!(scan.cumulative_packet_bytes_per_party_bound(), payload);
        assert_eq!(scan.largest_packet_bytes(), 43_256);
        assert_eq!(scan.guard_disk_bytes(), 270_336);
        let mut check = Check {
            walk: &walk, index: 0, payload: [0; 2], finished: false, equal_size_control: false,
        };
        transport::prepare(&p, root, &mut check).unwrap();
        assert!(check.finished && check.equal_size_control);
        for bytes in check.payload {
            assert_eq!(bytes, payload);
            assert_eq!(bytes + 40 * (check.index / 2), payload + overhead);
        }
    }
}

#[test]
fn ordinary_tensor_source_quote_matches_holder_census() {
    let pins: [Pin; 3] = serde_json::from_str(include_str!(
        "../../tests/fixtures/fss_decoder/tensor_tape_census.json"
    ))
    .unwrap();
    for Pin(word, program, _, _, _, _, _, records, frames, payload, overhead, ieee, q12) in pins {
        let gate = u32::from_str_radix(&word, 16).unwrap();
        let builder = || mixed_gate_builder(BASE_EMBEDDING, BASE_COSINE, 6, gate);
        let expected = || OrdinaryQuotePins {
            semantic: super::SEMANTIC_PLAN,
            ieee: &ieee,
            q12: &q12,
            program: &program,
        };
        let quote_source = builder();
        let source_disk = quote_source.admitted().unwrap().source_disk_bytes;
        let mut timings = QuoteTimings::default();
        let price = scan_ordinary_source(
            quote_source,
            expected(),
            &mut || Ok(()),
            &mut timings,
        )
        .unwrap();
        assert!(timings.native_import_ns.is_some());
        assert!(timings.compile_ns.is_some());
        assert!(timings.scan_ns.is_some());
        assert_eq!(
            (price.records, price.frames, price.cumulative_packets),
            (records, frames, payload)
        );
        assert_eq!(price.largest_packet, 43_256);
        assert_eq!(price.guard_disk_bytes, 270_336);
        assert_eq!(price.source_disk_bytes, source_disk);
        assert_eq!(
            price.cumulative_packets + 40 * price.records,
            payload + overhead
        );

        let wrong_digest = Digest::from_sha256([0; 32]);
        for (pin, wrong, checks_before_refusal, sealed, compiled) in [
            (
                "semantic",
                OrdinaryQuotePins {
                    semantic: wrong_digest.as_str(),
                    ..expected()
                },
                1,
                false,
                false,
            ),
            (
                "IEEE",
                OrdinaryQuotePins {
                    ieee: wrong_digest.as_str(),
                    ..expected()
                },
                1,
                true,
                false,
            ),
            (
                "Q12",
                OrdinaryQuotePins {
                    q12: wrong_digest.as_str(),
                    ..expected()
                },
                1,
                true,
                false,
            ),
            (
                "Program",
                OrdinaryQuotePins {
                    program: &wrong_digest,
                    ..expected()
                },
                2,
                true,
                true,
            ),
        ] {
            let mut timings = QuoteTimings::default();
            let mut checks = 0;
            assert!(
                matches!(
                    scan_ordinary_source(
                        builder(),
                        wrong,
                        &mut || {
                            checks += 1;
                            if checks > checks_before_refusal {
                                return Err(ImportedCandidateRefusal::Cancelled);
                            }
                            Ok(())
                        },
                        &mut timings,
                    ),
                    Err(ImportedCandidateRefusal::Binding)
                ),
                "wrong {pin} must return a binding refusal without a price"
            );
            assert_eq!(checks, checks_before_refusal, "{pin}");
            assert_eq!(timings.native_import_ns.is_some(), sealed, "{pin}");
            assert_eq!(timings.compile_ns.is_some(), compiled, "{pin}");
            assert!(timings.scan_ns.is_none(), "{pin}");
        }
    }
}
