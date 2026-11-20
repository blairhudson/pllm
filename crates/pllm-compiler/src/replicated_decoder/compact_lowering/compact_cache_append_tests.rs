//! Inactive coordinate proof, not a state import, frozen recipe, or execution grant.
use super::*;
use graph::attention_driver::{self, CacheAppendLayout};

/// Borrow the two original compact mappings. Do not flatten head/sequence
/// order into a lane table or allocate any replacement value owner.
struct CacheAppend<'v> {
    layout: CacheAppendLayout,
    past: &'v PublishedView,
    new: &'v PublishedView,
}

impl<'v> CacheAppend<'v> {
    fn at_frontier(graph: &'v CompactGraph<'_, '_>, position: usize) -> Result<Self, Error> {
        let graph::DispatchStep::Operator {
            operation,
            left: Some(past),
            right: Some(new),
            ..
        } = graph::dispatch_operator(&graph.frontier, graph.cursor)?
        else {
            return Err(Error::Binding);
        };
        let ((layer, kind), mode) = attention_driver::cache_declaration(operation)?;
        if operation.operator != Op::KvCacheAppend
            || mode != "append"
            || !matches!(
                kind,
                pllm_models::StateKind::Key | pllm_models::StateKind::Value
            )
        {
            return Err(Error::Binding);
        }
        let semantic = graph.frontier.semantic_graph();
        let state = semantic
            .state_inputs
            .iter()
            .find(|input| input.layer == Some(layer) && input.kind == kind)
            .ok_or(Error::Binding)?;
        if operation.inputs.first() != Some(&state.id) {
            return Err(Error::Binding);
        }
        graph.validate_view(past)?;
        graph.validate_view(new)?;
        let sequence = usize::try_from(semantic.query_sequence).map_err(|_| Error::Bounds)?;
        let layout = CacheAppendLayout::new(
            past.logical.dimensions(),
            new.logical.dimensions(),
            position,
            sequence,
        )?;
        let keys = layout.shape()[2];
        if u64::try_from(keys).map_err(|_| Error::Bounds)? > semantic.maximum_key_sequence {
            return Err(Error::Bounds);
        }
        let mut output = ViewShape::semantic(&operation.output_shape)?;
        if output.rank != 4 || output.dimensions[2] < keys {
            return Err(Error::Shape);
        }
        graph::actual_key_shape(Op::KvCacheAppend, keys, &mut output.dimensions)?;
        if output.dimensions != layout.shape() {
            return Err(Error::Shape);
        }
        Ok(Self { layout, past, new })
    }

    fn word(&self, lane: usize) -> Result<(usize, usize), Error> {
        let (is_new, source) = self.layout.source_lane(lane)?;
        if is_new {
            self.new.word(source)
        } else {
            self.past.word(source)
        }
    }
}

#[test]
fn compact_cache_append_maps_live_heads_without_allocating_value_owners() {
    let config = serde_json::to_vec(&serde_json::json!({
        "model_type": "qwen2", "hidden_size": 16, "intermediate_size": 24,
        "num_hidden_layers": 1, "num_attention_heads": 4,
        "num_key_value_heads": 2, "vocab_size": 16,
        "max_position_embeddings": 128, "hidden_act": "silu",
        "rms_norm_eps": 0.000001, "rope_theta": 10000.0,
        "tie_word_embeddings": true, "attention_dropout": 0.0,
        "use_cache": true, "use_sliding_window": false
    }))
    .unwrap();
    let sources = BTreeMap::new();
    let norms = SourceNorms::new();
    for position in [4usize, 32] {
        let decode = lower_with_weights(&config, position, 2, WeightMode::Public)
            .unwrap()
            .decode;
        assert_eq!(decode.query_sequence, 1);
        for (operation, state) in decode
            .operations
            .iter()
            .filter(|op| op.operator == Op::KvCacheAppend)
            .zip(&decode.state_inputs)
        {
            let mut region = decode.clone();
            region.operations = vec![operation.clone()];
            region.output = operation.id.clone();
            region.state_inputs = vec![state.clone()];
            let past_shape = [1, 2, position, 4];
            let new_shape = [1, 2, 1, 4];
            let mut imports = Builder {
                public_weights: true,
                ..Builder::default()
            };
            let [past, new] = [past_shape, new_shape].map(|shape| {
                let i = imports.nodes.len();
                let owner = imports
                    .push(
                        Code::Input(operation.inputs[i].clone()),
                        shape.into_iter().product(),
                        Interval::new(-1, 1).unwrap(),
                    )
                    .unwrap();
                imports.view(owner, shape.to_vec())
            });
            let validated = || {
                validate_source_records(
                    &region,
                    &BTreeMap::new(),
                    &sources,
                    WeightMode::Public,
                    ExecutionPolicy::default(),
                    &norms,
                )
                .unwrap()
            };
            let mut graph = CompactGraph::new(&imports, validated(), &region, 0).unwrap();
            // Pin why a proper compact continuation needs more than coordinates:
            // the existing import checks the capacity shape, not the live prefix.
            assert!(state.shape[2] > position as u64);
            assert!(matches!(
                graph.bind_import(&state.id, &past),
                Err(Error::Binding)
            ));
            drop(graph);

            // Isolate the append mapping behind a synthetic live declaration.
            // Never make this substitution on an authenticated plan.
            region.state_inputs[0].shape[2] = position as u64;
            let validated = validate_source_records(
                &region,
                &BTreeMap::new(),
                &sources,
                WeightMode::Public,
                ExecutionPolicy::default(),
                &norms,
            )
            .unwrap();
            let mut graph = CompactGraph::new(&imports, validated, &region, 0).unwrap();
            graph.bind_import(&state.id, &past).unwrap();
            assert!(matches!(
                CacheAppend::at_frontier(&graph, position),
                Err(Error::Binding)
            ));
            graph.bind_import(&operation.inputs[1], &new).unwrap();
            assert!(matches!(
                CacheAppend::at_frontier(&graph, position - 1),
                Err(Error::Shape)
            ));
            let (key, _) = attention_driver::cache_declaration(operation).unwrap();
            let mut expanded = BTreeMap::from([(key, past)]);
            let expanded = attention_driver::kv_append::<Builder>(
                operation,
                None,
                Some(&new),
                position,
                1,
                position + 1,
                &mut expanded,
            )
            .unwrap();
            let mapped = CacheAppend::at_frontier(&graph, position).unwrap();
            assert_eq!(mapped.layout.shape().as_slice(), expanded.shape);
            let len = expanded.words.len();
            for lane in 0..len {
                let within_head = lane % ((position + 1) * 4);
                let head = lane / ((position + 1) * 4);
                let expected = if within_head < position * 4 {
                    (0, head * position * 4 + within_head)
                } else {
                    (1, head * 4 + within_head - position * 4)
                };
                assert_eq!(mapped.word(lane).unwrap(), expected);
                assert_eq!(expanded.words.at(lane), expected);
            }
            assert!(matches!(mapped.word(len), Err(Error::Shape)));
            assert_eq!(graph.next, 2);
            assert_eq!(graph.cursor, 0);
            assert!(graph.ops.is_empty());
            assert_eq!(graph.work, WorkBudget::default());
        }
    }
}
