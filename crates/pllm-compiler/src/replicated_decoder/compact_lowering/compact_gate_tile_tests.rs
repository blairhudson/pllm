//! Inactive schedule screen. No widened mapping, freeze, or request execution.
use super::*;

#[test]
fn compact_gate_tile_census_uses_publication_sink() {
    let config = serde_json::to_vec(&serde_json::json!({
        "model_type": "qwen2", "hidden_size": 896, "intermediate_size": 4864,
        "num_hidden_layers": 24, "num_attention_heads": 14,
        "num_key_value_heads": 2, "vocab_size": 151936,
        "max_position_embeddings": 32768, "hidden_act": "silu",
        "rms_norm_eps": 0.000001, "rope_theta": 1000000.0,
        "tie_word_embeddings": true, "attention_dropout": 0.0,
        "use_cache": true, "use_sliding_window": false
    }))
    .unwrap();
    let sources = BTreeMap::new();
    let norms = SourceNorms::new();
    for (query, expected) in [
        (32, [1216, 608, 304, 152]),
        (33, [1254, 627, 314, 157]),
        (1, [38, 19, 10, 5]),
    ] {
        let mut region = lower_with_weights(&config, query, 1, WeightMode::Public)
            .unwrap()
            .prefill;
        let mut gates = region
            .operations
            .iter()
            .filter(|op| op.operator == Op::Multiply);
        let gate = gates.next().unwrap().clone();
        assert_eq!(gate.output_shape, [1, query as u64, 4864]);
        assert_eq!(gate.layer, Some(0));
        assert_eq!(gates.count(), 23);
        region.output = gate.id.clone();
        region.operations = vec![gate.clone()];
        let shape = vec![1, query, 4864];
        let lanes = query * 4864;
        let mut imports = Builder {
            public_weights: true,
            ..Builder::default()
        };
        let [left, right] = [0, 1].map(|i| {
            let (lo, hi) = [(-ONE / 4, ONE / 4), (-ONE / 2, ONE)][i];
            let owner = imports
                .push(
                    Code::Input(gate.inputs[i].clone()),
                    lanes,
                    Interval::new(lo, hi).unwrap(),
                )
                .unwrap();
            imports.view(owner, shape.clone())
        });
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
        let left = graph.bind_import(&gate.inputs[0], &left).unwrap();
        let right = graph.bind_import(&gate.inputs[1], &right).unwrap();
        assert_ne!(left.word(0).unwrap().0, right.word(0).unwrap().0);
        let first = graph.next;
        let initial = graph.work;
        let published = graph.lower_next().unwrap();
        let installed_work = graph.work;
        let installed_nodes = graph.next - first;
        for (tile, count) in [128, 256, 512, 1024].into_iter().zip(expected) {
            let mut sink = PublicationSink { first, next: first };
            let quote = binary_tiles(&mut sink, &left, &right, true, tile).unwrap();
            assert_eq!(quote.lanes, lanes);
            assert_eq!(quote.tiles, count);
            assert_eq!(sink.next - first, 3 * count);
            assert_eq!(quote.bounds, Some(published.bounds));
            // Independent cursor counts: widths and all tails here are even.
            // Each tile consumes one compound ordinal, one public pivot and
            // three pairwise AES fills. The third party draws one block/lane.
            assert_eq!(quote.work.operations(), count as u64);
            let cursors = quote.work.cursors();
            assert_eq!(cursors.public_blocks, count as u64);
            assert_eq!(cursors.pair_blocks, 3 * lanes as u64 / 2);
            assert_eq!(cursors.private_blocks, lanes as u64);
            assert_eq!(cursors.aes_work, 4 * lanes as u64 + count as u64);
            if tile == 128 {
                assert_eq!(installed_nodes, 3 * count);
                assert_eq!(installed_work, initial.checked_add(quote.work).unwrap());
            }
            eprintln!(
                "gate q={query}, tile={tile}: 24 layers, {} graph nodes, {} native ordinals",
                24 * (sink.next - first),
                24 * quote.work.operations()
            );
        }
        for tile in [0, puma::MAX_LANES + 1] {
            let mut sink = PublicationSink { first, next: first };
            assert!(matches!(
                binary_tiles(&mut sink, &left, &right, true, tile),
                Err(Error::Bounds)
            ));
            assert_eq!(sink.next, first);
        }
    }
}
