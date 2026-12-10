use super::super::raw_fixture::{Fixture, Tensor};
use super::*;

pub(super) struct Host(pub(super) RawHost);

impl Drop for Host {
    fn drop(&mut self) {
        if self.0.retire().is_ok() {
            self.0.release_final_charges().unwrap();
        }
    }
}

// Bias-free body; Qwen2 has Q/K/V biases even with attention_bias false.
pub(super) const LAYER_CONFIG: &[u8] = br#"{
        "model_type":"qwen3","hidden_size":256,"intermediate_size":128,
        "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,
        "head_dim":128,"vocab_size":256,"max_position_embeddings":16,
        "rms_norm_eps":0.000001,"hidden_act":"silu","tie_word_embeddings":true,
        "attention_bias":false,"rope_theta":10000.0,"attention_dropout":0.0,
        "use_cache":true,"use_sliding_window":false,"max_window_layers":1,
        "layer_types":["full_attention"]
    }"#;

fn sealed() -> (Host, Vec<usize>) {
    seal(LAYER_CONFIG)
}

fn seal(config: &[u8]) -> (Host, Vec<usize>) {
    seal_fixture(Fixture::from_config(config), config)
}

pub(super) fn seal_fixture(mut fixture: Fixture, config: &[u8]) -> (Host, Vec<usize>) {
    let mut experiment: serde_json::Value = serde_json::from_slice(fixture.experiment).unwrap();
    experiment["budget"]["max_input_tokens"] = 8.into();
    let experiment = serde_json::to_vec(&experiment).unwrap();
    let header =
        SourceHeaderEntry::begin_raw_entry(&experiment, config, 8, 2, [1; 32], [2; 32], [3; 32])
            .unwrap();
    fixture.semantic = semantic_identity(header.original.plan()).unwrap();
    let ordinals = header
        .original
        .plan()
        .prefill
        .operations
        .iter()
        .enumerate()
        .filter_map(|(index, op)| {
            matches!(
                op.operator,
                ModelOperator::Linear | ModelOperator::OutputHead
            )
            .then_some(index)
        })
        .collect();
    let pending = fixture
        .with_expected(|expected| header.into_raw_host(expected))
        .unwrap()
        .unwrap();
    let host = Host(RawHost::prepare(pending).unwrap());
    host.0
        .start(snapshot_directory::RawSnapshotDirectory::parent_device().unwrap())
        .unwrap();
    for (index, (_, bytes)) in fixture.files.iter().enumerate() {
        for (chunk, bytes) in bytes.chunks(public_file::MAX_CHUNK_BYTES).enumerate() {
            host.0
                .append(index, (chunk * public_file::MAX_CHUNK_BYTES) as u64, bytes)
                .unwrap();
        }
    }
    host.0.finish().unwrap();
    (host, ordinals)
}

#[test]
fn sealed_catalog_refuses_a_biased_original() {
    let mut config: serde_json::Value =
        serde_json::from_slice(super::super::raw_fixture::CONFIG).unwrap();
    config["hidden_size"] = 256.into();
    config["intermediate_size"] = 128.into();
    config["vocab_size"] = 256.into();
    let (host, ordinals) = seal(&serde_json::to_vec(&config).unwrap());
    let reader = host.0.claim_reader().unwrap();
    assert!(matches!(
        usage(&reader, ordinals[0], Scope::Prefill),
        Err(Error::Binding)
    ));
    assert!(matches!(
        join(&reader, [2; 32], &ordinals),
        Err(JoinError::Source(Error::Binding))
    ));
    assert!(matches!(
        join_layer(&reader, [2; 32], 0, &ordinals[..ordinals.len() - 1]),
        Err(JoinError::Source(Error::Binding))
    ));
}

#[test]
fn sealed_bf16_tiles_bind_geometry_phase_and_bias() {
    use bf16::{decoder_schedule::DecoderSchedulePin, Bf16Projection};

    let mut config: serde_json::Value =
        serde_json::from_slice(super::super::raw_fixture::CONFIG).unwrap();
    config["hidden_size"] = 256.into();
    config["intermediate_size"] = 128.into();
    config["vocab_size"] = 256.into();
    let (host, ordinals) = seal(&serde_json::to_vec(&config).unwrap());
    let reader = host.0.claim_reader().unwrap();
    let schedule = DecoderSchedulePin::bind(&reader, [2; 32]).unwrap();
    assert!(matches!(
        DecoderSchedulePin::bind(&reader, [3; 32]),
        Err(Error::Binding)
    ));
    assert_eq!(
        schedule,
        DecoderSchedulePin::bind(&reader, [2; 32]).unwrap()
    );
    let first = ordinals[0];
    assert!(matches!(
        Bf16Projection::bind(&reader, [3; 32], RawGraph::Prefill, first),
        Err(Error::Binding)
    ));
    let query = Bf16Projection::bind(&reader, [2; 32], RawGraph::Prefill, first).unwrap();
    assert!(query.has_bias());
    assert_eq!(query.tile_count().unwrap(), 16);
    assert!(matches!(query.tile_pin(16), Err(Error::Shape)));
    let pin = query.tile_pin(9).unwrap();
    let other = Bf16Projection::bind(&reader, [2; 32], RawGraph::Prefill, ordinals[1]).unwrap();
    assert!(matches!(other.read_tile(pin), Err(Error::Binding)));
    let tile = query.read_tile(pin).unwrap();
    let (actual, q8) = tile.numeric();
    assert_eq!(actual, pin);
    let mut dot = 0i128;
    for (index, &word) in q8.iter().enumerate() {
        let row = 128 + index / DIMENSION;
        let column = 64 + index % DIMENSION;
        let expected = [256, 512, 1024, 2048, 128, 64][(row * 256 + column) % 6];
        assert_eq!(word, expected);
        if index < DIMENSION {
            dot += i128::from(word) * (index as i128 - 32);
        }
    }
    assert_eq!(dot, 9984);
    let plan = reader.inspect_idle().unwrap();
    let decode_ordinal = plan
        .parts()
        .final_custody
        .original
        .plan()
        .decode
        .operations
        .iter()
        .position(|op| op.operator == ModelOperator::Linear)
        .unwrap();
    drop(plan);
    let decode = Bf16Projection::bind(&reader, [2; 32], RawGraph::Decode, decode_ordinal).unwrap();
    assert!(decode.has_bias());
    assert!(matches!(decode.read_tile(pin), Err(Error::Binding)));
    assert_eq!(
        decode
            .read_tile(decode.tile_pin(9).unwrap())
            .unwrap()
            .numeric()
            .1,
        q8
    );
    let (source, capsule) = bf16::serial_tile_quote().unwrap();
    assert!(source >= 8 * DIMENSION * DIMENSION * size_of::<i64>());
    assert!(capsule < pllm_core::maverick_batch::ALLOCATION_CEILING);
}

#[test]
fn sealed_catalog_refuses_omission_reorder_and_wrong_pin_then_binds_all_originals() {
    let (host, ordinals) = sealed();
    assert_eq!(ordinals.len(), 8);
    let reader = host.0.claim_reader().unwrap();
    let before = host
        .0
        .root
        .inspect_host()
        .unwrap()
        .parts()
        .final_custody
        .root
        .budget()
        .used_bytes();
    let mut reordered = ordinals.clone();
    reordered.swap(0, 1);
    for (pin, proposal) in [
        ([2; 32], &ordinals[..7]),
        ([2; 32], reordered.as_slice()),
        ([3; 32], ordinals.as_slice()),
    ] {
        assert!(matches!(
            join(&reader, pin, proposal),
            Err(JoinError::Source(Error::Binding))
        ));
        assert_eq!(
            host.0
                .root
                .inspect_host()
                .unwrap()
                .parts()
                .final_custody
                .root
                .budget()
                .used_bytes(),
            before
        );
    }
    let catalog = join(&reader, [2; 32], &ordinals).unwrap();
    assert_eq!(catalog.summary().originals, 8);
    assert_eq!(catalog.summary().unpartitioned_claims, 57);
    assert!(catalog.originals.matrices[..7]
        .iter()
        .all(|matrix| matrix.usage == Use::EightPositions));
    assert_eq!(catalog.originals.matrices[7].usage, Use::FinalPosition);
}

#[test]
fn sealed_generated_layer_catalog_has_no_native_publication_geometry() {
    use pllm_core::maverick_batch::{
        AllocationPlan, Error as CapsuleError, ALLOCATION_CEILING, BATCH_SIZE,
    };

    let (host, ordinals) = sealed();
    let reader = host.0.claim_reader().unwrap();
    let catalog = join(&reader, [2; 32], &ordinals).unwrap();
    let (head, layer) = catalog.originals.matrices.split_last().unwrap();
    assert_eq!(head.usage, Use::FinalPosition);
    assert_eq!(layer.len(), 7);
    for (original, shape) in layer.iter().zip([
        (256, 256),
        (128, 256),
        (128, 256),
        (256, 256),
        (128, 256),
        (128, 256),
        (256, 128),
    ]) {
        assert_eq!(original.usage, Use::EightPositions);
        assert_eq!((original.rows, original.columns), shape);
        assert_eq!(
            AllocationPlan::for_shape(
                shape.0 as usize,
                shape.1 as usize,
                BATCH_SIZE,
                ALLOCATION_CEILING,
            )
            .err(),
            Some(CapsuleError::Shape)
        );
    }
}

#[test]
fn sealed_layer_geometry_covers_all_originals_tiles_and_pairs_in_order() {
    let (host, ordinals) = sealed();
    let reader = host.0.claim_reader().unwrap();
    let prefill = join(&reader, [2; 32], &ordinals).unwrap();
    let layer = join_layer(&reader, [2; 32], 0, &ordinals[..7]).unwrap();
    assert_eq!(layer.body_dtype(), BodyDtype::IneligibleBf16);
    assert!(matches!(
        layer.fp8_projection(ordinals[0]),
        Err(Error::Binding)
    ));
    assert_eq!((layer.tile_count(), layer.batch_count()), (72, 288));
    let mut ordinal = 0;
    for (index, (rows, columns)) in [
        (256, 256),
        (128, 256),
        (128, 256),
        (256, 256),
        (128, 256),
        (128, 256),
        (256, 128),
    ]
    .into_iter()
    .enumerate()
    {
        let expected = &prefill.originals.matrices[index];
        for row in (0..rows).step_by(64) {
            for column in (0..columns).step_by(64) {
                for positions in [[0, 1], [2, 3], [4, 5], [6, 7]] {
                    let batch = layer.batch(ordinal).unwrap();
                    assert_eq!(batch.original.operation, expected.operation);
                    assert_eq!(batch.original.source, expected.source);
                    assert_eq!(
                        batch.tile,
                        CapsuleTile {
                            row,
                            column,
                            rows: 64,
                            columns: 64
                        }
                    );
                    assert_eq!(batch.positions, positions);
                    ordinal += 1;
                }
            }
        }
    }
    assert_eq!(ordinal, 288);
    assert!(matches!(
        layer.batch(ordinal),
        Err(JoinError::Planner(Refused::Order))
    ));
}

const FP8_BYTES: [u8; 6] = [0x01, 0x03, 0x38, 0xb0, 0xbc, 0x34];
const BF16_SCALES: [u16; 4] = [0x3f80, 0x4000, 0x4080, 0x4100];

fn coefficient_pattern(row: usize, column: usize) -> usize {
    ((row * 37 + column * 11) ^ (row / 3 + column / 5)) % FP8_BYTES.len()
}

pub(super) fn d32_fixture() -> (Fixture, Vec<u8>) {
    let mut config: serde_json::Value = serde_json::from_slice(LAYER_CONFIG).unwrap();
    config["quantization_config"] = serde_json::json!({
        "quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]
    });
    let config = serde_json::to_vec(&config).unwrap();
    let mut fixture = Fixture::from_config(&config);
    let descriptors = fixture.tensors.len() + 7;
    let capacity = fixture.tensors.last().unwrap().end as usize + 7 * 8;
    fixture.reserve_edit(descriptors, capacity).unwrap();
    fixture.recipe = "D32".into();
    let shard = &fixture.files[2].1;
    let data = 8 + u64::from_le_bytes(shard[..8].try_into().unwrap()) as usize;
    let ops = &fixture
        .seed
        .as_ref()
        .unwrap()
        .original
        .plan()
        .prefill
        .operations;
    let mut body = exact_vec(capacity).unwrap();
    // Append derived scales after all original tensors so there is no staging
    // vector or caller-supplied list of projection names.
    for tensor in &mut fixture.tensors {
        let begin = body.len() as u64;
        if ops.iter().any(|op| {
            op.operator == ModelOperator::Linear
                && op.attributes["weight"].as_str() == Some(&tensor.name)
        }) {
            let [rows, columns] = tensor.shape[..] else {
                panic!("expected a projection matrix");
            };
            tensor.dtype = "F8_E4M3".into();
            tensor.scale = Some(format!("{}.scale", tensor.name));
            for row in 0..rows {
                for column in 0..columns {
                    body.push(FP8_BYTES[coefficient_pattern(row, column)]);
                }
            }
        } else {
            body.extend_from_slice(
                &shard[data + tensor.begin as usize..data + tensor.end as usize],
            );
        }
        tensor.begin = begin;
        tensor.end = body.len() as u64;
    }
    let originals = fixture.tensors.len();
    for index in 0..originals {
        let tensor = &fixture.tensors[index];
        let Some(name) = tensor.scale.clone() else {
            continue;
        };
        let shape = vec![tensor.shape[0] / 128, tensor.shape[1] / 128];
        let begin = body.len() as u64;
        for word in &BF16_SCALES[..shape[0] * shape[1]] {
            body.extend_from_slice(&word.to_le_bytes());
        }
        fixture.tensors.push(Tensor {
            name,
            shape,
            dtype: "BF16".into(),
            begin,
            end: body.len() as u64,
            scale: None,
        });
    }
    assert_eq!(fixture.tensors.len(), descriptors);
    fixture.reemit(body).unwrap();
    (fixture, config)
}

pub(super) fn oracle_q8(row: usize, column: usize) -> i64 {
    // Exact rational E4M3FN numerator over 512, independent of import.
    let numerator = [1, 3, 512, -256, -768, 384][coefficient_pattern(row, column)];
    let scale = 1 << (2 * (row / 128) + column / 128);
    let twice_q8 = numerator * scale;
    twice_q8 / 2 + i64::from(twice_q8 % 4 == 3)
}

pub(super) fn oracle_bf16(dot: i64) -> u16 {
    if dot == 0 {
        return 0;
    }
    let magnitude = dot.unsigned_abs();
    let highest = magnitude.ilog2();
    let significand = if highest < 7 {
        magnitude << (7 - highest)
    } else {
        let denominator = 1 << (highest - 7);
        let quotient = magnitude / denominator;
        let remainder = magnitude % denominator;
        quotient
            + u64::from(
                remainder * 2 > denominator || (remainder * 2 == denominator && quotient % 2 == 1),
            )
    };
    (u16::from(dot < 0) << 15) | ((((highest + 111) * 128) as u16) + significand as u16 - 128)
}

#[test]
fn d32_sealed_projection_matches_exact_dense_integer_oracle_across_scale_boundaries() {
    use pllm_core::field_float::{
        window_linear::{BandScratch, LinearSession, QuantizedInput},
        Block128Geometry,
    };

    const AXIS: usize = 256;
    const P: i64 = 2_013_265_921;
    const H: i64 = (P - 1) / 2;
    let (fixture, config) = d32_fixture();
    let (host, ordinals) = seal_fixture(fixture, &config);
    let reader = host.0.claim_reader().unwrap();
    let layer = join_layer(&reader, [2; 32], 0, &ordinals[..7]).unwrap();
    assert_eq!(layer.body_dtype(), BodyDtype::BlockScaledE4m3Fn);
    assert!(matches!(
        layer.fp8_projection(ordinals[7]),
        Err(Error::Binding)
    ));
    let projection = layer.fp8_projection(ordinals[0]).unwrap();
    assert_eq!(projection.0.shape(), [AXIS, AXIS]);
    assert!(matches!(projection.tile(0, 65), Err(Error::Shape)));

    let geometry = Block128Geometry::new(AXIS, AXIS).unwrap();
    let record = layer.batch(0).unwrap().original;
    let grid = CapsuleGrid::new(record).unwrap();
    assert_eq!(grid.tile_count(), 16);
    let charged_bytes = || {
        host.0
            .root
            .inspect_host()
            .unwrap()
            .parts()
            .final_custody
            .root
            .budget()
            .used_bytes()
    };
    let baseline = charged_bytes();
    let tile = projection.tile(128, 128).unwrap();
    assert_eq!(
        charged_bytes() - baseline,
        TILE_CONTROL_BYTES + size_of::<OwnedExternalCharge>()
    );
    drop(tile);
    assert_eq!(charged_bytes(), baseline);

    // Work limits and privately staged scratch are also covered for this
    // clear test consumer, separately from each source window's own charge.
    let numeric_work = LinearSession::required_work(geometry).unwrap();
    let numeric_scratch = {
        let inspection = reader.inspect_idle().unwrap();
        admit_reader(
            &inspection.parts(),
            layout_sum([
                4 * size_of::<[u32; AXIS]>(), // input, tentative/output, band input
                2 * size_of::<[u16; AXIS]>(), // BF16 input and output
                size_of::<[i64; AXIS]>(),     // independent dense result
                size_of::<[u32; DIMENSION]>(),
                size_of::<[i64; DIMENSION * DIMENSION]>(),
                16 * size_of::<LinearSession<'static, 'static>>(), // test control and moves
            ]),
            (numeric_work + 3 * AXIS) as u64,
        )
        .unwrap()
    };
    let input_bf16 = std::array::from_fn::<_, AXIS, _>(|j| [0x3f80, 0x3f00, 0xbf40, 0x3e80][j % 4]);
    let mut dense = [0; AXIS];
    for (row, output) in dense.iter_mut().enumerate() {
        let mut component_bound = 0;
        for column in 0..AXIS {
            let q8 = oracle_q8(row, column);
            let input = [256, 128, -192, 64][column % 4];
            let term = q8 * input;
            *output += term;
            component_bound += term.abs();
        }
        // Exact component certificate for this source and this BF16 input.
        assert!(component_bound <= H);
    }
    assert!(dense.iter().any(|&dot| dot > 0));
    assert!(dense.iter().any(|&dot| dot < 0));

    let mut input_words = [0; AXIS];
    let mut tentative = [0; AXIS];
    let mut field = [0; AXIS];
    let mut bf16 = [0; AXIS];
    let mut band_input = [0; AXIS];
    let mut sums = [0; DIMENSION];
    let mut coefficients = [0; DIMENSION * DIMENSION];
    let input = QuantizedInput::new(geometry, &input_bf16, &mut input_words, 3 * AXIS).unwrap();
    let mut session =
        LinearSession::new(&input, &mut tentative, &mut field, &mut bf16, numeric_work).unwrap();
    let mut ordinal = 0;
    for row in (0..AXIS).step_by(DIMENSION) {
        let mut band = session
            .band(
                geometry,
                &input,
                row,
                DIMENSION,
                BandScratch {
                    input: &mut band_input,
                    sums: &mut sums,
                    coefficients: &mut coefficients,
                },
            )
            .unwrap();
        for column in (0..AXIS).step_by(DIMENSION) {
            let batch = layer.batch(ordinal).unwrap();
            assert_eq!(batch.original.operation, record.operation);
            let tile = projection
                .tile(batch.tile.row as usize, batch.tile.column as usize)
                .unwrap();
            let (window, weights, scales) = tile.numeric();
            assert_eq!(scales, &[BF16_SCALES[2 * (row / 128) + column / 128]]);
            band = band.append_fp8(window, weights, scales).unwrap();
            ordinal += 4; // This clear matvec tests one input, without role or pair execution.
        }
        session = band.finish().unwrap();
    }
    assert_eq!(ordinal, grid.batch_count());
    let completed = session.finish().unwrap();
    for (row, dot) in dense.into_iter().enumerate() {
        assert_eq!(
            completed.field[row],
            dot.rem_euclid(P) as u32,
            "field row {row}"
        );
        assert_eq!(completed.bf16[row], oracle_bf16(dot), "BF16 row {row}");
    }
    drop(input);
    drop(numeric_scratch);
}

#[test]
fn d31_manifest_cannot_bind_d32_fp8_payload() {
    let (mut fixture, _) = d32_fixture();
    fixture.recipe = "D31".into();
    assert!(matches!(fixture.with_expected(|_| ()), Err(Error::Binding)));
}

#[test]
fn layer_proposal_must_cover_its_body_and_cannot_substitute_the_tied_head() {
    let (host, ordinals) = sealed();
    let reader = host.0.claim_reader().unwrap();
    let charged_bytes = || {
        host.0
            .root
            .inspect_host()
            .unwrap()
            .parts()
            .final_custody
            .root
            .budget()
            .used_bytes()
    };
    let before = charged_bytes();
    let projection = &ordinals[..7];
    let mut reordered = projection.to_vec();
    reordered.swap(0, 1);
    let mut substituted = projection.to_vec();
    substituted[0] = ordinals[7];
    for (layer, pin, proposal) in [
        (0, [2; 32], &projection[..6]),
        (0, [2; 32], reordered.as_slice()),
        (0, [2; 32], substituted.as_slice()),
        (0, [2; 32], ordinals.as_slice()),
        (1, [2; 32], projection),
        (9, [2; 32], &[]),
        (0, [3; 32], projection),
    ] {
        assert!(matches!(
            join_layer(&reader, pin, layer, proposal),
            Err(JoinError::Source(Error::Binding))
        ));
        assert_eq!(charged_bytes(), before);
    }
    let operations = reader
        .inspect_idle()
        .unwrap()
        .parts()
        .final_custody
        .original
        .plan()
        .prefill
        .operations
        .len();
    let layer = join_layer(&reader, [2; 32], 0, projection).unwrap();
    assert_eq!(
        charged_bytes() - before,
        demand(operations).unwrap().0 + size_of::<OwnedExternalCharge>()
    );
    drop(layer);
    assert_eq!(charged_bytes(), before);
}

#[test]
fn capsule_grid_rejects_edges_head_and_overflow_without_padding() {
    let mut original = OriginalMatrix {
        operation: [1; 32],
        source: [2; 32],
        rows: 64,
        columns: 192,
        usage: Use::EightPositions,
    };
    let grid = CapsuleGrid::new(&original).unwrap();
    assert_eq!((grid.tile_count(), grid.batch_count()), (3, 12));
    let (tile, positions) = grid.batch(11).unwrap();
    assert_eq!((tile.row, tile.column, positions), (0, 128, [6, 7]));
    assert_eq!(grid.batch(12), Err(Refused::Order));
    for (rows, columns) in [(0, 64), (64, 0), (63, 64), (64, 65), (128, 129)] {
        original.rows = rows;
        original.columns = columns;
        assert_eq!(CapsuleGrid::new(&original).err(), Some(Refused::Geometry));
    }
    original.rows = u64::MAX - 63;
    original.columns = original.rows;
    assert_eq!(CapsuleGrid::new(&original).err(), Some(Refused::Overflow));
    original.rows = 128;
    original.columns = 64;
    original.usage = Use::FinalPosition;
    assert_eq!(CapsuleGrid::new(&original).err(), Some(Refused::Geometry));
}

#[test]
fn exact_original_work_publishes_all_one_short_releases_staging() {
    for short in [false, true] {
        let (host, ordinals) = sealed();
        let reader = host.0.claim_reader().unwrap();
        let inspection = host.0.root.inspect_host().unwrap();
        let parts = inspection.parts();
        let original = &parts.final_custody.original;
        let limits = parts.companion.limits;
        let root = &parts.final_custody.root;
        let tensors = parts.physical.inventory.tensors.len() as u64;
        let (_, body_work) = demand(original.plan().prefill.operations.len()).unwrap();
        let weight_work = 7 + tensors * 1025 + 128;
        let required = ENTRY_WORK + body_work + ordinals.len() as u64 * weight_work;
        let bootstrap = original.lower_bootstrap_bytes(limits).unwrap();
        let sibling = original
            .lower(
                root.charge_external(bootstrap).unwrap(),
                original.workload(),
                limits,
            )
            .unwrap();
        let fill = limits.max_work - sibling.resources().prepaid_work - required + u64::from(short);
        original
            .prepay_primitive_work(&parts.final_custody.controller, fill)
            .unwrap();
        let before = root.budget().used_bytes();
        drop(inspection);

        let result = join(&reader, [2; 32], &ordinals);
        if short {
            assert!(matches!(result, Err(JoinError::Source(Error::Bounds))));
        } else {
            assert_eq!(result.unwrap().summary().originals, 8);
        }
        assert_eq!(
            host.0
                .root
                .inspect_host()
                .unwrap()
                .parts()
                .final_custody
                .root
                .budget()
                .used_bytes(),
            before
        );
    }
}

#[test]
fn equal_pins_do_not_substitute_readers_and_tied_weight_keeps_operation_identity() {
    let (host, ordinals) = sealed();
    let (other, _) = sealed();
    let reader = host.0.claim_reader().unwrap();
    let foreign = other.0.claim_reader().unwrap();
    let head = reader.weight(RawGraph::Prefill, ordinals[7]).unwrap();
    assert!(matches!(
        bind_tensor(&foreign, &head, [1; 32], Use::FinalPosition),
        Err(Error::Binding)
    ));

    let lookup = {
        let inspection = reader.inspect_idle().unwrap();
        inspection
            .parts()
            .final_custody
            .original
            .plan()
            .prefill
            .operations
            .iter()
            .position(|op| op.operator == ModelOperator::TokenLookup)
            .unwrap()
    };
    let embedding = reader.weight(RawGraph::Prefill, lookup).unwrap();
    assert_eq!(head.tensor, embedding.tensor);
    assert_ne!(
        operation_digest([1; 32], head.operation),
        operation_digest([1; 32], embedding.operation)
    );
    assert!(matches!(
        bind_tensor(&reader, &embedding, [1; 32], Use::FinalPosition),
        Err(Error::Binding)
    ));
}

#[test]
fn wrong_scale_with_identical_shape_and_extent_refuses() {
    let dtype = raw::RawScalarType::Bf16Le;
    let mut scale = ExpectedTensor {
        name: "decoy".into(),
        file: 2,
        dtype,
        shape: [2, 1],
        rank: 2,
        begin: 0,
        end: 4,
        scale: None,
        scale_index: None,
    };
    let weight = ExpectedTensor {
        name: "weight".into(),
        file: 2,
        dtype: raw::RawScalarType::E4m3Fn,
        shape: [256, 128],
        rank: 2,
        begin: 4,
        end: 32772,
        scale: Some("approved".into()),
        scale_index: Some(0),
    };
    assert!(matches!(check_scale(&weight, &scale), Err(Error::Binding)));
    scale.name = "approved".into();
    check_scale(&weight, &scale).unwrap();
}
