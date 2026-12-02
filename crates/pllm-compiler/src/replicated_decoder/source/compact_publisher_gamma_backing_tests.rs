//! Compare only the retained `i64` coefficient subterm.

use super::{
    Error, WeightMode, bounded_add, program, seeded_mul, shape_product_callback, size_of,
};
use pllm_models::{DecoderGraph, DecoderMode, DecoderPlan, ModelOperation, ModelOperator as Op};
use serde_json::{Value, json};
use std::collections::BTreeSet;

// Same string-attribute occurrences and last-axis width as the legacy census.
fn legacy_geometry(plan: &DecoderPlan) -> Result<(usize, usize), Error> {
    plan.prefill.operations.iter().try_fold(
        (0, 1usize),
        |(records, width), op| {
            let last = *op.output_shape.last().ok_or(Error::Binding)?;
            let last = usize::try_from(last).map_err(|_| Error::Bounds)?;
            let occurrences = ["weight", "bias"]
                .into_iter()
                .filter(|key| op.attributes.get(*key).and_then(Value::as_str).is_some())
                .count();
            Ok((bounded_add(records, occurrences)?, width.max(last)))
        },
    )
}

fn legacy_gamma_bytes(records: usize, width: usize) -> Result<usize, Error> {
    seeded_mul(seeded_mul(records, width)?, size_of::<i64>())
}

// Same membership as compact_build_body!: distinct string RMS weight keys.
fn gamma_keys(plan: &DecoderPlan) -> Result<BTreeSet<&str>, Error> {
    plan.prefill
        .operations
        .iter()
        .filter(|op| op.operator == Op::RmsNorm)
        .map(|op| op.attributes["weight"].as_str().ok_or(Error::Binding))
        .collect()
}

fn coefficient_bytes<'a>(shapes: impl IntoIterator<Item = &'a [usize]>) -> Result<usize, Error> {
    let lanes = shapes.into_iter().try_fold(0, |sum, shape| {
        bounded_add(sum, shape.iter().try_fold(1, shape_product_callback())?)
    })?;
    seeded_mul(lanes, size_of::<i64>())
}

fn synthetic_plan(bias: &str) -> DecoderPlan {
    let op = |id: &str, operator, input: &str, width, attributes| ModelOperation {
        id: id.into(),
        operator,
        layer: None,
        state_kind: None,
        inputs: vec![input.into()],
        output_shape: vec![11, width],
        attributes,
    };
    let graph = DecoderGraph {
        mode: DecoderMode::Prefill,
        batch: 1,
        query_sequence: 11,
        maximum_key_sequence: 11,
        operations: vec![
            op("rms_a", Op::RmsNorm, "input", 2, json!({"weight": "gamma"})),
            op("rms_b", Op::RmsNorm, "rms_a", 2, json!({"weight": "gamma"})),
            op(
                "linear",
                Op::Linear,
                "rms_a",
                7,
                json!({"weight": "linear", "bias": bias}),
            ),
            op("head", Op::OutputHead, "linear", 3, json!({"weight": "head"})),
        ],
        state_inputs: vec![],
        state_outputs: vec![],
        output: "head".into(),
    };
    DecoderPlan {
        schema_version: "test".into(),
        model_family: "test".into(),
        adapter: "test".into(),
        config_digest: pllm_types::Digest::from_sha256([0; 32]),
        transformations: vec![],
        prefill: graph.clone(),
        decode: graph,
        token_feedback: false,
    }
}

#[test]
fn retained_gamma_depends_on_final_shape_not_census_or_rms_occurrences() {
    for (bias, gamma_width, bytes) in [("gamma", 7, 56), ("distinct", 2, 16)] {
        let plan = synthetic_plan(bias);
        let (shapes, _) = program::source_shapes_from_plan(&plan, WeightMode::Public).unwrap();
        let (records, width) = legacy_geometry(&plan).unwrap();
        // Non-last dimension is 11, but legacy width is the maximum last dimension.
        assert_eq!((records, width), (5, 7));
        assert_eq!(legacy_gamma_bytes(records, width), Ok(280));
        assert_eq!(
            plan.prefill.operations.iter().filter(|op| op.operator == Op::RmsNorm).count(),
            2,
        );
        let gamma = gamma_keys(&plan).unwrap();
        assert_eq!(gamma, BTreeSet::from(["gamma"]));
        assert_eq!(shapes["gamma"], [gamma_width]);
        assert_eq!(shapes[bias], [7]);
        assert_eq!(
            coefficient_bytes(gamma.iter().map(|key| shapes[*key].as_slice())),
            Ok(bytes),
        );
    }

    // A later bias overwrites the RMS shape; a later RMS weight instead
    // rejects the conflicting shape already written by the bias.
    let mut reversed = synthetic_plan("gamma");
    reversed.prefill.operations.swap(1, 2);
    assert_eq!(
        program::source_shapes_from_plan(&reversed, WeightMode::Public),
        Err("conflicting replicated source shape".into()),
    );
}

#[test]
fn retained_gamma_arithmetic_rejects_overflow() {
    assert_eq!(legacy_gamma_bytes(2, usize::MAX), Err(Error::Bounds));
    let too_many_lanes = usize::MAX / size_of::<i64>() + 1;
    assert_eq!(legacy_gamma_bytes(1, too_many_lanes), Err(Error::Bounds));
    assert_eq!(coefficient_bytes([&[usize::MAX, 2][..]]), Err(Error::Bounds));
    assert_eq!(coefficient_bytes([&[usize::MAX][..], &[1][..]]), Err(Error::Bounds));
    assert_eq!(coefficient_bytes([&[too_many_lanes][..]]), Err(Error::Bounds));
}

#[test]
fn pinned_qwen_retained_gamma_vs_legacy_coefficient_subterm() {
    let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
    let plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
    let (shapes, _) = program::source_shapes_from_plan(&plan, WeightMode::Public).unwrap();
    let gamma = gamma_keys(&plan).unwrap();
    assert_eq!(gamma.len(), 49);
    assert!(gamma.iter().all(|key| shapes[*key] == [896]));
    assert_eq!(
        coefficient_bytes(gamma.iter().map(|key| shapes[*key].as_slice())),
        Ok(49 * 896 * 8),
    );
    let (records, width) = legacy_geometry(&plan).unwrap();
    assert_eq!((records, width), (291, 151_936));
    assert_eq!(legacy_gamma_bytes(records, width), Ok(291 * 151_936 * 8));
}
