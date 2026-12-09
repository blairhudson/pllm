//! Installed FixedTryProof / typed scalar-debit encode-to-hash census.
//!
//! Occurrences and semantic byte extents ONLY: no Unit1 weights, new tariff,
//! funding, peak storage, native traffic, SHA internals, or writer work.
//! Entry assumes successful ordered-frame validation, writer/scan setup and
//! encoded allocation. Zero-fill extent is included; setup/allocation failure,
//! row-proof classification, error String/propagation, cleanup and finalization
//! are excluded. A hash call is one call on the encoded frame, never per lane.
//!
//! Ordinary BlockScan's singleton dispatch/forwarding, row closes, consuming
//! inner-block finish/push and successor construction are counted separately.
//! Final outer BlockScan::finish is AFTER writer and outside this region.
//! No norm-append-failure model: valid ordered singleton inputs plus admitted
//! geometry and Q18 bounds do not demonstrate a reachable such failure.
//! Corrupt internal scan state, allocator failure and terminal validation are
//! not silently assigned the successful block-transition counts.
use super::*;

const Q: &str = "model.layers.0.self_attn.q_proj.weight";

#[derive(Clone, Copy, Debug)]
struct Geometry {
    rows: usize,
    columns: usize,
    block_rows: Option<usize>,
    row_bounds: bool,
}

#[derive(Clone, Copy, Debug)]
enum Reach {
    Hash,
    // Zero-based failing lane. Encoder refuses BEFORE norm dispatch.
    Encode(usize),
    // Successful encoder and norm append, refused BEFORE store/row arithmetic.
    Range(usize),
    // Same encode/hash region as success; prepay refuses only afterwards.
    WriterDebit,
}

#[derive(Debug, PartialEq, Eq)]
struct Events {
    zero_fill_bytes: usize,
    fixed_splits: usize,
    encoder_attempts: usize,
    encoder_successes: usize,
    norm_option_dispatches: usize,
    norm_singleton_calls: usize,
    norm_loop_iterations: usize,
    adapter_appends: usize,
    norm_row_closes: usize,
    block_finishes: usize,
    block_pushes: usize,
    successor_constructions: usize,
    range_checks: usize,
    stores: usize,
    store_bytes: usize,
    row_updates: usize,
    row_closes: usize,
    sha_calls: usize,
    sha_bytes: usize,
}

// None means unsupported/overflowing census inputs, not an importer refusal.
// Frame length in WORDS; offset also in words, never confused with raw bytes.
fn census(g: Geometry, offset: usize, words: usize, reach: Reach) -> Option<Events> {
    let total = g.rows.checked_mul(g.columns)?;
    let end = offset.checked_add(words)?;
    if g.rows == 0 || g.columns == 0 || words == 0 || words > 4096 || end > total {
        return None;
    }
    let (attempts, encoded, stored, hashed) = match reach {
        Reach::Hash | Reach::WriterDebit => (words, words, words, true),
        Reach::Encode(i) if i < words => (i.checked_add(1)?, i, i, false),
        Reach::Range(i) if i < words => (i.checked_add(1)?, i.checked_add(1)?, i, false),
        _ => return None,
    };
    let norm_end = offset.checked_add(encoded)?;
    let stored_end = offset.checked_add(stored)?;
    let closes = |end: usize| (end / g.columns).checked_sub(offset / g.columns);
    let (norms, norm_rows, blocks, successors) = match g.block_rows {
        None => (0, 0, 0, 0),
        Some(0) => return None,
        Some(rows) => {
            let width = rows.checked_mul(g.columns)?;
            let regular = (norm_end / width).checked_sub(offset / width)?;
            // Last block can be shorter; count its final boundary once.
            let partial_final = usize::from(norm_end == total && total % width != 0);
            let blocks = regular.checked_add(partial_final)?;
            let successors = blocks.checked_sub(usize::from(norm_end == total && encoded != 0))?;
            (encoded, closes(norm_end)?, blocks, successors)
        }
    };
    Some(Events {
        zero_fill_bytes: words.checked_mul(8)?,
        fixed_splits: attempts,
        encoder_attempts: attempts,
        encoder_successes: encoded,
        norm_option_dispatches: encoded,
        norm_singleton_calls: norms,
        norm_loop_iterations: norms,
        adapter_appends: norms,
        norm_row_closes: norm_rows,
        block_finishes: blocks,
        block_pushes: blocks,
        successor_constructions: successors,
        range_checks: encoded,
        stores: stored,
        store_bytes: stored.checked_mul(8)?,
        row_updates: if g.row_bounds { stored } else { 0 },
        row_closes: if g.row_bounds { closes(stored_end)? } else { 0 },
        sha_calls: usize::from(hashed),
        sha_bytes: if hashed { words.checked_mul(8)? } else { 0 },
    })
}

fn q_geometry() -> Geometry {
    use crate::replicated_decoder::program::source_entry::ingress::{
        SourceHeaderEntry, collected_header_probe::{self, Step},
    };

    // Same pending header as installed replay_publisher(96); don't construct
    // a publisher, start the directory, or collect any checkpoint bytes.
    let experiment = serde_json::to_vec(&serde_json::json!({
        "schema": "pllm.experiment.v1",
        "name": "compact-client",
        "pipeline": {
            "model": {"source": "original-tiny-source"},
            "components": {"linear": {
                "component": crate::replicated_decoder::sdk::PROTOCOL,
                "params": {
                    "weights": "public", "range_policy": "checked",
                    "max_abs_activation": 1, "storage": "compact"
                }
            }}
        },
        "deployment": {"kind": "local", "root": "."},
        "budget": {"requests": 1, "max_input_tokens": 4, "max_new_tokens": 2}
    })).unwrap();
    let config = br#"{"model_type":"qwen2","hidden_size":96,"intermediate_size":2,
        "num_hidden_layers":1,"num_attention_heads":48,"num_key_value_heads":1,
        "head_dim":2,"vocab_size":3,"tie_word_embeddings":false,"hidden_act":"silu",
        "attention_bias":true,"max_position_embeddings":64,"rope_theta":10000,
        "rms_norm_eps":0.000001,"attention_dropout":0.0,"use_sliding_window":false,
        "use_cache":true,"max_window_layers":1}"#;
    let _probe = collected_header_probe::Scope::arm();
    let header = SourceHeaderEntry::prepare_compact(
        &experiment, config, 4, 2, [1; 32], [2; 32], [3; 32],
    ).expect("admit installed replay geometry");
    assert_eq!(collected_header_probe::step(), Some(Step::ConstructPublisher));
    // Use the shared semantic emitter via its legacy query adapter: this
    // geometry-only fixture has no compact collector's funded query admission.
    let requests = source_norms::requests(&header.original().plan().prefill);
    header.directory().retire().expect("retire unstarted replay directory");
    let requests = requests.expect("discover admitted replay norm geometry");
    let &(rows, columns, block_rows) = requests.get(Q).expect("missing replay Q norm request");
    assert_eq!((rows, columns, block_rows), (96, 96, 2), "replay Q norm geometry changed");
    Geometry { rows, columns, block_rows: Some(block_rows), row_bounds: true }
}

#[test]
fn second_q_frame_independent_occurrences_and_failure_reach() {
    let g = q_geometry();
    let full = census(g, 4096, 4096, Reach::Hash).unwrap();
    // Independent literal oracle: rows 43..85 close; norm block boundaries
    // 4224, 4416, ..., 8064 (21), all followed by a successor.
    assert_eq!(full, Events {
        zero_fill_bytes: 32768, fixed_splits: 4096, encoder_attempts: 4096,
        encoder_successes: 4096, norm_option_dispatches: 4096,
        norm_singleton_calls: 4096, norm_loop_iterations: 4096,
        adapter_appends: 4096, norm_row_closes: 43,
        block_finishes: 21, block_pushes: 21, successor_constructions: 21,
        range_checks: 4096, stores: 4096, store_bytes: 32768,
        row_updates: 4096, row_closes: 43, sha_calls: 1, sha_bytes: 32768,
    });
    assert_eq!(census(g, 4096, 4096, Reach::WriterDebit), Some(full),
        "writer prepay refusal must not erase preceding full-frame hash");
    let nonfinite = census(g, 4096, 4096, Reach::Encode(4095)).unwrap();
    assert_eq!((nonfinite.zero_fill_bytes, nonfinite.encoder_attempts,
        nonfinite.encoder_successes, nonfinite.norm_singleton_calls,
        nonfinite.stores, nonfinite.sha_calls, nonfinite.sha_bytes),
        (32768, 4096, 4095, 4095, 4095, 0, 0));
    assert_eq!((nonfinite.row_closes, nonfinite.block_pushes,
        nonfinite.successor_constructions), (43, 21, 21));
    let range = census(g, 4096, 4096, Reach::Range(4095)).unwrap();
    assert_eq!((range.encoder_successes, range.norm_singleton_calls,
        range.range_checks, range.stores, range.sha_bytes), (4096, 4096, 4096, 4095, 0));
}

#[test]
fn first_boundary_final_partial_block_and_absent_norm_cases() {
    let g = q_geometry();
    for (offset, words, rows, blocks, successors) in [
        (0, 4096, 42, 21, 21), (8192, 1024, 11, 6, 5),
        (191, 1, 1, 1, 1), (9215, 1, 1, 1, 0),
    ] {
        let e = census(g, offset, words, Reach::Hash).unwrap();
        assert_eq!((e.row_closes, e.norm_row_closes, e.block_finishes,
            e.block_pushes, e.successor_constructions), (rows, rows, blocks, blocks, successors));
    }
    // On a boundary lane, failed conversion does NOT close a block. Range
    // refusal DOES close it (and acquire successor), but does not store/close
    // the public row. These two failures cannot share one generic cutoff.
    let before = census(g, 191, 1, Reach::Encode(0)).unwrap();
    let after = census(g, 191, 1, Reach::Range(0)).unwrap();
    assert_eq!((before.block_pushes, before.norm_singleton_calls), (0, 0));
    assert_eq!((after.block_pushes, after.successor_constructions,
        after.row_closes, after.stores), (1, 1, 0, 0));
    let partial = Geometry { rows: 5, columns: 3, block_rows: Some(2), row_bounds: true };
    let tail = census(partial, 12, 3, Reach::Hash).unwrap();
    assert_eq!((tail.block_pushes, tail.successor_constructions, tail.row_closes), (1, 0, 1));
    let absent = census(Geometry { block_rows: None, row_bounds: false, ..g },
        4096, 4096, Reach::Hash).unwrap();
    assert_eq!((absent.norm_option_dispatches, absent.norm_singleton_calls,
        absent.block_finishes, absent.row_updates, absent.sha_bytes), (4096, 0, 0, 0, 32768));
    for (geometry, offset, words) in [
        (g, usize::MAX, 1), (g, 0, 4097), (g, 0, 0),
        (Geometry { columns: usize::MAX, ..g }, 0, 1),
        (Geometry { block_rows: Some(0), ..g }, 0, 1),
        (Geometry { block_rows: Some(usize::MAX), ..g }, 0, 1),
    ] {
        assert!(census(geometry, offset, words, Reach::Hash).is_none());
    }
    assert!(census(g, 0, 1, Reach::Range(1)).is_none());
}

// Exercise the actual macro kernel, not a duplicate encoder/norm loop.
// Inline public values avoid file I/O; this is NOT an installed permit/ledger
// fixture. Scalar-debit reach is independently pinned to its real source below.
fn kernel(pending: &mut Pending, offset: usize, bytes: &[u8]) -> Result<(), String> {
    let key = Q;
    let observe = |path| assert_eq!(path, InstalledRowPath::FixedProven);
    append_frame!([fixed_proof, observe], [map], pending, key, offset, bytes);
    Ok(())
}

fn pending(g: Geometry) -> Pending {
    let n = g.rows * g.columns;
    let mut norms = SourceNorms::new();
    let mut scan = source_norms::BlockScan::new(g.rows, g.columns, g.block_rows.unwrap()).unwrap();
    for offset in 0..n { scan.append(offset, &[0]).unwrap(); }
    let record = scan.finish().unwrap();
    assert_eq!(record.serialized_block_count(), 48);
    norms.insert(Q.into(), record);
    Pending {
        tensors: vec![(Q.into(), SourceTensor { shape: vec![g.rows, g.columns],
            lower: 0, upper: 0, digest: Sha256::digest(vec![0u8; n * 8]).into(),
            public_q18: Some(vec![0; n]), row_l1: Some(0), row_squared_norm: Some(0),
            row_l1_squared_sum: Some(0) })],
        cursor: 0, offset: 0, writer: None, i64le: None, hash: Sha256::new(), files: BTreeMap::new(),
        row_sum: 0, row_l1: 0, row_square_sum: 0, row_squared_norm: 0,
        row_l1_squared_sum: 0, binding: [0; 32], norm_scan: None, directory: None,
        norm_state: NormImportState { norms: ImportNorms::Legacy(norms), sponsor: None },
        norm_entry: None,
    }
}

#[test]
fn actual_fixed_macro_nonfinite_and_range_fail_on_opposite_sides_of_norm_append() {
    let g = q_geometry();
    for (last, diagnostic, appended) in [
        (f32::INFINITY, "replicated Q18 source range", 4095),
        (1.0 / 262144.0, "public source coefficient/range differs", 4096),
    ] {
        let mut p = pending(g);
        kernel(&mut p, 0, &[0; 16384]).unwrap();
        // Installed Q is file-backed, not an inline public coefficient list.
        // Keep frame-one scan/hash setup without file I/O, then remove the
        // independent equality predicate: +1 must trip upper range alone.
        p.tensors[0].1.public_q18 = None;
        assert!(p.tensors[0].1.public_q18.is_none(),
            "installed Q fixture must have no inline coefficients");
        assert_eq!((p.tensors[0].1.lower, p.tensors[0].1.upper), (0, 0));
        let mut bytes = vec![0; 16384];
        bytes[16380..].copy_from_slice(&last.to_le_bytes());
        let visits = super::super::source::fixed_lane_visits_for_tests();
        assert_eq!(kernel(&mut p, 4096, &bytes).unwrap_err(), diagnostic);
        assert_eq!(super::super::source::fixed_lane_visits_for_tests() - visits, 4096);
        assert_eq!(p.offset, 4096, "frame offset commits only after hash and writer");
        assert_eq!(p.hash.clone().finalize(), Sha256::digest(vec![0u8; 32768]),
            "failed word loop must not hash even its successfully stored prefix");
        // Real ordinary scanner must now accept precisely the remaining offset.
        // Finish verifies the changed range-refused value WAS appended.
        let scan = p.norm_scan.as_mut().unwrap();
        let next = 4096 + appended;
        for offset in next..9216 { scan.append(offset, &[0]).unwrap(); }
        let actual = p.norm_scan.take().unwrap().finish().unwrap();
        assert_eq!(actual == p.norm_state.norms.map()[Q], appended == 4095);
    }
    let mut p = pending(g);
    for (offset, words) in [(0, 4096), (4096, 4096), (8192, 1024)] {
        let visits = super::super::source::fixed_lane_visits_for_tests();
        kernel(&mut p, offset, &vec![0; words * 4]).unwrap();
        assert_eq!(super::super::source::fixed_lane_visits_for_tests() - visits, words);
        if offset == 4096 {
            assert_eq!(p.hash.clone().finalize(), Sha256::digest(vec![0u8; 65536]));
        }
    }
    assert_eq!((p.cursor, p.offset, p.norm_scan.is_none()), (1, 0, true));
}

fn between<'a>(source: &'a str, start: &str, end: &str) -> &'a str {
    source.split_once(start).unwrap_or_else(|| panic!("census start missing: {start}")).1
        .split_once(end).unwrap_or_else(|| panic!("census end missing: {end}")).0
}

#[test]
fn borrowed_selector_preserves_fixed_row_fallbacks_and_direct_array_store() {
    let public = include_str!("public_source.rs");
    let selector = between(public, "    (borrowed_proof, $observe:ident;", "\n    };\n}");
    assert_eq!(selector.matches("RowProof::classify($tensor, &$pending.cursor)").count(), 1);
    assert!(selector.contains("match RowProof::classify($tensor, &$pending.cursor) {"));
    assert!(selector.contains("Some(_proof) => {"));
    assert!(selector.contains(concat!(
        "$observe(InstalledRowPath::BorrowedPlainFallback);\n",
        "                    append_fixed_words!(plain; $pending, $tensor, $encoded, $offset, $bytes);")));
    assert!(selector.contains(concat!(
        "None => {\n",
        "                $observe(InstalledRowPath::BorrowedCheckedFallback);\n",
        "                append_fixed_words!(checked; $pending, $tensor, $encoded, $offset, $bytes);")));
    let borrowed = between(public, "macro_rules! append_borrowed_frame_words {\n",
        "\nmacro_rules! append_frame_words");
    assert!(borrowed.contains("super::source::encode_q18_fixed_word!(*raw,"));
    assert!(borrowed.contains(concat!(
        "return Err(\"public source coefficient/range differs\".into());\n",
        "            }\n",
        "            *out = value.to_le_bytes();\n",
        "            append_frame_row_effects!(plain;")));
    assert_eq!(borrowed.matches("*out = value.to_le_bytes();").count(), 1);
    assert!(!borrowed.contains("copy_from_slice"));
}

#[test]
fn narrow_source_pins_keep_installed_kernel_order_and_ordinary_norm_scope() {
    let public = include_str!("public_source.rs");
    let source = include_str!("source.rs");
    let norms = include_str!("source_norms.rs");
    let frame = between(public, "macro_rules! append_frame {\n", "\nimpl PublicSourceImport");
    let encode_to_writer = between(frame, "        let mut encoded =", "        $pending.offset +=");
    assert_eq!(encode_to_writer, concat!(
        " vec_zero::<u8>($bytes.len() * 2).map_err(|e| e.to_string())?;\n",
        "        #[cfg(test)]\n",
        "        replay_frame_scratch_quote::observe($pending.cursor, $offset, $bytes.len(), &encoded);\n",
        "        append_frame_words!($($arithmetic)+; $pending, tensor, encoded, $offset, $bytes);\n",
        "        $pending.hash.update(&encoded);\n",
        "        #[cfg(test)]\n",
        "        replay_frame_digest_quote::observe($pending.cursor, $offset, encoded.len(), &$pending.hash);\n",
        "        write_frame_writer!($($writer $(, $debit)?)?; $pending, tensor, count, encoded);\n"),
        "encode/hash region changed: allocation, loop, one full hash, writer, offset must stay ordered");
    assert_eq!(frame.matches("$pending.hash.update(").count(), 1, "hash must be once per frame");
    let fixed = between(public, "macro_rules! append_fixed_words {\n", "\nmacro_rules! append_frame_words");
    assert!(fixed.contains("let (raw, rest) = input.split_first_chunk::<4>().ok_or(\"invalid float32 source word\")?;"));
    assert!(fixed.contains("append_frame_word_loop!(word $arithmetic; $pending, $tensor, $offset, i, raw, out, super::source::encode_q18_fixed);"),
        "fixed replay must share ordinary word body, not a parallel implementation");
    assert_eq!(between(fixed, "        let mut input = $bytes;\n", "\n    };"),
        concat!(
            "        for (i, out) in $encoded.chunks_exact_mut(8).enumerate() {\n",
            "            let (raw, rest) = input.split_first_chunk::<4>().ok_or(\"invalid float32 source word\")?;\n",
            "            input = rest;\n",
            "            append_frame_word_loop!(word $arithmetic; $pending, $tensor, $offset, i, raw, out, super::source::encode_q18_fixed);\n",
            "        }"), "fixed-lane loop scope/body changed; revisit split/encode occurrence counts");
    assert!(public.contains(concat!(
        "$observe(InstalledRowPath::FixedProven);\n",
        "            append_fixed_words!(plain; $pending, $tensor, $encoded, $offset, $bytes);")),
        "FixedTryProof proven path must use fixed lanes and plain row arithmetic");
    let word = between(public, "    (word $arithmetic:ident;", "\n#[cfg(test)]\nmacro_rules! append_fixed_words");
    assert!(word.contains(concat!(
        "super::source::encode_and_append_norm!(value, $raw, $encoder,\n",
        "                scan, &mut $pending.norm_scan, $offset, $i, append, |e| e.to_string());\n",
        "            if value < $tensor.lower")), "norm append must precede range check");
    assert!(word.contains(concat!(
        "return Err(\"public source coefficient/range differs\".into());\n",
        "            }\n",
        "            $out.copy_from_slice(&value.to_le_bytes());")), "store must follow successful range check");
    assert!(word.contains("if ($offset + $i + 1) % $tensor.shape[1] == 0 {"),
        "public row closes must use global word offset and source column count");
    assert_eq!(word.matches("$out.copy_from_slice(").count(), 1, "one eight-byte store per accepted lane");
    assert!(source.contains(concat!(
        "let scaled = value * ONE as f32;\n",
        "            if !scaled.is_finite() || scaled.abs() > (1u64 << 40) as f32 {\n",
        "                return Err($range);\n",
        "            }\n",
        "            scaled as i64")), "numeric conversion refusal domain changed");
    let encode = between(source, "     $offset:ident, $i:ident, $norm_append:ident, $norm_error:expr) => {\n", "\n    };\n}");
    assert_eq!(encode.trim(), concat!(
        "let $value = $encode($raw)?;\n",
        "        if let Some($scan) = $norms {\n",
        "            $scan.$norm_append($offset + $i, std::slice::from_ref(&$value))\n",
        "                .map_err($norm_error)?;\n",
        "        }"), "encode failure precedes singleton norm dispatch; no batched norm call");
    let installed = between(public, "    pub(super) fn append_installed_for_replay(", "\n    #[cfg(test)]");
    assert!(installed.contains(concat!(
        "CollectedReplayRows::FixedTryProof => {\n",
        "                append_frame!([fixed_proof, observe], [map], pending, key, offset, bytes);")));
    assert!(installed.contains(concat!(
        "assert_eq!((key, offset, pending.offset, bytes.len()), (target, 4096, 4096, 16_384));\n",
        "                    assert!(pending.writer.is_some());\n",
        "                    assert!(pending.tensors[pending.cursor].1.shape.iter().product::<usize>() > 8192);\n",
        "                    append_frame!([fixed_proof, observe], [map], pending, key, offset, bytes, [write_typed, debit]);")),
        "scalar debit fixture no longer selects same full second-frame fixed-word kernel");
    assert!(public.contains(concat!(
        "$debit.prepay($encoded.len()).map_err(|_| String::new())?;\n",
        "            )?\n",
        "            let result = writer.$append(&$encoded);")), "writer debit must precede write, not hash");
    assert!(norms.contains("emit_block_append!(append, new, ordinary);"),
        "installed append must remain ordinary BlockScan, not exact/generated/segment");
    let append = between(norms, "macro_rules! emit_block_append {\n", "\n#[cfg(test)]");
    assert!(append.contains(concat!(
        "block_append_values!($mode, pending, local, values, count);\n",
        "            pending.offset += count;\n",
        "            values = &values[count..];\n",
        "            if local + count == rows * pending.columns {\n",
        "                block_advance!($mode, pending, $new, first_row, rows);")),
        "singleton append must forward once, then finish boundary block");
    let forwarding = between(norms,
        "    ($mode:ident, $pending:ident, $new:ident, $first_row:ident, $rows:ident) => {\n",
        "    ($mode:ident, $scan:ident, $pending:ident, $new:ident, $first_row:ident, $rows:ident");
    assert_eq!(forwarding, concat!(
        "        block_advance!($mode, MatrixScan, $pending, $new, $first_row, $rows);\n",
        "    };\n"),
        "ordinary block advance must forward exactly once to MatrixScan");
    let advance = between(norms,
        "    ($mode:ident, $scan:ident, $pending:ident, $new:ident, $first_row:ident, $rows:ident\n        $(, $before_successor:ident)?) => {\n",
        "\n    };\n}\n");
    assert_eq!(advance, concat!(
        "        block_complete!($mode, $pending);\n",
        "        let next = $first_row + $rows;\n",
        "        if next < $pending.rows {\n",
        "            $($before_successor(&$pending.blocks)?;)?\n",
        "            $pending.scan = Some($scan::$new(\n",
        "                ($pending.rows - next).min($pending.block_rows),\n",
        "                $pending.columns,\n",
        "            )?);\n",
        "        }"),
        "block finish/push must precede exactly one conditional successor construction");
    let complete = between(norms, "    ($mode:ident, $pending:ident) => {\n        let record", "\n// Lexical selection only:");
    assert!(complete.starts_with(concat!(
        " = $pending.scan.take().ok_or(Error::Binding)?.finish()?;\n",
        "        block_push_guard!($mode, $pending);\n",
        "        $pending.blocks.push(Block {")), "one consuming inner finish and one push per block");
}
