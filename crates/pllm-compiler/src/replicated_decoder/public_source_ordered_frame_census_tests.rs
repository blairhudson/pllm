//! Non-debiting Unit1 shadow census, NOT a tariff, sponsor, permit or admission.
//!
//! Region: lookup projection through refusal selection / successful validation,
//! immediately BEFORE the writer predicate. No enclosing append-call boundary.
//! Each row names exposed logical slots, structural visits and operation
//! boundaries (one helper unit each, not a price for opaque interiors).
//! Content read extents cover shape words and both equal-length key strings;
//! comparison may read fewer bytes. No payload bytes are read here.
//!
//! Included handoff convention: lookup Option and borrowed-diagnostic Result,
//! checked-add Option, predicate bools, and borrowed refusal Result<(), &str>.
//! Borrow/loan, evaluated operand (including literals), and result are separate
//! logical slots, even where representations alias or registers could be reused.
//! Vec projections and dereferenced slice receivers are both represented.
//! Implicit compiler reborrows and opaque library temporaries are not expanded.
//! The count-capturing closure is supplied even when checked_add returns None;
//! only its Some-arm end/count comparison is conditional.
//! Refusal selection inventories a borrowed diagnostic operand plus its Result;
//! success inventories only the Result handoff. No error backing is priced.
//! Production's String construction, `?` propagation and return machinery are
//! NOT included. Neither are constructor/shape authentication, acquisition,
//! pricing/debit/transport, writer/hash, guard retirement/cleanup, or std/libc
//! interiors except the explicitly bounded shape/key content reads. Logical
//! slots are not allocator capacities, machine instructions, or measured traffic.
use super::*;

const PREFIX: &str = r#"        let (name, tensor) = $pending
            .tensors
            .get($pending.cursor)
            .ok_or("public source import is complete")?;
        let count = tensor.shape.iter().product::<usize>();
        if $key != name
            || $offset != $pending.offset
            || $bytes.is_empty()
            || $bytes.len() > 16384
            || $bytes.len() % 4 != 0
            || $offset
                .checked_add($bytes.len() / 4)
                .is_none_or(|end| end > count)
        {
            return Err("invalid ordered public source frame".into());
        }
"#;
const SUCCESSOR: &str = "        if $offset == 0 && tensor.public_q18.is_none() {\n";

// Exact validation expansion with only borrowed diagnostic handoff substituted.
// Source pin below checks this body too; not a second freely drifting oracle.
fn validation(pending: &Pending, key: &str, offset: usize, bytes: &[u8]) -> Result<(), &'static str> {
    let (name, tensor) = pending
        .tensors
        .get(pending.cursor)
        .ok_or("public source import is complete")?;
    let count = tensor.shape.iter().product::<usize>();
    if key != name
        || offset != pending.offset
        || bytes.is_empty()
        || bytes.len() > 16384
        || bytes.len() % 4 != 0
        || offset
            .checked_add(bytes.len() / 4)
            .is_none_or(|end| end > count)
    {
        return Err("invalid ordered public source frame");
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Site {
    Lookup, LookupHandoff, ShapeStart, ShapeWord, Key, Offset, Empty,
    Oversized, Alignment, Add, End, Select,
}

#[derive(Clone, Copy, Debug)]
struct Row {
    site: Site,
    helpers: usize,
    visits: usize,
    slots: usize,
    reads: usize,
}

fn sum(values: &[usize]) -> Option<usize> {
    values.iter().try_fold(0usize, |a, &b| a.checked_add(b))
}

fn row(site: Site, helpers: usize, visits: usize, slots: &[usize], reads: usize) -> Option<Row> {
    Some(Row { site, helpers, visits, slots: sum(slots)?, reads })
}

fn repeat(row: Row, n: usize) -> Option<Row> {
    Some(Row {
        site: row.site,
        helpers: row.helpers.checked_mul(n)?,
        visits: row.visits.checked_mul(n)?,
        slots: row.slots.checked_mul(n)?,
        reads: row.reads.checked_mul(n)?,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bounds {
    input_key: usize,
    descriptor_key: usize,
    rank: usize,
}

#[derive(Debug)]
struct Quote {
    rows: Vec<Row>,
    handoff: Result<(), &'static str>,
}

#[derive(Debug, PartialEq, Eq)]
struct Unit1 {
    helpers: u64,
    visits: u64,
    potential: u64,
    content: u64,
    total: u64,
}

// Same logical capture as production's non-move `|end| end > count`:
// one shared usize loan. Measure a named equivalent, never an opaque guess.
fn count_predicate(count: &usize) -> impl FnOnce(usize) -> bool + '_ {
    move |end| end > *count
}

impl Quote {
    fn unit1(&self) -> Option<Unit1> {
        let fold = |f: fn(&Row) -> usize| {
            self.rows.iter().try_fold(0usize, |a, r| a.checked_add(f(r)))
        };
        let helpers = u64::try_from(fold(|r| r.helpers)?).ok()?;
        let visits = u64::try_from(fold(|r| r.visits)?).ok()?;
        let potential = u64::try_from(fold(|r| r.slots)?).ok()?.checked_mul(2)?;
        let content = u64::try_from(fold(|r| r.reads)?).ok()?;
        let total = helpers.checked_add(visits)?.checked_add(potential)?.checked_add(content)?;
        Some(Unit1 { helpers, visits, potential, content, total })
    }
}

// None means unquotable numeric/bounds input, NOT an invented importer error.
// Authentication of these independently supplied bounds is outside this region.
fn census(p: &Pending, key: &str, offset: usize, bytes: &[u8], b: Bounds) -> Option<Quote> {
    if key.len() > b.input_key { return None; }
    let mut rows = Vec::new();
    let word = size_of::<usize>();
    let boolean = size_of::<bool>();
    type Descriptor = (String, SourceTensor);
    rows.push(row(Site::Lookup, 1, 4, &[
        size_of::<&Vec<Descriptor>>(), size_of::<&[Descriptor]>(),
        word, size_of::<Option<&Descriptor>>(),
    ], 0)?);
    rows.push(row(Site::LookupHandoff, 1, 2, &[
        size_of::<&str>(), size_of::<Result<&Descriptor, &str>>(),
    ], 0)?);
    let Some((name, tensor)) = p.tensors.get(p.cursor) else {
        rows.push(row(Site::Select, 0, 1, &[
            size_of::<&str>(), size_of::<Result<(), &str>>(),
        ], 0)?);
        let q = Quote { rows, handoff: Err("public source import is complete") };
        q.unit1()?;
        return Some(q);
    };
    if name.len() > b.descriptor_key || tensor.shape.len() > b.rank { return None; }
    rows.push(row(Site::ShapeStart, 2, 4, &[
        size_of::<&String>(), size_of::<&SourceTensor>(),
        size_of::<&Vec<usize>>(), size_of::<&[usize]>(),
        size_of::<std::slice::Iter<'_, usize>>(), word, word,
    ], 0)?);
    // Checked fold in iteration order, BEFORE frame predicates, like product.
    // Shape overflow is unquotable; production's unchecked product is not
    // reinterpreted as an importer refusal (including overflow then zero).
    let count = tensor.shape.iter().try_fold(1usize, |a, &n| a.checked_mul(n))?;
    rows.push(repeat(row(Site::ShapeWord, 0, 3, &[
        size_of::<&usize>(), word, word, word,
    ], word)?, tensor.shape.len())?);
    rows.push(row(Site::Key, 1, 3, &[
        size_of::<&str>(), size_of::<&String>(), word, word, boolean,
    ], if key.len() == name.len() { key.len().checked_mul(2)? } else { 0 })?);
    let mut bad = key != name;
    if !bad {
        rows.push(row(Site::Offset, 0, 2, &[word, word, boolean], 0)?);
        bad = offset != p.offset;
    }
    if !bad {
        rows.push(row(Site::Empty, 1, 1, &[size_of::<&[u8]>(), boolean], 0)?);
        bad = bytes.is_empty();
    }
    if !bad {
        rows.push(row(Site::Oversized, 1, 1, &[
            size_of::<&[u8]>(), word, word, boolean,
        ], 0)?);
        bad = bytes.len() > 16384;
    }
    if !bad {
        rows.push(row(Site::Alignment, 1, 1, &[
            size_of::<&[u8]>(), word, word, word, word, boolean,
        ], 0)?);
        bad = bytes.len() % 4 != 0;
    }
    if !bad {
        // len, checked_add, is_none_or; closure comparison lives in End.
        let capture = std::mem::size_of_val(&count_predicate(&count));
        assert_eq!(capture, size_of::<&usize>());
        rows.push(row(Site::Add, 3, 3, &[
            word, size_of::<&[u8]>(), word, word, word,
            size_of::<Option<usize>>(), capture, boolean,
        ], 0)?);
        match offset.checked_add(bytes.len() / 4) {
            None => bad = true,
            Some(end) => {
                rows.push(row(Site::End, 0, 2, &[word, word, boolean], 0)?);
                bad = end > count;
            }
        }
    }
    rows.push(row(Site::Select, 0, 1, &[
        if bad { size_of::<&str>() } else { 0 }, size_of::<Result<(), &str>>(),
    ], 0)?);
    let q = Quote { rows, handoff: if bad {
        Err("invalid ordered public source frame")
    } else { Ok(()) } };
    q.unit1()?;
    Some(q)
}

#[test]
fn ordered_frame_prefix_literal_successor_and_dispatch_correspondence() {
    // Additive regional pin only. The unchanged legacy test
    // source::compact_publisher_typed_append_tests::
    // ordinary_live_word_prefixes_expand_to_frozen_whole_function_tokens
    // separately hashes expanded whole-function tokens against its frozen
    // public-append digest; this census neither replaces nor updates that oracle.
    let source = include_str!("public_source.rs");
    let frame = source.split_once("macro_rules! append_frame {\n").unwrap().1;
    let body = frame.split_once(" => {\n").unwrap().1;
    assert!(body.starts_with(&format!("{PREFIX}{SUCCESSOR}")));
    let expansion = PREFIX.replace("$pending", "pending").replace("$key", "key")
        .replace("$offset", "offset").replace("$bytes", "bytes")
        .replace("\"invalid ordered public source frame\".into()", "\"invalid ordered public source frame\"");
    let deindented = expansion.lines().map(|s| s.strip_prefix("    ").unwrap_or(s))
        .collect::<Vec<_>>().join("\n");
    let this = include_str!("public_source_ordered_frame_census_tests.rs");
    let validation_body = this.split_once("-> Result<(), &'static str> {\n").unwrap().1
        .split_once("    Ok(())\n}").unwrap().0;
    assert_eq!(validation_body.trim_end(), deindented.trim_end());
    let append = source.split_once("    pub fn append(").unwrap().1
        .split_once("\n    }").unwrap().0;
    assert_eq!(append.matches("append_frame!([checked], [map], pending, key, offset, bytes);").count(), 1);
    let installed = source.split_once("    pub(super) fn append_installed_for_replay(").unwrap().1
        .split_once("\n    }").unwrap().0;
    let calls: Vec<_> = installed.lines().filter(|s| s.contains("append_frame!("))
        .map(str::trim).collect();
    assert_eq!(calls, [
        "append_frame!([proof, observe], [map], pending, key, offset, bytes);",
        "append_frame!([installed_checked, observe], [map], pending, key, offset, bytes);",
        "append_frame!([fixed_proof, observe], [map], pending, key, offset, bytes);",
        "append_frame!([fixed_proof, observe], [map], pending, key, offset, bytes, [write_typed]);",
        "append_frame!([fixed_proof, observe], [map], pending, key, offset, bytes, [write_typed_block_stat_for_tests]);",
        "append_frame!([fixed_proof, observe], [map], pending, key, offset, bytes, [write_typed, debit]);",
        "append_frame!([fixed_proof, observe], [map], pending, key, offset, bytes, [write_typed]);",
    ]);
    for (variant, call) in [
        ("TryProof", calls[0]),
        ("Checked", calls[1]),
        ("FixedTryProof", calls[2]),
        ("FixedTryProofTypedWriter", calls[3]),
        ("FixedTryProofTypedBlockStatWriter", calls[4]),
    ] {
        assert!(installed.contains(&format!(
            "CollectedReplayRows::{variant} => {{\n                {call}"
        )));
    }
    assert!(installed.contains(
        "CollectedReplayRows::FixedTryProofScalarWriteDebit { target, .. } => {\n                if let Some(debit) = scalar_debit {"
    ));
    // Scalar arm's assertion/admission is outside this selected macro region.
    for unpaid in ["create_frame_writer!", "hash.update", "write_frame_writer!",
        "from_le_bytes", "drop(", "to_string", "debit"] {
        assert!(!PREFIX.contains(unpaid));
    }
}

// Ordinary real importer fixture, inline zeros: no filesystem/model I/O.
pub(super) fn fixture() -> (PublicSourceImport, Manifest) {
    let config = br#"{"model_type":"llama","hidden_size":4,"intermediate_size":4,
        "num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,
        "vocab_size":3,"max_position_embeddings":64,"rope_theta":10000,
        "rms_norm_eps":0.000001,"tie_word_embeddings":false,"hidden_act":"silu",
        "attention_bias":false,"head_dim":4,"attention_dropout":0.0,"use_cache":true}"#;
    let execution = ExecutionPolicy::default();
    let tensors = Program::source_shapes_with_policy(config, 1, 1, WeightMode::Public, execution)
        .unwrap().into_iter().map(|(key, shape)| {
            let n = shape.iter().product::<usize>();
            let tensor = SourceTensor {
                shape, lower: 0, upper: 0,
                digest: Sha256::digest(vec![0u8; n * 8]).into(),
                public_q18: Some(vec![0; n]), row_l1: None,
                row_squared_norm: None, row_l1_squared_sum: None,
            };
            (key, tensor)
        }).collect();
    let manifest = Manifest {
        schema: "pllm.replicated-decoder.manifest.v1".into(), weights: WeightMode::Public,
        execution, config: config.to_vec(), rows: 1, outputs: 1, source: [1; 32],
        composition: [2; 32], session: [3; 32], tensors, norms: SourceNorms::new(),
        program: [0; 32],
    };
    (PublicSourceImport::new(&manifest).unwrap(), manifest)
}

fn bounds(p: &Pending, key: &str) -> Bounds {
    let descriptor = p.tensors.get(p.cursor);
    Bounds { input_key: key.len(), descriptor_key: descriptor.map_or(0, |d| d.0.len()),
        rank: descriptor.map_or(0, |d| d.1.shape.len()) }
}

fn independently_check(
    q: &Quote, rank: usize, input_len: usize, descriptor_len: usize,
    cutoff: Site, refused: bool,
) {
    let got = q.unit1().unwrap();
    // Literal typed source operands and independently selected cutoff; NEVER
    // inspect emitted rows or use census row/sum/repeat helpers for weights.
    type D = (String, SourceTensor);
    let w = size_of::<usize>() as u128;
    let flag = size_of::<bool>() as u128;
    let text = size_of::<&str>() as u128;
    let payload = size_of::<&[u8]>() as u128;
    let slots = [
        size_of::<&Vec<D>>() as u128 + size_of::<&[D]>() as u128 + w
            + size_of::<Option<&D>>() as u128,
        text + size_of::<Result<&D, &str>>() as u128,
        size_of::<&String>() as u128 + size_of::<&SourceTensor>() as u128
            + size_of::<&Vec<usize>>() as u128 + size_of::<&[usize]>() as u128
            + size_of::<std::slice::Iter<'_, usize>>() as u128 + 2 * w,
        rank as u128 * (size_of::<&usize>() as u128 + 3 * w),
        text + size_of::<&String>() as u128 + 2 * w + flag,
        2 * w + flag,
        payload + flag,
        payload + 2 * w + flag,
        payload + 4 * w + flag,
        payload + 4 * w + size_of::<Option<usize>>() as u128
            + size_of::<&usize>() as u128 + flag,
        2 * w + flag,
    ];
    let helpers = [1u128, 1, 2, 0, 1, 0, 1, 1, 1, 3, 0];
    let visits = [4u128, 2, 4, 3 * rank as u128, 3, 2, 1, 1, 1, 3, 2];
    let n = match cutoff {
        Site::LookupHandoff => 2, Site::Key => 5, Site::Offset => 6,
        Site::Empty => 7, Site::Oversized => 8, Site::Alignment => 9,
        Site::Add => 10, Site::End => 11,
        _ => panic!("not a validation cutoff"),
    };
    let h: u128 = helpers[..n].iter().sum();
    let v: u128 = visits[..n].iter().sum::<u128>() + 1;
    let s: u128 = slots[..n].iter().sum::<u128>()
        + size_of::<Result<(), &str>>() as u128 + if refused { text } else { 0 };
    let c = if n < 5 { 0 } else {
        rank as u128 * w + if input_len == descriptor_len { 2 * input_len as u128 } else { 0 }
    };
    assert_eq!((got.helpers as u128, got.visits as u128, got.potential as u128,
        got.content as u128, got.total as u128), (h, v, 2 * s, c, h + v + 2 * s + c));
}

#[test]
fn ordered_frame_prefix_short_circuits_and_real_importer_branches() {
    use Site::*;
    let full = [Lookup, LookupHandoff, ShapeStart, ShapeWord, Key, Offset,
        Empty, Oversized, Alignment, Add, End, Select];
    for case in ["missing", "wrong key", "late key mismatch", "offset", "empty",
        "oversized", "misaligned", "past end", "exact end", "continuation",
        "key masks later", "offset masks empty", "oversized masks alignment",
        "alignment masks end"] {
        let (mut importer, _) = fixture();
        let p = importer.0.as_mut().unwrap();
        let mut key = p.tensors[0].0.clone();
        let count = p.tensors[0].1.shape.iter().product::<usize>();
        let mut offset = 0;
        let mut bytes = vec![0; 4];
        let last = match case {
            "missing" => {
                // Missing descriptor wins over wrong key/offset/empty frame.
                p.cursor = p.tensors.len();
                key.push('!');
                offset = 1;
                bytes.clear();
                LookupHandoff
            }
            "wrong key" => { key.push('!'); Key }
            "late key mismatch" => {
                let n = key.len();
                key.replace_range(n - 1..n, "!"); Key
            }
            "offset" => { offset = 1; Offset }
            "empty" => { bytes.clear(); Empty }
            "oversized" => { bytes.resize(16388, 0); Oversized }
            "misaligned" => { bytes.resize(3, 0); Alignment }
            "past end" => { bytes.resize((count + 1) * 4, 0); End }
            "exact end" => { bytes.resize(count * 4, 0); End }
            "continuation" => {
                // Reach continuation naturally, not by assigning pending.offset.
                assert_eq!(importer.append(&key, 0, &[0; 4]), Ok(()));
                offset = 1; End
            }
            "key masks later" => { key.push('!'); offset = 1; bytes.clear(); Key }
            "offset masks empty" => { offset = 1; bytes.clear(); Offset }
            "oversized masks alignment" => { bytes.resize(16389, 0); Oversized }
            "alignment masks end" => {
                bytes.resize((count + 1) * 4 + 1, 0);
                assert!(bytes.len() <= 16384);
                assert_ne!(bytes.len() % 4, 0);
                assert!(offset + bytes.len() / 4 > count);
                Alignment
            }
            _ => unreachable!(),
        };
        let p = importer.0.as_ref().unwrap();
        let q = census(p, &key, offset, &bytes, bounds(p, &key)).unwrap();
        assert_eq!(q.handoff, validation(p, &key, offset, &bytes), "{case}");
        let expected: Vec<_> = full.iter().copied().take_while(|s| *s != Select)
            .take(full.iter().position(|s| *s == last).unwrap() + 1)
            .chain([Select]).collect();
        assert_eq!(q.rows.iter().map(|r| r.site).collect::<Vec<_>>(), expected, "{case}");
        let refused = !matches!(case, "exact end" | "continuation");
        let literal = match case {
            "missing" => Err("public source import is complete"),
            "exact end" | "continuation" => Ok(()),
            _ => Err("invalid ordered public source frame"),
        };
        assert_eq!(q.handoff, literal, "{case}");
        let (rank, descriptor_len) = if case == "missing" { (0, 0) } else {
            (p.tensors[p.cursor].1.shape.len(), p.tensors[p.cursor].0.len())
        };
        independently_check(&q, rank, key.len(), descriptor_len, last, refused);
        let expected_reads = if case == "missing" { 0 } else {
            p.tensors[p.cursor].1.shape.len() * size_of::<usize>()
                + if key.len() == p.tensors[p.cursor].0.len() { key.len() * 2 } else { 0 }
        };
        assert_eq!(q.unit1().unwrap().content, expected_reads as u64);
        let cursor_before = p.cursor;
        // Diagnostic equality does not price String allocation/retirement.
        let (actual, scratch) = replay_frame_scratch_quote::capture(|| importer.append(&key, offset, &bytes));
        assert_eq!(actual.as_ref().map(|_| ()).map_err(|e| e.as_str()), literal, "{case}");
        assert_eq!(scratch.len(), usize::from(!refused), "{case}");
        if case == "exact end" {
            assert_eq!(actual, Ok(()));
            let p = importer.0.as_ref().unwrap();
            assert_eq!((p.cursor, p.offset), (cursor_before + 1, 0));
        } else if case == "continuation" {
            assert_eq!(actual, Ok(()));
            let p = importer.0.as_ref().unwrap();
            assert_eq!((p.cursor, p.offset), (cursor_before, 2));
        }
    }
}

#[test]
fn ordered_frame_prefix_unquotable_bounds_and_synthetic_overflow() {
    let (mut importer, _) = fixture();
    let p = importer.0.as_mut().unwrap();
    let key = p.tensors[0].0.clone();
    let b = bounds(p, &key);
    for short in [
        Bounds { input_key: b.input_key - 1, ..b },
        Bounds { descriptor_key: b.descriptor_key - 1, ..b },
        Bounds { rank: b.rank - 1, ..b },
    ] {
        assert!(census(p, &key, 0, &[0; 4], short).is_none());
    }
    // Synthetic unreachable through authenticated constructor/normal append.
    p.offset = usize::MAX;
    let q = census(p, &key, usize::MAX, &[0; 4], b).unwrap();
    assert_eq!(q.handoff, validation(p, &key, usize::MAX, &[0; 4]));
    assert_eq!(q.handoff, Err("invalid ordered public source frame"));
    assert_eq!(q.rows.iter().map(|r| r.site).collect::<Vec<_>>(), [
        Site::Lookup, Site::LookupHandoff, Site::ShapeStart, Site::ShapeWord,
        Site::Key, Site::Offset, Site::Empty, Site::Oversized, Site::Alignment,
        Site::Add, Site::Select,
    ]);
    independently_check(&q, p.tensors[0].1.shape.len(), key.len(), key.len(), Site::Add, true);
    // Product must fold in order before even wrong-key rejection. Overflow
    // followed by zero must not become quotable via reordered multiplication.
    p.tensors[0].1.shape = vec![usize::MAX, 2, 0];
    assert!(census(p, "wrong", 0, &[], Bounds {
        input_key: 5, descriptor_key: b.descriptor_key, rank: 3,
    }).is_none());
    assert!(sum(&[usize::MAX, 1]).is_none());
    assert!(repeat(row(Site::Key, 1, 1, &[1], 1).unwrap(), usize::MAX)
        .and_then(|r| repeat(r, 2)).is_none());
    assert!(Quote {
        rows: vec![
            Row { site: Site::Select, helpers: 0, visits: 0, slots: usize::MAX, reads: 0 },
            Row { site: Site::Select, helpers: 0, visits: 0, slots: 1, reads: 0 },
        ],
        handoff: Ok(()),
    }.unit1().is_none());
}

#[test]
fn ordered_frame_prefix_successful_rank_and_key_variation() {
    let (mut importer, manifest) = fixture();
    let mut ranks = std::collections::BTreeSet::new();
    let mut lengths = std::collections::BTreeSet::new();
    for (cursor, (key, tensor)) in manifest.tensors.iter().enumerate() {
        let bytes = vec![0; tensor.shape.iter().product::<usize>() * 4];
        let p = importer.0.as_ref().unwrap();
        assert_eq!((p.cursor, p.offset), (cursor, 0));
        let q = census(p, key, 0, &bytes, bounds(p, key)).unwrap();
        assert_eq!(q.handoff, Ok(()));
        assert_eq!(validation(p, key, 0, &bytes), Ok(()));
        independently_check(&q, tensor.shape.len(), key.len(), key.len(), Site::End, false);
        assert_eq!(importer.append(key, 0, &bytes), Ok(()));
        let p = importer.0.as_ref().unwrap();
        assert_eq!((p.cursor, p.offset), (cursor + 1, 0));
        ranks.insert(tensor.shape.len());
        lengths.insert(key.len());
    }
    assert!(ranks.len() >= 2);
    assert!(lengths.len() >= 2);
    assert!(importer.finish().is_ok());
}
