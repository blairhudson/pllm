//! Dormant witness experiment. No admission, work-credit, or production caller.
use super::*;

emit_block_validation!(validate_generated_parts, generated);

// No constructor from a certificate or Vec, no mutation/replacement interface,
// no Clone/Deserialize. Acquisition below fixes geometry and empty backing.
struct GeneratedPrefix {
    rows: usize,
    columns: usize,
    block_rows: usize,
    blocks: Vec<Block>,
}

impl GeneratedPrefix {
    fn len(&self) -> usize { self.blocks.len() }

    // Only extension consumes a genuine full inner producer, never a bare record.
    fn extend(&mut self, scan: MatrixScan) -> Result<(), Error> {
        let start = self.blocks.len().checked_mul(self.block_rows).ok_or(Error::Shape)?;
        if start >= self.rows { return Err(Error::Shape); }
        let rows = self.block_rows.min(self.rows - start);
        let record = scan.finish()?;
        if (record.rows, record.columns) != (rows, self.columns) {
            return Err(Error::Shape);
        }
        self.blocks.push(Block {
            maximum_row_l1: record.maximum_row_l1,
            maximum_column_l1: record.maximum_column_l1,
            frobenius_squared: record.frobenius_squared,
        });
        Ok(())
    }

    fn finish(self, rows: usize, columns: usize, block_rows: usize) -> Result<BlockNorms, Error> {
        // Same payload -> shape/count -> actual-capacity checks as validate_parts.
        validate_generated_parts(self.rows, self.columns, self.block_rows, &self.blocks, rows, columns)?;
        if block_rows != self.block_rows { return Err(Error::Shape); }
        // Acquisition and ordered extension prove each block_parts lookup and
        // exact short-tail geometry. Genuine full finish proves adapter/core
        // shape. operator_squared has no further refusal: product overflow
        // falls back to Frobenius. Thus only this witness can omit replay.
        // Erase witness; returned fields, wire representation, equality unchanged.
        Ok(BlockNorms { rows, columns, block_rows, blocks: self.blocks })
    }
}

struct GeneratedPending {
    rows: usize,
    columns: usize,
    block_rows: usize,
    offset: usize,
    scan: Option<MatrixScan>,
    blocks: GeneratedPrefix,
}

struct GeneratedBlockScan(Option<GeneratedPending>);

impl GeneratedBlockScan {
    fn new(rows: usize, columns: usize, block_rows: usize) -> Result<Self, Error> {
        // Actual existing acquisition, preflight, reservation, and full scan.
        let mut acquired = BlockScan::new(rows, columns, block_rows)?;
        let pending = acquired.0.take().ok_or(Error::Binding)?;
        Ok(Self(Some(GeneratedPending {
            rows: pending.rows, columns: pending.columns, block_rows: pending.block_rows,
            offset: pending.offset, scan: pending.scan,
            blocks: GeneratedPrefix {
                rows: pending.rows, columns: pending.columns, block_rows: pending.block_rows,
                blocks: pending.blocks,
            },
        })))
    }

    // Actual shared producer body, including take/restore and terminal errors.
    emit_block_append!(append, new, generated);

    fn finish(mut self) -> Result<BlockNorms, Error> {
        let pending = self.0.take().ok_or(Error::Binding)?;
        if pending.offset != pending.rows * pending.columns || pending.scan.is_some() {
            return Err(Error::Shape);
        }
        pending.blocks.finish(pending.rows, pending.columns, pending.block_rows)
    }
}

#[test]
fn generated_prefix_matches_ordinary_multiblock_short_tail_and_splits() {
    let values: Vec<i64> = (0..21).map(|i| i - 10).collect();
    for chunks in [vec![21], vec![1; 21], vec![2, 5, 1, 9, 4], vec![6, 6, 6, 3]] {
        let mut ordinary = BlockScan::new(7, 3, 2).unwrap();
        let mut generated = GeneratedBlockScan::new(7, 3, 2).unwrap();
        let mut offset = 0;
        for count in chunks {
            let chunk = &values[offset..offset + count];
            assert_eq!(ordinary.append(offset, chunk), generated.append(offset, chunk));
            offset += count;
        }
        let ordinary = ordinary.finish().unwrap();
        let generated = generated.finish().unwrap();
        assert_eq!(generated, ordinary);
        assert_eq!(generated.blocks.len(), 4);
        assert_eq!(generated.block(6, 1), ordinary.block(6, 1));
        assert_eq!(generated.validate(7, 3), Ok(()));
        let wire = serde_json::to_string(&generated).unwrap();
        assert_eq!(wire, serde_json::to_string(&ordinary).unwrap());
        let imported: BlockNorms = serde_json::from_str(&wire).unwrap();
        assert_eq!(imported, ordinary);
        assert_eq!(imported.validate(7, 3), Ok(()));
    }
}

#[test]
fn generated_prefix_matches_early_failure_and_terminal_retirement() {
    for (offset, values) in [(0, vec![]), (1, vec![1]), (0, vec![1; 16])] {
        let mut ordinary = BlockScan::new(5, 3, 2).unwrap();
        let mut generated = GeneratedBlockScan::new(5, 3, 2).unwrap();
        assert_eq!(ordinary.append(offset, &values), Err(Error::Shape));
        assert_eq!(generated.append(offset, &values), Err(Error::Shape));
        assert!(ordinary.0.is_none());
        assert!(generated.0.is_none());
        assert_eq!(ordinary.append(0, &[1]), Err(Error::Binding));
        assert_eq!(generated.append(0, &[1]), Err(Error::Binding));
        assert_eq!(ordinary.finish(), Err(Error::Binding));
        assert_eq!(generated.finish(), Err(Error::Binding));
    }
    // Fail after one completed block plus a live partial block; retained prefix
    // and inner producer retire together, never survive for retry/replacement.
    let mut ordinary = BlockScan::new(5, 3, 2).unwrap();
    let mut generated = GeneratedBlockScan::new(5, 3, 2).unwrap();
    ordinary.append(0, &[1; 7]).unwrap();
    generated.append(0, &[1; 7]).unwrap();
    assert_eq!(generated.0.as_ref().unwrap().blocks.len(), 1);
    assert_eq!(ordinary.append(6, &[1]), Err(Error::Shape));
    assert_eq!(generated.append(6, &[1]), Err(Error::Shape));
    assert_eq!(ordinary.finish(), Err(Error::Binding));
    assert_eq!(generated.finish(), Err(Error::Binding));

    let mut ordinary = BlockScan::new(5, 3, 2).unwrap();
    let mut generated = GeneratedBlockScan::new(5, 3, 2).unwrap();
    ordinary.append(0, &[1; 6]).unwrap();
    generated.append(0, &[1; 6]).unwrap();
    // Four squared i64::MIN values overflow the genuine full inner sum.
    assert_eq!(ordinary.append(6, &[i64::MIN; 4]), Err(Error::Bounds));
    assert_eq!(generated.append(6, &[i64::MIN; 4]), Err(Error::Bounds));
    assert_eq!(ordinary.append(6, &[1]), Err(Error::Binding));
    assert_eq!(generated.append(6, &[1]), Err(Error::Binding));
    assert_eq!(ordinary.finish(), Err(Error::Binding));
    assert_eq!(generated.finish(), Err(Error::Binding));

    for count in [0, 5, 6, 7, 14] {
        let mut ordinary = BlockScan::new(5, 3, 2).unwrap();
        let mut generated = GeneratedBlockScan::new(5, 3, 2).unwrap();
        if count != 0 {
            ordinary.append(0, &vec![1; count]).unwrap();
            generated.append(0, &vec![1; count]).unwrap();
        }
        assert_eq!(ordinary.finish(), Err(Error::Shape));
        assert_eq!(generated.finish(), Err(Error::Shape));
    }
}

#[test]
fn ordinary_imported_records_keep_full_validation_and_overflow_fallback() {
    let block = Block { maximum_row_l1: u128::MAX, maximum_column_l1: 2, frobenius_squared: 9 };
    let valid = BlockNorms { rows: 3, columns: 1, block_rows: 2, blocks: vec![block; 2] };
    let imported: BlockNorms = serde_json::from_str(&serde_json::to_string(&valid).unwrap()).unwrap();
    assert_eq!(imported.validate(3, 1), Ok(()));
    assert_eq!(imported.block(2, 1).unwrap().operator_squared(), Ok(9));
    for bad in [
        BlockNorms { block_rows: 0, ..valid.clone() },
        BlockNorms { columns: 16_385, ..valid.clone() },
        BlockNorms { blocks: vec![block], ..valid.clone() },
        BlockNorms { blocks: vec![block; 3], ..valid.clone() },
        BlockNorms { rows: 0, ..valid.clone() },
    ] {
        let imported: BlockNorms = serde_json::from_str(&serde_json::to_string(&bad).unwrap()).unwrap();
        assert_eq!(imported.validate(imported.rows, imported.columns), Err(Error::Shape));
    }
    // Ordinary malformed capacity and payload refusal ordering stay unchanged.
    let mut oversized = valid.clone();
    oversized.blocks.reserve(MAX_METADATA_BYTES / std::mem::size_of::<Block>());
    assert_eq!(oversized.validate(3, 1), Err(Error::Shape));
    assert_eq!(imported.validate(4, 1), Err(Error::Shape));
}

#[test]
fn generated_prefix_source_pins_shared_bodies_and_ordinary_replay() {
    let source = include_str!("source_norms.rs");
    assert_eq!(source.matches("macro_rules! emit_block_append").count(), 1);
    assert!(source.contains("emit_block_append!(append, new, ordinary);"));
    assert!(source.contains("emit_block_append!(append_exact, new_exact, exact);"));
    assert!(source.contains("emit_block_validation!(validate_parts, ordinary);"));
    let validation = source.split_once("macro_rules! emit_block_validation {").unwrap().1
        .split_once("emit_block_validation!(validate_parts, ordinary);").unwrap().0;
    let compact = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
    assert!(compact(validation).contains(&compact(r#"
        MatrixScan::payload_bytes(block_rows, columns)?;
        if (actual_rows, actual_columns) != (rows, columns)
            || rows == 0
            || blocks.len() != rows.div_ceil(block_rows)
            || blocks.len() > MAX_BLOCKS
            || block_metadata_bytes(blocks)? > MAX_METADATA_BYTES
        { return Err(Error::Shape); }
        block_validation_replay!($mode, actual_rows, actual_columns, block_rows, blocks);
        Ok(())
    "#)));
    let replay = source.split_once("macro_rules! block_validation_replay {").unwrap().1
        .split_once("macro_rules! emit_block_validation {").unwrap().0;
    assert!(replay.contains(".operator_squared()?;"));
    assert!(replay.contains("block_parts("));
    let finish = source.split_once("pub(super) fn finish(mut self) -> Result<BlockNorms, Error> {")
        .unwrap().1.split_once("\n}").unwrap().0;
    assert!(finish.contains("result.validate(pending.rows, pending.columns)?;"));
    assert!(source.contains("#[cfg(test)]\n#[path = \"source_norms_generated_prefix_tests.rs\"]"));
}
