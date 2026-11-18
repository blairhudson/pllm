//! Dormant constructor-backed span witness. No admission, progress credit,
//! resident authority, or production caller. Full numeric scans remain required.
use super::*;

// No Clone, deserialization, public setter, scan loan, or certificate constructor.
// Absolute half-open word ordinals describe only this acquired inner geometry.
struct ActiveBlock {
    scan: MatrixScan,
    start: usize,
    end: usize,
}

impl ActiveBlock {
    fn new(rows: usize, columns: usize, start: usize) -> Result<Self, Error> {
        let scan = MatrixScan::new(rows, columns)?;
        let end = rows.checked_mul(columns).and_then(|n| start.checked_add(n))
            .ok_or(Error::Bounds)?;
        Ok(Self { scan, start, end })
    }

    fn append(&mut self, offset: usize, local: usize, values: &[i64]) -> Result<(), Error> {
        // Guard this same fragment before numeric mutation. Neither span endpoint
        // asserts completion: genuine consuming MatrixScan::finish still decides.
        if offset < self.start || offset >= self.end
            || offset.checked_sub(self.start) != Some(local)
            || offset.checked_add(values.len()).is_none_or(|end| end > self.end)
        {
            return Err(Error::Shape);
        }
        self.scan.append(local, values)
    }

    fn finish(self) -> Result<MatrixCertificate, Error> { self.scan.finish() }
}

struct ActivePending {
    rows: usize,
    columns: usize,
    block_rows: usize,
    offset: usize,
    scan: Option<ActiveBlock>,
    blocks: Vec<Block>,
}

struct ActiveBlockScan(Option<ActivePending>);

impl ActiveBlockScan {
    fn new(rows: usize, columns: usize, block_rows: usize) -> Result<Self, Error> {
        // Reuse actual ordinary reservation/preflight and its very same full
        // initial scan, constructed there with rows.min(block_rows), columns.
        let mut acquired = BlockScan::new(rows, columns, block_rows)?;
        let pending = acquired.0.take().ok_or(Error::Binding)?;
        let end = pending.rows.min(pending.block_rows).checked_mul(pending.columns)
            .ok_or(Error::Bounds)?;
        let active = ActiveBlock {
            scan: pending.scan.ok_or(Error::Binding)?, start: 0, end,
        };
        Ok(Self(Some(ActivePending {
            rows: pending.rows, columns: pending.columns, block_rows: pending.block_rows,
            offset: pending.offset, scan: Some(active), blocks: pending.blocks,
        })))
    }

    // Shared take/guard/append/consume/record/successor/restore producer body.
    // Any refusal or unwind drops local pending; nothing partial is published.
    emit_block_append!(append, new, active);

    fn finish(mut self) -> Result<BlockNorms, Error> {
        let pending = self.0.take().ok_or(Error::Binding)?;
        if pending.offset != pending.rows * pending.columns || pending.scan.is_some() {
            return Err(Error::Shape);
        }
        let result = BlockNorms {
            rows: pending.rows, columns: pending.columns, block_rows: pending.block_rows,
            blocks: pending.blocks,
        };
        result.validate(pending.rows, pending.columns)?;
        Ok(result)
    }
}

#[test]
fn active_full_scans_match_ordinary_across_block_and_tensor_tails() {
    for (rows, columns, width) in [(1, 1, 2), (5, 3, 2), (7, 2, 3), (4, 3, 2)] {
        let values: Vec<i64> = (0..rows * columns).map(|n| n as i64 - 9).collect();
        for fragments in [&[1usize][..], &[2, 5, 1, 8, 3][..], &[usize::MAX][..]] {
            let mut ordinary = BlockScan::new(rows, columns, width).unwrap();
            let mut active = ActiveBlockScan::new(rows, columns, width).unwrap();
            let mut offset = 0;
            let mut step = 0;
            while offset < values.len() {
                let count = fragments[step % fragments.len()].min(values.len() - offset);
                let chunk = &values[offset..offset + count];
                assert_eq!(active.append(offset, chunk), ordinary.append(offset, chunk));
                offset += count;
                step += 1;
            }
            let result = active.finish().unwrap();
            assert_eq!(result, ordinary.finish().unwrap());
            assert_eq!(result.blocks.len(), rows.div_ceil(width));
        }
    }
}

#[test]
fn active_span_transitions_synchronously_and_has_no_final_successor() {
    let mut scan = ActiveBlockScan::new(5, 3, 2).unwrap();
    let span = |scan: &ActiveBlockScan| scan.0.as_ref().unwrap().scan.as_ref()
        .map(|active| (active.start, active.end));
    assert_eq!(span(&scan), Some((0, 6)));
    scan.append(0, &[1; 5]).unwrap();
    assert_eq!(span(&scan), Some((0, 6)));
    assert!(scan.0.as_ref().unwrap().blocks.is_empty());
    // Return from boundary word already includes consumed finish, record, and
    // real successor acquisition. Caller never installs or edits a span.
    scan.append(5, &[1]).unwrap();
    assert_eq!(span(&scan), Some((6, 12)));
    assert_eq!(scan.0.as_ref().unwrap().blocks.len(), 1);
    scan.append(6, &[1; 6]).unwrap();
    assert_eq!(span(&scan), Some((12, 15)));
    assert_eq!(scan.0.as_ref().unwrap().blocks.len(), 2);
    scan.append(12, &[1; 3]).unwrap();
    assert_eq!(span(&scan), None);
    assert_eq!(scan.0.as_ref().unwrap().blocks.len(), 3);
    assert_eq!(scan.finish().unwrap().geometry(), (5, 3, 2));
}

#[test]
fn active_failures_retire_entire_scan_without_partial_output() {
    for (prefix, offset, values) in [
        (0, 1, vec![1]), (0, 0, vec![1; 16]), (0, 0, vec![]),
        (7, 6, vec![1]), (7, 7, vec![1; 9]),
        (6, 6, vec![i64::MIN; 4]),
    ] {
        let mut ordinary = BlockScan::new(5, 3, 2).unwrap();
        let mut active = ActiveBlockScan::new(5, 3, 2).unwrap();
        if prefix != 0 {
            ordinary.append(0, &vec![1; prefix]).unwrap();
            active.append(0, &vec![1; prefix]).unwrap();
        }
        assert_eq!(active.append(offset, &values), ordinary.append(offset, &values));
        assert!(active.0.is_none());
        assert!(ordinary.0.is_none());
        assert_eq!(active.append(0, &[1]), Err(Error::Binding));
        assert_eq!(active.finish(), Err(Error::Binding));
    }
    for count in [0, 5, 6, 7, 14] {
        let mut active = ActiveBlockScan::new(5, 3, 2).unwrap();
        if count != 0 { active.append(0, &vec![1; count]).unwrap(); }
        // Consuming finish refuses even though acquired span geometry is valid.
        assert_eq!(active.finish(), Err(Error::Shape));
    }
}

#[test]
fn acquired_span_alone_never_proves_numeric_completion() {
    let active = ActiveBlock::new(1, 3, 12).unwrap();
    assert_eq!((active.start, active.end), (12, 15));
    assert_eq!(active.finish(), Err(Error::Shape));
}

#[test]
fn active_witness_keeps_shared_take_restore_and_same_word_order() {
    let source = include_str!("source_norms.rs");
    let append = source.split_once("macro_rules! emit_block_append {").unwrap().1
        .split_once("#[cfg(test)]").unwrap().0;
    let positions = [
        "self.0.take().ok_or(Error::Binding)?",
        "if offset != pending.offset",
        "block_append_values!($mode, pending, local, values, count);",
        "pending.offset += count;",
        "block_advance!($mode, pending, $new, first_row, rows);",
        "self.0 = Some(pending);",
    ].map(|needle| append.find(needle).unwrap());
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
    // Unwind/refusal before the only restore leaves self.0 empty, exactly as
    // ordinary producer. No test hook or caller effect is inserted in this body.
    assert_eq!(append.matches("self.0 = Some(pending);").count(), 1);
    let advance = source.split_once("macro_rules! block_advance {").unwrap().1
        .split_once("($mode:ident,").unwrap().0;
    let positions = [
        "let end = $pending.scan.as_ref().ok_or(Error::Binding)?.end;",
        "block_complete!(ordinary, $pending);",
        "if next < $pending.rows",
        "$pending.scan = Some(ActiveBlock::$new(",
    ].map(|needle| advance.find(needle).unwrap());
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(source.contains("emit_block_append!(append, new, ordinary);"));
    assert!(source.contains("emit_block_append!(append_exact, new_exact, exact);"));
    assert!(source.contains("#[cfg(test)]\n#[path = \"source_norms_active_span_tests.rs\"]"));
}
