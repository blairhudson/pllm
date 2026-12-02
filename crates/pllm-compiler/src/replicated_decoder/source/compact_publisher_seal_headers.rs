//! Private, inactive seal header census; not an admission or seal callback.

use pllm_core::public_file::PublicFileLogicalWork;
use std::{mem::size_of, slice};

pub(super) type Shape = (String, Vec<usize>);

#[derive(Debug, PartialEq, Eq)]
pub(super) struct HeaderTotals {
    pub(super) key_bytes: usize,
    pub(super) dimensions: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum CensusError {
    QuoteOverflow,
    Refused,
    TotalsOverflow,
}

pub(super) fn walk_headers(shapes: &[Shape]) -> Result<HeaderTotals, CensusError> {
    let mut totals = HeaderTotals {
        key_bytes: 0,
        dimensions: 0,
    };
    let mut iter = shapes.iter();
    loop {
        let Some((key, shape)) = iter.next() else {
            break;
        };
        let Some(key_bytes) = totals.key_bytes.checked_add(key.len()) else {
            return Err(CensusError::TotalsOverflow);
        };
        let Some(dimensions) = totals.dimensions.checked_add(shape.len()) else {
            return Err(CensusError::TotalsOverflow);
        };
        totals.key_bytes = key_bytes;
        totals.dimensions = dimensions;
    }
    Ok(totals)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HeaderQuote {
    pub(super) success: PublicFileLogicalWork,
    pub(super) through_overflow: PublicFileLogicalWork,
}

#[derive(Default)]
struct SourceCensus {
    nominal: u64,
    bytes: usize,
    calls: u64,
}

impl SourceCensus {
    fn row<T>(&mut self, count: usize) -> Option<()> {
        self.nominal = self.nominal.checked_add(u64::try_from(count).ok()?)?;
        self.bytes = self.bytes.checked_add(count.checked_mul(size_of::<T>())?)?;
        Some(())
    }

    fn calls(&mut self, count: u64) -> Option<()> {
        self.calls = self.calls.checked_add(count)?;
        Some(())
    }

    fn quote(&self) -> Option<PublicFileLogicalWork> {
        // No external reads: borrowed headers and scalar results only.
        PublicFileLogicalWork::checked_source_union(self.nominal, self.calls, self.bytes, 0)
    }
}

// Selected typed source endpoints of walk_headers. Each exposed method call
// includes actual/formal and return/receipt slots; branch slots are nominal.
// Excludes quote setup, caller invocation, helper interiors, ABI stack/peak,
// resident capacity, authentication, test authorization, and collector retirement.
pub(super) fn quote_headers(n: usize) -> Option<HeaderQuote> {
    // E: entry, accumulator, and iterator setup inside the priced walk.
    let mut entry = SourceCensus::default();
    entry.row::<&[Shape]>(4)?; // walk entry and iter receiver, two endpoints each
    entry.row::<slice::Iter<'_, Shape>>(3)?; // iter return/receipt and local
    entry.row::<HeaderTotals>(1)?; // accumulator
    entry.calls(1)?; // iter

    // I: one Some advance and the full header body.
    let mut item = SourceCensus::default();
    item.row::<&mut slice::Iter<'_, Shape>>(2)?;
    item.row::<Option<&Shape>>(2)?;
    item.row::<bool>(1)?; // next match
    item.calls(1)?; // next
    item.row::<&String>(3)?; // projection and len actual/formal
    item.row::<&Vec<usize>>(3)?;
    item.row::<usize>(14)?; // four len results, eight checked_add inputs, two Some bindings
    item.row::<Option<usize>>(4)?; // checked_add return/receipt
    item.row::<bool>(2)?; // checked_add matches
    item.calls(4)?; // two len and two checked_add calls

    // T: one terminal None advance and success result.
    let mut terminal = SourceCensus::default();
    terminal.row::<&mut slice::Iter<'_, Shape>>(2)?;
    terminal.row::<Option<&Shape>>(2)?;
    terminal.row::<bool>(1)?; // next match
    terminal.calls(1)?; // next
    terminal.row::<HeaderTotals>(1)?; // success payload
    terminal.row::<Result<HeaderTotals, CensusError>>(2)?; // success return/receipt

    // F: one overflow tail. Bound the failed prefix by full item regions,
    // then reserve both mutually exclusive tails as separate price regions.
    let mut failure = SourceCensus::default();
    failure.row::<CensusError>(1)?;
    failure.row::<Result<HeaderTotals, CensusError>>(2)?;

    // Evaluate each source union before scaling or adding its work.
    let success = entry.quote()?
        .checked_add(item.quote()?.checked_scale(u64::try_from(n).ok()?)?)?
        .checked_add(terminal.quote()?)?;
    Some(HeaderQuote {
        success,
        through_overflow: success.checked_add(failure.quote()?.checked_scale(2)?)?,
    })
}
