use super::*;
use super::super::{requests_envelope, Block, BlockScan, MAX_METADATA_BYTES};
use std::mem::size_of;

// Independent K/V/P + logical-cell arithmetic, no production fold/event_work.
fn oracle(rows: &[Event]) -> u128 {
    rows.iter().map(|r| {
        r.kvp.iter().sum::<u128>() + r.cells[..r.count].iter().map(|c|
            1 + u128::from(c.tag) + 2 * c.loan[0] as u128).sum::<u128>()
    }).sum()
}
fn invoke<A, T>(id: &'static str, tagged: bool) -> Event {
    use crate::logical_quote::Cell;
    fn cell<T>(tag: bool) -> Cell {
        Cell { layout: [size_of::<T>(), std::mem::align_of::<T>()],
            loan: [size_of::<&mut T>(), std::mem::align_of::<&mut T>()], tag }
    }
    Event { id, kind: "C", kvp: [1, 1, 2 * (size_of::<A>() + size_of::<T>()) as u128],
        cells: [cell::<A>(false), cell::<A>(false), cell::<T>(tagged), cell::<T>(tagged)], count: 4 }
}
fn local<T>(id: &'static str, tagged: bool) -> Event {
    use crate::logical_quote::{Cell, EMPTY};
    let cell = Cell { layout: [size_of::<T>(), std::mem::align_of::<T>()],
        loan: [size_of::<&mut T>(), std::mem::align_of::<&mut T>()], tag: tagged };
    Event { id, kind: "B", kvp: [0, 1, 2 * size_of::<T>() as u128],
        cells: [cell, cell, EMPTY, EMPTY], count: 2 }
}
fn forward<T>(id: &'static str, n: u128) -> Event {
    Event { id, kind: "transfer", kvp: [0, 0, n * size_of::<T>() as u128],
        cells: [crate::logical_quote::EMPTY; 4], count: 0 }
}
fn gate<T>(id: &'static str, tagged: bool) -> Event {
    let value = local::<T>(id, tagged).cells[0];
    let boolean = local::<bool>(id, false).cells[0];
    Event { id, kind: "H", kvp: [0, 1, (size_of::<T>() + 2 * size_of::<bool>()) as u128],
        cells: [value, boolean, crate::logical_quote::EMPTY, crate::logical_quote::EMPTY], count: 2 }
}
fn propagated<T>(id: &'static str) -> [Event; 3] {
    [invoke::<Result<T, Error>, ControlFlow<Result<Infallible, Error>, T>>(id, true),
        gate::<ControlFlow<Result<Infallible, Error>, T>>(id, true), forward::<T>(id, 1)]
}
fn expected_entry() -> Vec<Event> {
    vec![invoke::<&Requests, Result<ImportEnvelope, Error>>("caller.requests_envelope", true),
        local::<&Requests>("requests.parameter", false),
        invoke::<(), ImportEnvelope>("ImportEnvelope.default", false),
        forward::<usize>("default.five.zero.fields", 5),
        local::<ImportEnvelope>("default.aggregate", false),
        local::<ImportEnvelope>("envelope.local", false),
        invoke::<&Requests, Iter<'_, String, (usize, usize, usize)>>("requests.into_iter", false),
        local::<Iter<'_, String, (usize, usize, usize)>>("iterator.local", false)]
}
fn expected_record() -> Vec<Event> {
    vec![local::<&String>("key.loan", false),
        local::<usize>("rows.pattern.local", false),
        local::<usize>("columns.pattern.local", false),
        local::<usize>("width.pattern.local", false),
        invoke::<(usize, usize, usize), Result<usize, Error>>("outer.BlockScan.payload_bytes", true),
        forward::<usize>("outer.payload.discard", 1),
        invoke::<(usize, usize), usize>("record.rows.div_ceil.width", false),
        invoke::<(), usize>("record.sizeof.Block", false),
        invoke::<(usize, usize), Option<usize>>("record.checked_mul.Block", true),
        invoke::<(), usize>("record.sizeof.BlockNorms", false),
        invoke::<(usize, usize), Option<usize>>("record.callback.checked_add.header", true),
        local::<Error>("record.Bounds", true),
        invoke::<(Option<usize>, Error), Result<usize, Error>>("record.ok_or", true),
        local::<usize>("record.local", false),
        invoke::<&String, usize>("key.capacity", false),
        invoke::<(&mut ImportEnvelope, usize, usize, usize, usize, usize), Result<(), Error>>("envelope.add", true)]
}
fn expected_add() -> Vec<Event> {
    vec![local::<&mut ImportEnvelope>("add.self", false),
        local::<usize>("add.key_bytes.parameter", false),
        local::<usize>("add.rows.parameter", false),
        local::<usize>("add.columns.parameter", false),
        local::<usize>("add.width.parameter", false),
        local::<usize>("add.record_bytes.parameter", false),
        invoke::<(usize, usize, usize), Result<usize, Error>>("add.BlockScan.payload_bytes", true),
        local::<usize>("add.scan.local", false),
        invoke::<(), Result<usize, Error>>("add.tree_entry.norm", true),
        local::<usize>("add.norm_node.local", false),
        invoke::<(usize, usize), Option<usize>>("add.record.checked_add.key", true),
        invoke::<(usize, usize), Option<usize>>("add.record.callback.checked_add.node", true),
        local::<Error>("add.record.Bounds", true),
        invoke::<(Option<usize>, Error), Result<usize, Error>>("add.record.ok_or", true),
        local::<usize>("add.record.local", false),
        invoke::<(), Result<usize, Error>>("add.tree_entry.request", true),
        invoke::<(usize, usize), Option<usize>>("add.request.checked_add.node", true),
        local::<Error>("add.request.Bounds", true),
        invoke::<(Option<usize>, Error), Result<usize, Error>>("add.request.ok_or", true),
        local::<usize>("add.request.local", false),
        forward::<usize>("add.retained.read.for.first", 1),
        invoke::<(usize, usize), bool>("add.retained.eq.zero", false),
        gate::<bool>("add.first.shell.guard", false),
        forward::<usize>("add.retained.read", 1),
        invoke::<(usize, usize), Option<usize>>("add.retained.checked_add.record", true),
        local::<Error>("add.retained.Bounds", true),
        invoke::<(Option<usize>, Error), Result<usize, Error>>("add.retained.ok_or", true),
        forward::<usize>("add.retained.write", 1),
        forward::<usize>("add.request.read", 1),
        invoke::<(usize, usize), Option<usize>>("add.request.checked_add.request", true),
        local::<Error>("add.request.total.Bounds", true),
        invoke::<(Option<usize>, Error), Result<usize, Error>>("add.request.total.ok_or", true),
        forward::<usize>("add.request.write", 1),
        forward::<usize>("add.largest.scan.read", 1),
        invoke::<(usize, usize), usize>("add.largest.scan.max", false),
        forward::<usize>("add.largest.scan.write", 1),
        forward::<usize>("add.largest.output.read", 1),
        invoke::<(usize, usize), usize>("add.largest.output.max", false),
        forward::<usize>("add.largest.output.write", 1),
        forward::<usize>("add.total.retained.read", 1),
        invoke::<(usize, usize), Option<usize>>("add.total.checked_mul.four", true),
        forward::<usize>("add.total.request.read", 1),
        invoke::<(usize, usize), Option<usize>>("add.total.callback.checked_add.request", true),
        forward::<usize>("add.total.scan.read", 1),
        invoke::<(usize, usize), Option<usize>>("add.total.callback.checked_add.scan", true),
        forward::<usize>("add.total.output.read", 1),
        invoke::<(usize, usize), Option<usize>>("add.total.callback.checked_add.output", true),
        local::<&usize>("add.total.filter.callback.n", false),
        forward::<usize>("add.total.filter.n.deref", 1),
        invoke::<(usize, usize), bool>("add.total.filter.metadata.cap", false),
        local::<Error>("add.total.Bounds", true),
        invoke::<(Option<usize>, Error), Result<usize, Error>>("add.total.ok_or", true),
        forward::<usize>("add.total.write", 1),
        local::<Result<(), Error>>("add.Ok.unit", true),
        forward::<Result<(), Error>>("add.return", 2)]
}
fn expected_tree() -> Vec<Event> {
    vec![invoke::<(), usize>("tree.sizeof.T", false), invoke::<(), usize>("tree.sizeof.usize", false),
        invoke::<(usize, usize), Option<usize>>("tree.checked_add.edge", true),
        invoke::<(usize, usize), Option<usize>>("tree.callback.checked_mul.16", true),
        invoke::<(usize, usize), Option<usize>>("tree.callback.checked_add.128", true),
        local::<Error>("tree.Bounds", true),
        invoke::<(Option<usize>, Error), Result<usize, Error>>("tree.ok_or", true),
        forward::<Result<usize, Error>>("tree.return", 2)]
}

#[test]
fn independent_named_rows_and_empty_one_two_scalar_envelopes() {
    assert_eq!(ENTRY, expected_entry());
    assert_eq!(RECORD, expected_record());
    assert_eq!(ADD, expected_add());
    assert_eq!(TREE_NORM.as_slice(), expected_tree());
    assert_eq!(TREE_REQUEST.as_slice(), expected_tree());
    let advance = [invoke::<&mut Iter<'_, String, Geometry>, Option<(&String, &Geometry)>>("iterator.next", true),
        gate::<Option<(&String, &Geometry)>>("iterator.Some.None", true)];
    let first = [invoke::<(), usize>("first.sizeof.SourceNorms", false),
        forward::<usize>("first.retained.write", 1), invoke::<(), usize>("first.sizeof.Requests", false),
        forward::<usize>("first.request.write", 1)];
    let exit = [local::<Result<ImportEnvelope, Error>>("requests_envelope.Ok", true),
        forward::<Result<ImportEnvelope, Error>>("requests_envelope.return", 2),
        local::<ImportEnvelope>("caller.envelope.local", false)];
    assert_eq!(ADVANCE, advance);
    assert_eq!(FIRST_SHELL, first);
    assert_eq!(EXIT, exit);
    let caller = propagated::<ImportEnvelope>("caller.envelope.try");
    let record_tries = [propagated::<usize>("outer.payload.try"), propagated::<usize>("record.extent.try"),
        propagated::<()>("outer.add.try")];
    let add_tries = [propagated::<usize>("add.payload.try"), propagated::<usize>("add.norm_node.try"),
        propagated::<usize>("add.record.try"), propagated::<usize>("add.request_node.try"),
        propagated::<usize>("add.request.try"), propagated::<usize>("add.retained.try"),
        propagated::<usize>("add.request.total.try"), propagated::<usize>("add.total.try")];
    assert_eq!(CALLER_TRY, caller);
    assert_eq!(RECORD_TRIES, record_tries);
    assert_eq!(ADD_TRIES, add_tries);
    let fixed = oracle(&expected_entry()) + oracle(&exit) + oracle(&caller);
    let record = oracle(&expected_record()) + oracle(&expected_add()) + 2 * oracle(&expected_tree())
        + record_tries.iter().map(|r| oracle(r)).sum::<u128>()
        + add_tries.iter().map(|r| oracle(r)).sum::<u128>();
    for n in [0, 1, 2] {
        let q = quote(n).unwrap();
        assert_eq!(u128::from(q.local_work), fixed + (n + 1) * oracle(&advance)
            + n * record + u128::from(n != 0) * oracle(&first));
        assert_eq!(q.advances, n + 1); // includes terminal None, even empty
        assert_eq!(q.first_shells, u128::from(n != 0));
        assert_eq!([q.outer_payload_calls, q.add_payload_calls, q.add_calls,
            q.norm_tree_calls, q.request_tree_calls], [n; 5]);
    }
    assert_eq!(u128::from(quote(2).unwrap().local_work - quote(1).unwrap().local_work),
        record + oracle(&advance)); // no second first-shell charge
    assert_eq!(quote(u128::MAX), Err(QuoteError::Overflow));
    if usize::BITS == 64 { assert_eq!(quote(usize::MAX as u128), Err(QuoteError::Overflow)); }
}

fn one(key: String, geometry: Geometry) -> Requests { BTreeMap::from([(key, geometry)]) }

#[test]
fn real_helper_empty_unique_replacement_first_shell_and_width_independence() {
    assert_eq!(requests_envelope(&Requests::new()), Ok(ImportEnvelope::default()));
    let mut requests = one("weight".into(), (4, 2, 1));
    requests.insert("weight".into(), (4, 2, 1)); // two attempts, one unique record
    assert_eq!(requests.len(), 1);
    let a = requests_envelope(&requests).unwrap();
    let record = 4 * size_of::<Block>() + size_of::<BlockNorms>();
    let norm_node = (size_of::<(String, BlockNorms)>() + size_of::<usize>()) * 16 + 128;
    let request_node = (size_of::<(String, Geometry)>() + size_of::<usize>()) * 16 + 128;
    let key = requests.keys().next().unwrap().capacity();
    assert_eq!(a.retained_bytes, size_of::<super::super::SourceNorms>() + record + key + norm_node);
    assert_eq!(a.request_bytes, size_of::<Requests>() + key + request_node);
    assert_eq!(a.largest_output_bytes, record);
    assert_eq!(a.largest_scan_bytes, BlockScan::payload_bytes(4, 2, 1).unwrap());
    assert_eq!(a.total_bytes, 4 * a.retained_bytes + a.request_bytes + a.largest_scan_bytes + record);
    requests.insert("bias".into(), (4, 1, 1));
    let b = requests_envelope(&requests).unwrap();
    assert_eq!(b.retained_bytes, a.retained_bytes + record + requests.keys().next().unwrap().capacity() + norm_node);
    assert_eq!(b.request_bytes, a.request_bytes + requests.keys().next().unwrap().capacity() + request_node);
    assert_eq!(b.largest_scan_bytes, a.largest_scan_bytes);
    // Local rows ignore key byte length and geometry width; payload NUMBERS do not.
    let narrow_requests = one("w".into(), (4, 2, 1));
    let wide_requests = one("w".into(), (4, 8, 2));
    let narrow = requests_envelope(&narrow_requests).unwrap();
    let wide = requests_envelope(&wide_requests).unwrap();
    assert_ne!(wide.total_bytes, narrow.total_bytes);
    assert_eq!(quote(narrow_requests.len() as u128), quote(wide_requests.len() as u128));
    let long_key_requests = one("x".repeat(257), (4, 2, 1));
    let long_key = requests_envelope(&long_key_requests).unwrap();
    assert_ne!(long_key.total_bytes, narrow.total_bytes);
    assert_eq!(quote(narrow_requests.len() as u128), quote(long_key_requests.len() as u128));
    assert_ne!(wide.total_bytes, a.total_bytes);
    assert_eq!(quote(0).unwrap().first_shells, 0);
    // Caller may use its existing 2*n prebound; no request attempt census needed.
    let existing_operation_count = 2u128;
    let prebound = existing_operation_count.checked_mul(2).unwrap();
    assert!(quote(prebound).unwrap().local_work >= quote(requests.len() as u128).unwrap().local_work);
}

#[test]
fn actual_outer_payload_and_metadata_refusals_not_synthetic_inner_failures() {
    // These are real requests_envelope outcomes, not a priced refusal ledger.
    // (usize::MAX, 2, 1) hits the earlier MAX_BLOCKS guard: short-circuiting
    // means it does NOT witness rows.checked_mul(columns) overflow being reached.
    for (geometry, error) in [((1, 1, 0), Error::Shape), ((1, 0, 1), Error::Shape),
        ((1, 1, 129), Error::Shape), ((0, 1, 1), Error::Bounds),
        ((4097, 1, 1), Error::Bounds), ((usize::MAX, 2, 1), Error::Bounds)] {
        assert_eq!(requests_envelope(&one("w".into(), geometry)), Err(error));
    }
    // Outer preflight succeeds; actual key backing then trips add's total cap.
    assert!(BlockScan::payload_bytes(1, 1, 1).is_ok());
    let mut key = String::new();
    key.reserve_exact(MAX_METADATA_BYTES);
    key.push('w');
    assert_eq!(requests_envelope(&one(key, (1, 1, 1))), Err(Error::Bounds));
    // Second identical payload cannot fail after first succeeds. Capped block
    // arithmetic likewise does not justify invented reachable overflow prefixes.
}

fn compact(s: &str) -> String { s.chars().filter(|c| !c.is_whitespace()).collect() }
fn body<'a>(s: &'a str, start: &str, end: &str) -> &'a str {
    s.rsplit_once(start).unwrap().1.split_once(end).unwrap().0
}

#[test]
fn bind_actual_helper_bodies_caller_order_and_no_activation() {
    let source = include_str!("source_norms.rs");
    // Scalar sizeof endpoints have identical port types for every T. Pin the
    // quote factory's specialization syntax too, not merely equal-size layouts
    // or the independently pinned production add body below.
    let quote_source = compact(include_str!("source_norms_requests_envelope_quote.rs"));
    assert!(quote_source.contains("constTREE_NORM:[Event;8]=tree::<(String,BlockNorms)>();"));
    assert!(quote_source.contains("constTREE_REQUEST:[Event;8]=tree::<(String,Geometry)>();"));
    assert!(quote_source.contains("typeGeometry=(usize,usize,usize);"));
    assert_eq!(compact(body(source, "\npub(super) fn requests_envelope(", "\npub(super) fn digest(")), compact(r#"
        requests: &BTreeMap<String, (usize, usize, usize)>,
    ) -> Result<ImportEnvelope, Error> {
        let mut envelope = ImportEnvelope::default();
        for (key, &(rows, columns, width)) in requests {
            // Validate before division, including width==0 and product overflow.
            BlockScan::payload_bytes(rows, columns, width)?;
            let record = rows.div_ceil(width).checked_mul(std::mem::size_of::<Block>())
                .and_then(|n| n.checked_add(std::mem::size_of::<BlockNorms>())).ok_or(Error::Bounds)?;
            envelope.add(key.capacity(), rows, columns, width, record)?;
        }
        Ok(envelope)
    }
    "#));
    assert_eq!(compact(body(source, "\nfn tree_entry_bytes<T>()", "\nimpl ImportEnvelope")), compact(r#"
        -> Result<usize, Error> {
            std::mem::size_of::<T>().checked_add(std::mem::size_of::<usize>())
                .and_then(|n| n.checked_mul(16)).and_then(|n| n.checked_add(128)).ok_or(Error::Bounds)
        }
    "#));
    assert_eq!(compact(body(source, "\nimpl ImportEnvelope {", "\n/// Builder and worker-import")), compact(r#"
        fn add(&mut self, key_bytes: usize, rows: usize, columns: usize, width: usize, record_bytes: usize,
        ) -> Result<(), Error> {
            let scan = BlockScan::payload_bytes(rows, columns, width)?;
            let norm_node = tree_entry_bytes::<(String, BlockNorms)>()?;
            let record = record_bytes.checked_add(key_bytes).and_then(|n| n.checked_add(norm_node)).ok_or(Error::Bounds)?;
            let request = key_bytes.checked_add(tree_entry_bytes::<(String, (usize, usize, usize))>()?).ok_or(Error::Bounds)?;
            if self.retained_bytes == 0 {
                self.retained_bytes = std::mem::size_of::<SourceNorms>();
                self.request_bytes = std::mem::size_of::<BTreeMap<String, (usize, usize, usize)>>();
            }
            self.retained_bytes = self.retained_bytes.checked_add(record).ok_or(Error::Bounds)?;
            self.request_bytes = self.request_bytes.checked_add(request).ok_or(Error::Bounds)?;
            self.largest_scan_bytes = self.largest_scan_bytes.max(scan);
            self.largest_output_bytes = self.largest_output_bytes.max(record_bytes);
            self.total_bytes = self.retained_bytes.checked_mul(4)
                .and_then(|n| n.checked_add(self.request_bytes))
                .and_then(|n| n.checked_add(self.largest_scan_bytes))
                .and_then(|n| n.checked_add(self.largest_output_bytes))
                .filter(|n| *n <= MAX_METADATA_BYTES).ok_or(Error::Bounds)?;
            Ok(())
        }
    }
    "#));
    let publisher = include_str!("source/compact_publisher.rs");
    let caller = compact(body(publisher, "macro_rules! compact_build_body {", "fn seeded_build_factory("));
    assert!(caller.contains("letrequests=source_norms::requests_funded(&$original.plan().prefill)?;letenvelope=source_norms::requests_envelope(&requests)?;ifenvelope.total_bytes"));
    assert!(!publisher.contains("requests_envelope_quote"));
    // Both payload calls are real function items, not executed by this witness.
    fn payload_item<F: FnOnce(usize, usize, usize) -> Result<usize, Error>>(_: F) {}
    fn add_item<F: FnOnce(&mut ImportEnvelope, usize, usize, usize, usize, usize) -> Result<(), Error>>(_: F) {}
    payload_item(BlockScan::payload_bytes);
    add_item(ImportEnvelope::add);
    assert!(body(source, "fn requests_with(", "struct SearchCtl").contains(".insert(key.to_owned(), geometry)"));
}
