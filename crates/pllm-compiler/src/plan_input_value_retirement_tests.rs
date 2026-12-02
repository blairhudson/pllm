use super::*;

fn limits() -> Limits {
    Limits {
        max_source_bytes: 4096, max_nodes: 512, max_depth: DEPTH,
        max_string_bytes: 4096, max_number_bytes: 64,
        max_number_work: 1 << 20, max_work: 1 << 20,
        max_payload_bytes: usize::MAX,
    }
}

fn scan(raw: &[u8], output: Option<&mut [Span]>) -> Result<SourceCounts, Error> {
    std::str::from_utf8(raw).map_err(|_| Error::Syntax)?;
    let mut meter = Meter { used: 0, limit: limits().max_work };
    Scanner::<DEPTH, false> {
        raw, position: 0, stack: [Frame::EMPTY; DEPTH], active: 0,
        stats: SourceCounts::default(), meter: &mut meter, output, limits: limits(),
    }.run()
}

#[test]
fn ordinary_completed_scan_retirement_hand_counts() {
    // Independent literal counts; no post-dedup walk supplies expected bounds.
    // Tuple: spans, values, array edges, string-owner bound, decoded bytes,
    // object owners, source members (including duplicates), payload releases.
    for (text, expected) in [
        ("null", (1, 1, 0, 1, 0, 0, 0, 0)),
        (r#""""#, (1, 1, 0, 1, 0, 0, 0, 0)),
        ("[]", (1, 1, 0, 1, 0, 0, 0, 0)),
        // Rootless maps still poll once at termination, without a node release.
        ("{}", (1, 1, 0, 0, 0, 1, 0, 0)),
        (r#"["",[],{},0]"#, (5, 5, 4, 3, 0, 1, 0, 4)),
        (r#"{"": "", "x": []}"#, (5, 3, 0, 4, 1, 1, 2, 3)),
        (r#"{"":"","":""}"#, (5, 3, 0, 4, 0, 1, 2, 2)),
        // x and escaped x collide; nested old subtree must not disappear.
        (r#"{"x":[{"":"é"},[]],"\u0078":{"k":["",{}]}}"#,
            (13, 9, 4, 9, 5, 4, 4, 13)),
    ] {
        let counts = scan(text.as_bytes(), None).unwrap();
        let got = ordinary_value_retirement_inventory(counts).unwrap();
        let (spans, values, edges, strings, bytes, objects, entries, releases) = expected;
        assert_eq!(counts.spans, spans, "{text}");
        assert_eq!(got, OrdinaryValueRetirementInventory {
            value_dispatches: values, array_child_retirements: edges,
            string_owners: strings, decoded_string_bytes: bytes,
            array_element_slots: edges, map_owners: objects,
            drained_map_entries: entries, duplicate_incoming_key_events: entries,
            duplicate_old_value_events: entries,
            map_terminal_polls: objects, map_node_releases: entries,
            map_drain_descents: entries, map_drain_ascent_successes: entries,
            payload_allocator_release_calls: releases,
        }, "{text}");
    }
}

#[test]
fn ordinary_retirement_replaced_multi_node_map() {
    let raw = br#"{"map":{"00":null,"01":null,"02":null,"03":null,"04":null,"05":null,
        "06":null,"07":null,"08":null,"09":null,"10":null,"11":null},"map":{},"empty":{}}"#;
    let counts = scan(raw, None).unwrap();
    let inventory = ordinary_value_retirement_inventory(counts).unwrap();
    // Twelve old members plus three root occurrences, four objects, no arrays.
    // 27 possible string owners versus 35 decoded bytes; releases <= 15+27.
    assert_eq!((inventory.map_owners, inventory.map_terminal_polls,
        inventory.drained_map_entries, inventory.map_node_releases,
        inventory.map_drain_descents, inventory.map_drain_ascent_successes,
        inventory.payload_allocator_release_calls), (4, 4, 15, 15, 15, 15, 42));
    let mut spans = vec![Span::EMPTY; counts.spans];
    scan(raw, Some(&mut spans)).unwrap();
    let value = Builder { raw, spans: &spans,
        numeric: Cell::new(Meter { used: 0, limit: limits().max_number_work }) }
        .json(0).unwrap();
    assert_eq!(value, serde_json::json!({"map":{},"empty":{}}));
    drop(value);

    // Hand oracle from pinned insertion and forward drain, not instrumentation.
    // At 12 distinct insertions a capacity-11 leaf splits into two leaves and
    // one root: exact old-map events are 12 successful polls, 1 terminal poll,
    // 3 releases and 2 each of descents/ascents. Final-tree drop contributes
    // 2 successful polls, 3 terminal polls, 1 release and no descents/ascents.
    assert!(inventory.drained_map_entries > 14);
    assert_eq!(inventory.map_terminal_polls, 4);
    assert!(inventory.map_node_releases > 4);
    assert!(inventory.map_drain_descents > 2);
    assert!(inventory.map_drain_ascent_successes > 2);
}

#[test]
fn ordinary_retirement_overwritten_success_and_uninserted_partial_refusal() {
    let raw = br#"{"x":[{"":"old"}],"\u0078":["",{}],"z":[]}"#;
    let counts = scan(raw, None).unwrap();
    let inventory = ordinary_value_retirement_inventory(counts).unwrap();
    // Four source members, three array children: V=8, spans=12. Two x
    // spellings retire independently; old nested object/string retire on replace.
    assert_eq!((counts.spans, inventory.value_dispatches,
        inventory.string_owners, inventory.decoded_string_bytes,
        inventory.map_owners, inventory.drained_map_entries), (12, 8, 9, 6, 3, 4));
    assert_eq!((inventory.map_terminal_polls, inventory.map_node_releases,
        inventory.map_drain_descents, inventory.map_drain_ascent_successes,
        inventory.payload_allocator_release_calls), (3, 4, 4, 4, 13));
    let mut spans = vec![Span::EMPTY; counts.spans];
    scan(raw, Some(&mut spans)).unwrap();
    let build = || Builder { raw, spans: &spans,
        numeric: Cell::new(Meter { used: 0, limit: limits().max_number_work }) }.json(0);
    struct ResetFactories;
    impl Drop for ResetFactories {
        fn drop(&mut self) { FACTORIES.with(|state| state.set((0, None, None))); }
    }
    let _reset = ResetFactories;
    FACTORIES.with(|state| state.set((0, None, None)));
    let value = build().unwrap();
    // Independent Builder path: six strings + three arrays + four insertions.
    const SITES: usize = 13;
    assert_eq!(allocation_factories_for_test(), SITES);
    assert_eq!(value, serde_json::json!({"x":["",{}],"z":[]}));
    drop(value);
    // This literal sequence pins seams independently of observed factory count.
    // String seams precede allocation, NOT mid-string decoding. These are
    // occurrence bounds and control-path checks, not destructor-order probes.
    // Seam 6 refuses the root's first insertion: that map is still rootless
    // (one terminal poll, no nodes), although the pending item owns a map node.
    let seams = [
        "first x key", "old array", "old nested empty key", "old string",
        "old nested insertion", "first root insertion", "escaped x key",
        "replacement array", "replacement empty string",
        "pending replacement insertion", "z key after replacement",
        "empty z array", "z insertion",
    ];
    assert_eq!(seams.len(), SITES);
    for fail in 1..=SITES {
        FACTORIES.with(|state| state.set((0, Some(fail), None)));
        assert_eq!(build().unwrap_err(), Error::Factory, "{}", seams[fail - 1]);
        assert_eq!(allocation_factories_for_test(), fail);
        assert_eq!(ordinary_value_retirement_inventory(counts).unwrap(), inventory);
    }
    // Exact replacement boundary: at 10 the decoded incoming key and complete
    // new array item are pending; old subtree is still inserted. At 11 insert
    // has completed, so the old subtree and duplicate incoming key have already
    // reached their ordinary retirement endpoint, before z's string allocation.
    // Assert both real seams explicitly; no dynamic destructor ordering claim.
    for fail in [10, 11] {
        FACTORIES.with(|state| state.set((0, Some(fail), None)));
        assert_eq!(build().unwrap_err(), Error::Factory);
        assert_eq!(allocation_factories_for_test(), fail);
    }
    FACTORIES.with(|state| state.set((0, Some(14), None)));
    assert_eq!(build().unwrap(), serde_json::json!({"x":["",{}],"z":[]}));
    assert_eq!(allocation_factories_for_test(), SITES);
}

#[test]
fn ordinary_retirement_nonempty_unfinished_array_factory_seam() {
    let raw = br#"["kept","later"]"#;
    let counts = scan(raw, None).unwrap();
    let inventory = ordinary_value_retirement_inventory(counts).unwrap();
    // One array plus two string Values; two slots, nine decoded bytes.
    // Here the owner bound (three) beats decoded bytes: releases <= 2+3.
    assert_eq!(counts.spans, 3);
    assert_eq!(inventory, OrdinaryValueRetirementInventory {
        value_dispatches: 3, array_child_retirements: 2, string_owners: 3,
        decoded_string_bytes: 9, array_element_slots: 2, map_owners: 0,
        drained_map_entries: 0, duplicate_incoming_key_events: 0,
        duplicate_old_value_events: 0,
        map_terminal_polls: 0, map_node_releases: 0,
        map_drain_descents: 0, map_drain_ascent_successes: 0,
        payload_allocator_release_calls: 5,
    });
    let mut spans = vec![Span::EMPTY; counts.spans];
    scan(raw, Some(&mut spans)).unwrap();
    let build = || Builder { raw, spans: &spans,
        numeric: Cell::new(Meter { used: 0, limit: limits().max_number_work }) }.json(0);
    struct ResetFactories;
    impl Drop for ResetFactories {
        fn drop(&mut self) { FACTORIES.with(|state| state.set((0, None, None))); }
    }
    let _reset = ResetFactories;
    // Independent cutoff 3: array backing at 1, complete "kept" at 2,
    // "later" allocation refused at 3. ExactBuffer owns two requested slots
    // but only one initialized child. No mid-string failure seam is available.
    FACTORIES.with(|state| state.set((0, Some(3), None)));
    assert_eq!(build().unwrap_err(), Error::Factory);
    assert_eq!(allocation_factories_for_test(), 3);
    assert_eq!(ordinary_value_retirement_inventory(counts).unwrap(), inventory);
    FACTORIES.with(|state| state.set((0, Some(4), None)));
    assert_eq!(build().unwrap(), serde_json::json!(["kept", "later"]));
    assert_eq!(allocation_factories_for_test(), 3);
    // Source occurrence coverage only; destructor order is not observed here.
}

#[test]
fn ordinary_retirement_checked_refusal() {
    let counts = scan(br#"{"x":[""]}"#, None).unwrap();
    assert_eq!(ordinary_value_retirement_inventory(SourceCounts {
        spans: counts.spans - 1, ..counts }).unwrap_err(), Error::Schema);
    assert_eq!(ordinary_value_retirement_inventory(SourceCounts::default())
        .unwrap_err(), Error::Schema);
    assert_eq!(ordinary_value_retirement_inventory(SourceCounts {
        array_children: usize::MAX, ..counts }).unwrap_err(), Error::Overflow);
    // First sum fits, second V+E sum does not.
    assert_eq!(ordinary_value_retirement_inventory(SourceCounts {
        array_children: usize::MAX - 2, map_entries: 1, ..counts })
        .unwrap_err(), Error::Overflow);
    // Occurrence sums fit, but adding string releases to array slots does not.
    assert_eq!(ordinary_value_retirement_inventory(SourceCounts {
        spans: usize::MAX, array_children: usize::MAX - 1, decoded_string_bytes: 2,
        ..SourceCounts::default()
    }).unwrap_err(), Error::Overflow);
    for malformed in [
        SourceCounts { objects: counts.spans, ..counts },
        SourceCounts { largest_string: counts.decoded_string_bytes + 1, ..counts },
        SourceCounts { numbers: 1, number_bytes: 0, ..counts },
    ] {
        assert_eq!(ordinary_value_retirement_inventory(malformed).unwrap_err(), Error::Schema);
    }
    // Failed scan has no completed counts; never manufacture a partial inventory.
    assert_eq!(scan(br#"{"x":["",}"#, None).unwrap_err(), Error::Syntax);
}
