//! Actual expanded schedule reads only; no compact seal or admission claim.
use super::*;

#[test]
fn actual_expanded_imports_issue_reconstruct_overlap_and_retire_tokens() {
    let (config, sources, _) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
    let program = Program::compile_with_weights(&config, 2, 2, &sources, WeightMode::Public)
        .unwrap();
    assert_eq!(program.storage_kind(), "expanded");
    let access = program.schedule_access();
    let count = program.input_count();
    assert_eq!(count, access.input_count().unwrap());
    let secret = (0..count).find(|&i| {
        access.node(i).unwrap().kind() == program::schedule_access::Kind::Input
    }).unwrap();
    assert!(secret > 0);
    for i in 0..secret {
        assert_eq!(access.node(i).unwrap().kind(), program::schedule_access::Kind::PublicInput);
    }
    assert_eq!(secret + 1, count);
    assert_eq!(access.node(secret).unwrap().input_name().unwrap(), "input.tokens");
    assert_eq!(access.node(secret).unwrap().lanes(), 2);

    fn reconstruct(chunk: &SourceChunk) -> Zeroizing<Vec<u64>> {
        let mut clear = Zeroizing::new(Vec::new());
        let bytes = chunk.shares[0].len();
        assert!(chunk.shares.iter().all(|share| share.len() == bytes));
        assert_eq!(bytes % 16, 0);
        for offset in (0..bytes).step_by(16) {
            let mut sum = 0u64;
            for party in 0..3 {
                let share = &chunk.shares[party][offset..offset + 16];
                let next = &chunk.shares[(party + 1) % 3][offset..offset + 8];
                assert_eq!(&share[8..], next);
                sum = sum.wrapping_add(u64::from_le_bytes(share[..8].try_into().unwrap()));
            }
            clear.push(sum);
        }
        clear
    }

    // Builder is private to program.rs. Reuse the real two-token compiler
    // fixture, rather than invent a CHUNK+1 schedule or a CompiledSource owner.
    let mut owner = bounded_test_collector();
    owner.phase(0, 0, 1, |state, _, _| {
        state.tokens = Zeroizing::new(vec![1]);
        state.issued = 0;
        assert!(matches!(issue_chunk(access, count, state), Err(Error::Binding)));
        assert_eq!(state.issued, secret); // Public prefix was skipped before refusal.
        assert_eq!(&*state.tokens, &[1]);
        state.tokens = Zeroizing::new(vec![1, 2]);
        for offset in [2, 3, CHUNK, usize::MAX] {
            state.issue_offset = offset;
            assert!(matches!(issue_chunk(access, count, state), Err(Error::Binding)));
            assert_eq!((state.issued, state.issue_offset), (secret, offset));
            assert_eq!(&*state.tokens, &[1, 2]);
        }

        state.issued = 0;
        state.issue_offset = 0;
        let full = issue_chunk(access, count, state)?.unwrap();
        assert_eq!((&*full.key, full.offset), ("input.tokens", 0));
        let mut clear = reconstruct(&full);
        assert_eq!(&*clear, &[1, 2]);
        assert!(state.tokens.is_empty()); // Vec::zeroize clears initialized length.
        assert_eq!((state.issued, state.issue_offset), (count, 0));
        assert!(issue_chunk(access, count, state)?.is_none());

        // Independently issue an overlapping suffix using the same real import.
        state.tokens = Zeroizing::new(vec![1, 2]);
        state.issued = secret;
        state.issue_offset = 1;
        let suffix = issue_chunk(access, count, state)?.unwrap();
        assert_eq!((&*suffix.key, suffix.offset), ("input.tokens", 1));
        let mut overlap = reconstruct(&suffix);
        assert_eq!(&*overlap, &clear[1..]);
        assert!(state.tokens.is_empty());
        assert_eq!((state.issued, state.issue_offset), (count, 0));
        assert!(issue_chunk(access, count, state)?.is_none());
        clear.zeroize();
        overlap.zeroize();
        assert!(clear.is_empty() && overlap.is_empty());
        // SourceChunk owns Zeroizing share buffers; both drop here.
        Ok(())
    }).unwrap();
}
