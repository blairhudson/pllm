use super::*;

use CoefficientCarryRole::{Client, Provider};

pub(crate) const CONTEXT: Context = Context {
    plan: [11; 32],
    session: [22; 32],
    operation: [33; 32],
    first_tensor_index: 42,
};

fn parties() -> ([CoefficientCarryParty; 2], Resources) {
    let ([client, provider], resources) = issue_generated_coefficient_carry(CONTEXT).unwrap();
    (
        [
            client.import(Client, CONTEXT).unwrap(),
            provider.import(Provider, CONTEXT).unwrap(),
        ],
        resources,
    )
}

pub(crate) fn local_words(phase: u128, role: CoefficientCarryRole) -> [u64; 3] {
    assert!(phase < Q);
    let numerator = u128::from(T) * phase + if role == Provider { Q / 2 } else { 0 };
    let remainder = numerator % Q;
    [
        remainder as u64 & (RADIX - 1),
        (remainder >> LIMB_BITS) as u64,
        (numerator / Q) as u64,
    ]
}

pub(crate) fn exact_oracle(provider: u128, client: u128) -> i64 {
    let t = u128::from(T);
    let phase = (provider + client) % Q;
    let nearest = ((2 * t * phase + Q) / (2 * Q)) % t;
    (nearest as i64 + (T / 2) as i64).rem_euclid(T as i64) - (T / 2) as i64
}

fn staged_result(provider_phase: u128, client_phase: u128) -> i64 {
    let provider_input = local_words(provider_phase, Provider);
    let client_input = local_words(client_phase, Client);
    staged_words(provider_input, client_input)
}

fn staged_words(provider_input: [u64; 3], client_input: [u64; 3]) -> i64 {
    let ([mut client, mut provider], resources) = parties();
    let client_start = client.start(&client_input).unwrap();
    let provider_start = provider.start(&provider_input).unwrap();
    assert_eq!(
        [provider_start.len(), client_start.len()],
        resources.phase_bytes[0]
    );
    let Progress::Open(provider_reply) = provider.advance(&client_start).unwrap() else {
        panic!("provider did not send garbled input labels");
    };
    let Progress::Open(client_reply) = client.advance(&provider_start).unwrap() else {
        panic!("client did not send second-stage header");
    };
    assert_eq!(
        [provider_reply.len(), client_reply.len()],
        resources.phase_bytes[1]
    );
    let Progress::Complete(client_share) = client.advance(&provider_reply).unwrap() else {
        panic!("client did not finish evaluation");
    };
    let Progress::Complete(provider_share) = provider.advance(&client_reply).unwrap() else {
        panic!("provider did not release its mask share");
    };
    assert_eq!(client_share.len(), 1);
    assert_eq!(provider_share.len(), 1);
    assert!(matches!(client.start(&client_input), Err(Error::Consumed)));
    assert!(matches!(
        provider.advance(&client_reply),
        Err(Error::Consumed)
    ));
    // Test-only assembly, after both roles have consumed their material.
    client_share[0].wrapping_add(provider_share[0]) as i64
}

#[test]
fn generated_role_local_crt_divmod_handoff() {
    // Exact words pinned by test_native_carry_handoff_words in the generated
    // Python polynomial fixture (provider first, client second).
    for (provider, client, expected) in [
        (
            [5_145_896_379, 14_367_649_644, 185_795_773],
            [4_330_766_764, 19_991_928_981, 902_348_484],
            14_451_584,
        ),
        (
            [43_698_795_267, 49_429_757_602, 624_057_014],
            [51_782_165_911, 53_648_978_272, 435_184_074],
            -14_451_584,
        ),
        (
            [42_682_382_716, 62_369_582_303, 1_010_802_892],
            [44_156_167_813, 6_349_574_946, 351_143_275],
            288_253_495,
        ),
    ] {
        assert_eq!(staged_words(provider, client), expected);
    }
}

#[test]
fn exact_resources_for_one_coefficient() {
    let (_, resources) = parties();
    assert_eq!(
        resources,
        Resources {
            key_bytes: [10_088, 28_537],
            phase_bytes: [[78, 183], [5118, 78]],
            ciphertext_bytes: 21_440,
            constant_bytes: 1_216,
            public_metadata_bytes: 32_498,
            allocation_bytes: 1_974_272,
        }
    );
}

#[test]
fn generated_public_schedule_binding_is_pinned() {
    // Calculated from the ordered public wire addresses and gate indices for
    // this fixture's Context. No labels, mask bits, or nonce enter the hash.
    const BINDING: [u8; 32] = [
        0xad, 0x31, 0x80, 0x96, 0x21, 0x2a, 0xd3, 0xcb, 0x59, 0x0c, 0x8e, 0xf5, 0xc3, 0xb3, 0x3e,
        0x9c, 0x09, 0xa3, 0x67, 0x4c, 0xfa, 0xf7, 0xc8, 0xf2, 0xa4, 0x8c, 0xdc, 0x37, 0x3d, 0xde,
        0xa1, 0xd5,
    ];
    // Independently reproduced from the gate recipe behind the pinned binding.
    const PUBLIC_DIGEST: [u8; 32] = [
        0x3d, 0xe5, 0x3b, 0x31, 0x94, 0x5e, 0xbf, 0x16, 0x48, 0x37, 0xe8, 0x9e, 0xd3, 0xab, 0x2c,
        0xd2, 0x32, 0x61, 0xe8, 0xe2, 0xe6, 0x6e, 0xee, 0x59, 0x8c, 0xcd, 0x27, 0x73, 0x04, 0xf1,
        0xc9, 0x72,
    ];
    let schedule = record_generated_coefficient_carry().unwrap();
    assert_eq!(schedule.digest(), PUBLIC_DIGEST);
    let binding = crate::shared_circuit::schedule_binding(
        CONTEXT,
        &WIDTHS,
        OUTPUT_BITS,
        OUTPUTS,
        schedule.digest(),
    );
    assert_eq!(binding, BINDING);

    let mut issuances = Vec::new();
    for _ in 0..2 {
        let ([mut client, mut provider], _) = parties();
        assert!(client.party.matches_schedule(&schedule));
        assert!(provider.party.matches_schedule(&schedule));
        let client_open = client.start(&[0; 3]).unwrap();
        let provider_open = provider.start(&[0; 3]).unwrap();
        assert_eq!(&client_open[8..40], &BINDING);
        assert_eq!(&provider_open[8..40], &BINDING);
        assert_eq!(client_open[40..72], provider_open[40..72]);
        assert_eq!([client_open[73], provider_open[73]], [1, 0]);
        issuances.push(client_open);
    }
    assert_ne!(issuances[0][40..72], issuances[1][40..72]);
}

#[test]
fn centered_thresholds_wrap_and_signed_extrema() {
    let t = u128::from(T);
    let h = t / 2;
    // Take the integer phase nearest each target rounding bin. Split it into
    // two canonical shares; the upper bins exercise the second threshold.
    for bin in [
        0,
        1,
        h - 1,
        h,
        h + 1,
        h + 2,
        t - 1,
        t,
        t + 1,
        t + h,
        t + h + 1,
        t + h + 2,
        2 * t - 1,
        2 * t,
    ] {
        let phase_sum = ((Q * bin + t / 2) / t).min(2 * Q - 2);
        let provider = phase_sum.min(Q - 1);
        let client = phase_sum - provider;
        assert_eq!((2 * t * phase_sum + Q) / (2 * Q), bin);
        let expected = ((bin + h) % t) as i64 - h as i64;
        assert_eq!(exact_oracle(provider, client), expected);
        assert_eq!(staged_result(provider, client), expected);
    }
    for dot in [-14_451_584_i64, 14_451_584] {
        let phase = (Q * u128::from(dot.rem_euclid(T as i64) as u64) + t / 2) / t;
        assert_eq!(exact_oracle(Q - 1, phase + 1), dot);
        assert_eq!(staged_result(Q - 1, phase + 1), dot);
    }
}

fn phase_for_remainder(remainder: u128, role: CoefficientCarryRole) -> u128 {
    // Solve T*phase = adjusted + k*Q, avoiding a product of two 72-bit words.
    let t = u128::from(T);
    let q_inverse_mod_t = 497_185_684;
    assert_eq!((Q * q_inverse_mod_t) % t, 1);
    let offset = if role == Provider { Q / 2 } else { 0 };
    let adjusted = (remainder + Q - offset) % Q;
    let k = ((t - adjusted % t) * q_inverse_mod_t) % t;
    (adjusted + k * Q) / t
}

#[test]
fn wide_q_comparison_retains_low_limb_carry() {
    let radix = u128::from(RADIX);
    for total in [Q - 1, Q, Q + 1] {
        for (provider_remainder, expect_low_carry) in [(2, false), (radix - 1, true)] {
            let provider = phase_for_remainder(provider_remainder, Provider);
            let client = phase_for_remainder(total - provider_remainder, Client);
            let [pl, ph, _] = local_words(provider, Provider);
            let [cl, ch, _] = local_words(client, Client);
            assert_eq!(u128::from(pl + cl) + u128::from(ph + ch) * radix, total);
            assert_eq!(pl + cl >= RADIX, expect_low_carry);
            assert_eq!(
                staged_result(provider, client),
                exact_oracle(provider, client)
            );
        }
    }
    // The wide sum needs bit 72 when both remainders are near Q.
    let provider = phase_for_remainder(Q - 1, Provider);
    let client = phase_for_remainder(Q - 1, Client);
    assert_eq!(
        staged_result(provider, client),
        exact_oracle(provider, client)
    );
}

#[test]
fn ideal_rounding_with_covered_and_near_half_generated_phases() {
    let t = u128::from(T);
    let covered = Q.div_ceil(t) + Q / (4 * t);
    assert!(3 * (t * covered - Q) < Q);
    assert_eq!(exact_oracle(Q - 1, covered + 1), 1);
    assert_eq!(staged_result(Q - 1, covered + 1), 1);

    // The documented source-derived RNS model gives 288_253_494 here;
    // this path must implement ideal rounding. No HE backend runs here.
    let near_half = 1_267_804_416_154_685_797_943;
    assert_eq!((t * near_half) % Q, (Q + 1) / 2);
    assert_eq!(exact_oracle(Q - 1, near_half + 1), 288_253_495);
    assert_eq!(staged_result(Q - 1, near_half + 1), 288_253_495);
}

#[test]
fn refuses_wrong_import_role_or_context() {
    let ([client, provider], _) = issue_generated_coefficient_carry(CONTEXT).unwrap();
    assert!(matches!(
        client.import(Provider, CONTEXT),
        Err(Error::Context)
    ));
    let other_lane = Context {
        first_tensor_index: CONTEXT.first_tensor_index + 1,
        ..CONTEXT
    };
    assert!(matches!(
        provider.import(Provider, other_lane),
        Err(Error::Context)
    ));
}

#[test]
fn wrong_shape_and_out_of_range_words_retire_material() {
    let q_words = [Q as u64 & (RADIX - 1), (Q >> LIMB_BITS) as u64, 0];
    for bad in [
        vec![],
        vec![0; 2],
        vec![0; 4],
        vec![RADIX, 0, 0],
        vec![0, RADIX, 0],
        q_words.to_vec(),
        vec![0, 0, T],
    ] {
        let ([mut client, _], _) = parties();
        assert!(matches!(client.start(&bad), Err(Error::Domain)));
        assert!(matches!(client.start(&[0; 3]), Err(Error::Consumed)));
    }
    let ([mut client, mut provider], _) = parties();
    assert!(matches!(provider.start(&[0, 0, T + 1]), Err(Error::Domain)));
    assert!(matches!(provider.start(&[0; 3]), Err(Error::Consumed)));
    client.cancel();
    assert!(matches!(client.start(&[0; 3]), Err(Error::Consumed)));
}

#[test]
fn invalid_peer_role_shape_and_issuance_retire_material() {
    let ([_, mut unrelated_provider], _) = parties();
    let unrelated_start = unrelated_provider.start(&[0; 3]).unwrap();
    for (field, wrong_value) in [(73, 1), (74, 2), (72, 1)] {
        let ([mut client, mut provider], _) = parties();
        let mut frame = provider.start(&[0; 3]).unwrap();
        client.start(&[0; 3]).unwrap();
        frame[field] = wrong_value;
        assert!(matches!(client.advance(&frame), Err(Error::Context)));
        assert!(matches!(client.start(&[0; 3]), Err(Error::Consumed)));
    }
    let ([mut client, _], _) = parties();
    client.start(&[0; 3]).unwrap();
    assert!(matches!(
        client.advance(&unrelated_start),
        Err(Error::Context)
    ));
    assert!(matches!(
        client.advance(&unrelated_start),
        Err(Error::Consumed)
    ));
}
