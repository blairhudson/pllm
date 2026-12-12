from dataclasses import replace
from hashlib import sha256

import pytest

from program_pin_reference import (
    Dot, Matrix, NO_TENSOR, norm_bounds, program_digest, program_witness, seal_nodes,
)
from semantic_plan_reference import PLAN_SCHEMA, PLAN_SHA256, canonical_stream, semantic_plan
from source_digest_reference import EXPECTED_IEEE, EXPECTED_SOURCE, ROTARY, TENSORS, source_digests

LEDGER = "37d7ceb002ee1b5f0f144581b4b606501da2308e602afb8e4430855cad1dcd04"
PROGRAM = "c7c6c88cab1a431a80aa970dfa499762ba2d6dfe5690a25920cba74b772d8110"


def test_matrix_scan_consumes_rectangular_integer_rows_once():
    rows = ((-2, 0, 3), (4, -5, 1))
    assert Matrix.scan(map(iter, rows), 2, 3) == Matrix(2, 3, 10, 6, 55, 42)
    for height, width in ((1, 3), (3, 3), (2, 2), (2, 4)):
        with pytest.raises(ValueError):
            Matrix.scan(map(iter, rows), height, width)


def test_lowered_order_and_witness_counts():
    nodes, seals, _, _ = program_witness()
    assert [node.id.removeprefix("layer.0.") for node in nodes] == [
        "token_lookup", "input_norm", "q_linear", "k_linear", "v_linear",
        "q_heads", "k_heads", "v_heads", "rope_q", "rope_k", "key_append",
        "value_append", "key_view", "value_view", "attention_scores", "attention_scale",
        "causal_mask", "softmax", "attention_values", "attention_hidden", "o_proj",
        "attention_residual", "post_norm", "gate_proj", "up_proj", "silu",
        "gated_multiply", "down_proj", "mlp_residual", "final_norm", "last_hidden",
        "output_head", "token_selection", "token_feedback",
    ]
    assert len(seals) == len(set(seals)) == 34
    assert [i for i, node in enumerate(nodes) if node.dot] == [14, 18, 26]
    assert [i for i, node in enumerate(nodes) if node.affine] == [2, 3, 4, 23, 24]
    assert nodes[8].code == (8, 5, 1, 0, 0)
    assert nodes[9].code == (8, 6, 0, 0, 0)
    assert nodes[31].code == (1, 30, 0, NO_TENSOR, 0)  # Tied embedding.
    assert nodes[32].code == (16, 31, 0, 0, 0)
    assert nodes[33].code == (9, 32, 0, 0, 0)


def test_signed_scalar_row_and_affine_bounds():
    nodes, _, _, _ = program_witness()
    assert norm_bounds(2) == ((-5816, 5815), 33_833_021)
    expected = {
        0: ((1, 2, 2), (-2048, 2560), 10_747_904),
        1: ((1, 2, 2), (-5862, 5860), 34_398_225),
        2: ((1, 2, 2), (-3687, 3621), 16_638_241),
        8: ((1, 1, 2, 2), (-4084, 4084), 16_679_056),
        17: ((1, 1, 2, 2), (0, 4096), 33_554_432),
        18: ((1, 1, 2, 2), (-6290, 6798), 57_608_100),
        26: ((1, 2, 2), (-48672, 48688), 3_068_495_236),
        31: ((1, 3), (-4731, 4730), 32_228_329),
        33: ((1, 1), (0, 2), 4),
    }
    for index, witness in expected.items():
        node = nodes[index]
        assert (node.shape, node.scalar, node.energy) == witness

    q_projection = nodes[2].affine
    assert (q_projection.norm, q_projection.gamma, q_projection.beta) == (1, 1, NO_TENSOR)
    assert q_projection.normalized == 33_833_021
    assert q_projection.original == Matrix(2, 2, 3584, 3072, 7_864_320, 6_553_600)
    assert q_projection.weighted == Matrix(
        2, 2, 14_745_600, 12_681_216, 133_321_153_576_960, 111_054_969_372_672,
    )
    for proof in (node.affine for node in nodes if node.affine):
        # Checked-energy RMS has no beta; Q/K/V still have separate linear bias.
        assert (proof.beta, proof.beta_min, proof.beta_max, proof.beta_prefix,
                proof.beta_energy) == (NO_TENSOR, 0, 0, 0, 0)
    assert nodes[2].code[3] == 9
    assert q_projection.output_energy((64, -32)) == 16_638_241


def test_dot_inner_axes_and_raw_endpoints():
    nodes, _, _, _ = program_witness()
    assert nodes[14].dot == Dot(2, 16_679_056, 13_845_841, (-15_196_564, 15_196_564))
    assert nodes[18].dot == Dot(2, 33_554_432, 23_106_402, (-25_763_840, 27_844_608))
    assert nodes[18].dot.right == 2 * 3399 ** 2  # One value per retained row.
    assert nodes[18].dot.right != nodes[13].energy
    assert nodes[26].dot == Dot(1, 8_589_934_592, 11_985_444, (-199_360_512, 199_426_048))


def test_ordered_seals_ledger_and_program_pin():
    nodes, seals, ledger, program = program_witness()
    assert [seals[i].hex() for i in (0, 2, 18, 33)] == [
        "c9e3665f230bdd4e2eb5b6af5bd69fdd889f399531e5400593b64da13d72cb88",
        "52f3ff920658cccba93089520e40b31796c3d01a4dc0df190360f1ecf604e416",
        "9108111ce99862a6d820c32e7b843ac36947c0da384d8656b4de0bc258b9b5a3",
        "1d30af3be329a7b85dc64218b64d226bd6a33f461a0182232cfd28f78b8bb2c1",
    ]
    assert ledger == LEDGER
    assert program == PROGRAM
    context, _ = seal_nodes(nodes, bytes.fromhex(EXPECTED_SOURCE), PLAN_SHA256)
    assert sha256(context + b"".join(reversed(seals))).hexdigest() != ledger
    _, swapped = seal_nodes(nodes[:2] + (nodes[3], nodes[2]) + nodes[4:],
                            bytes.fromhex(EXPECTED_SOURCE), PLAN_SHA256)
    assert swapped[2] != seals[3]  # Index itself is also sealed.


def test_decode_only_rename_rebinds_every_seal_without_relowering():
    variant = semantic_plan()
    old, new = "layer.0.q_linear", "layer.0.q_linear_plan_only"
    for op in variant["decode"]["operations"]:
        if op["id"] == old:
            op["id"] = new
        op["inputs"] = [new if name == old else name for name in op["inputs"]]

    semantic = sha256(canonical_stream(PLAN_SCHEMA, variant)).hexdigest()
    assert semantic == "b7668c7d403a1d6fdb9ecffbfb855cf0d403115a68700fb574f277fc7443823b"
    nodes, seals, _, _ = program_witness()
    mutated_nodes, mutated_seals, mutated_ledger, mutated_program = program_witness(variant)
    assert mutated_nodes == nodes
    assert all(a != b for a, b in zip(seals, mutated_seals, strict=True))
    assert mutated_ledger == "22957fa630b3a99958b36f26d7ae379f4f8cdd6076a3c2388b5b31dd48b30c60"
    assert mutated_program == "accea66eb8b9af6397cfb35bc8527558f44a01c5dc54a3774e072c801e0efaf3"


def test_affine_row_l1_only_rebinds_node_two_and_program():
    nodes, seals, ledger, program = program_witness()
    node = nodes[2]
    proof = node.affine
    assert proof.weighted.row_l1 == 14_745_600
    weighted = replace(proof.weighted, row_l1=14_745_601)
    mutant = replace(proof, weighted=weighted)
    assert weighted.operator_bound() == proof.weighted.operator_bound() == weighted.frobenius
    assert mutant.output_energy((64, -32)) == proof.output_energy((64, -32))
    # Positive and negative weight sums for each of the two Q projection rows.
    for positive, negative in ((1024, -512), (2048, -1536)):
        for prefix in (False, True):
            assert mutant.raw_bounds(positive, negative, prefix=prefix) == proof.raw_bounds(
                positive, negative, prefix=prefix,
            )

    # The negative changes one serialized proof field after deriving all bounds.
    # Both sides use the same untouched IEEE/Q12 source and semantic plan.
    variant_node = replace(node, affine=mutant)
    assert replace(variant_node, affine=proof) == node
    variant = nodes[:2] + (variant_node,) + nodes[3:]
    ieee, q12 = source_digests(TENSORS, ROTARY)
    semantic = sha256(canonical_stream(PLAN_SCHEMA, semantic_plan())).hexdigest()
    assert (ieee, q12, semantic) == (EXPECTED_IEEE, EXPECTED_SOURCE, PLAN_SHA256)
    source = bytes.fromhex(q12)
    baseline_context, _ = seal_nodes(nodes, source, semantic)
    context, mutant_seals = seal_nodes(variant, source, semantic)
    assert context == baseline_context
    assert [i for i, (a, b) in enumerate(zip(seals, mutant_seals, strict=True)) if a != b] == [2]
    assert mutant_seals[2].hex() == "eda84f74b97afeff55eed29b9ba0957bbdc5fbaab3186dd46e841d004ffad86b"
    mutant_ledger = sha256(context + b"".join(mutant_seals)).digest()
    assert mutant_ledger.hex() != ledger
    assert mutant_ledger.hex() == "8778ab4a08342c7bba6567caf82251be02ce73ad1ec9675a2143cd4102ad538f"
    mutant_program = program_digest(variant, mutant_ledger, source, semantic)
    assert mutant_program != program
    assert mutant_program == "3a5dbb2e0d3c5c18cf54b7554bffc6cdac311a45882126058ba388ac3d0d8b3f"
