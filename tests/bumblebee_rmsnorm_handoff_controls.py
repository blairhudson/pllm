"""Standalone generated dry controls, with native, material and child creation blocked."""

from copy import copy, deepcopy
from dataclasses import replace
from fractions import Fraction
import json
import sys
from unittest.mock import patch
from warnings import catch_warnings, filterwarnings


class _NoNative:
    def find_spec(self, name, path=None, target=None):
        if name in ("pllm._native", "tenseal"):
            raise AssertionError(f"unexpected import: {name}")


sys.meta_path.insert(0, _NoNative())

import numpy as np

from examples.benchmarks import qwen_bumblebee_rmsnorm_handoff as handoff


# Out-of-band fixture expectations: fixed generated source and request, not
# derived from the presented preparation or receipt during admission.
PINS = handoff._Pins(
    "eef1964cd44c1e84e527026072229f9304989d661bc66d7ca93e34de48c88823",
    "1782ab0c63e384a7294648a70b0e3a39e92a3e642df02867aaf8de487246356b",
    "71a7eb6edad072cd08651f353a087ce8dc2818fe5f86080cd91cc21294da793a",
    "faf27ef4e4f37558b2cdeed8350e14bd2dda1c8d5f0a8e9b87e869c50f22a8ce",
)


def _roles():
    return handoff._Role(object(), b"a" * 32), handoff._Role(object(), b"b" * 32)


def _issue(roles=None, inputs=None, **changes):
    raw, gamma, *sources = handoff.generated.fixture() if inputs is None else inputs
    defaults = dict(pins=PINS, roles=_roles() if roles is None else roles,
                    session=b"s" * 32, request=b"r" * 32)
    return handoff._DryHandoff(raw, gamma, tuple(sources), **(defaults | changes))


def _refuse(phrase, call, *, error_type=ValueError):
    try:
        call()
    except error_type as error:
        assert phrase in str(error), str(error)
        return str(error)
    raise AssertionError(f"expected refusal: {phrase}")


def _forbidden(*args, **kwargs):
    raise AssertionError("unexpected material, pinned read, publication, child or quote")


def _candidates(grants, roles):
    return tuple((grant, role.owner, role.peer) for grant, role in zip(grants, roles, strict=True))


def _verify_terminal(dry, candidates, faults, name):
    faults[f"{name}_later_pair"] = _refuse("pair not claimable", lambda: dry.bind_pair(*candidates))
    faults[f"{name}_replay"] = _refuse("already consumed", lambda: dry.claim(dry.prepared, _forbidden))
    assert dry._grants == ()
    faults[f"{name}_no_execution"] = _refuse(
        "not issued", lambda: handoff._resident._check_issued(dry.prepared, context=True),
    )


def _test_pair(faults, case, change):
    roles = _roles()
    dry = _issue(roles)
    grants = dry.claim(dry.prepared, lambda quote: True)
    candidates = _candidates(grants, roles)
    aliases = dry, dry
    faults[case] = _refuse("missing or wrong role", lambda: dry.bind_pair(*change(candidates)))
    _verify_terminal(dry, candidates, faults, case)
    for index, alias in enumerate(aliases, 1):
        faults[f"{case}_saved_pair_alias_{index}"] = _refuse(
            "pair not claimable", lambda: alias.bind_pair(*candidates),
        )


def _copy_refusals(dry, faults, stage):
    for copier in (copy, deepcopy):
        faults[f"{copier.__name__}_issuer_{stage}"] = _refuse(
            "dry RMSNorm issuers cannot be copied", lambda: copier(dry), error_type=TypeError,
        )


def _inputs(faults):
    faults["wrong_producer_pin"] = _refuse("fixture", lambda: _issue(pins=replace(PINS, fixture="0" * 64)))
    faults["wrong_domain_contract"] = _refuse("numeric contract", lambda: _issue(pins=replace(PINS, contract="0" * 64)))
    faults["wrong_execution_pin"] = _refuse("differ from pin", lambda: _issue(pins=replace(PINS, execution="0" * 64)))
    faults["wrong_request"] = _refuse("differ from pin", lambda: _issue(request=b"x" * 32))
    faults["wrong_epsilon"] = _refuse("expectations", lambda: _issue(epsilon=Fraction("0.000002")))
    data = handoff.generated.fixture()
    data[1][0] = np.float32(-1)
    faults["wrong_gamma"] = _refuse("gamma", lambda: _issue(inputs=data))
    with patch.object(handoff.screen, "NORMALIZATION", "wrong-cast-order"):
        faults["wrong_cast_order"] = _refuse("contract", _issue)
    original_book = handoff._wide.codebook

    def wrong_scale(profile, gamma):
        book = original_book(profile, gamma)
        return replace(book, scale=book.scale * 2)

    with patch.object(handoff._wide, "codebook", wrong_scale):
        faults["wrong_quantizer_scale"] = _refuse("contract", _issue)

    original_encode = handoff._wide.Codebook.encode

    def wrong_rounding(book, normalized):
        low, high = original_encode(book, normalized)
        low[-1] = 1
        return low, high

    with patch.object(handoff._wide.Codebook, "encode", wrong_rounding):
        faults["wrong_encoded_rounding"] = _refuse("nearest-even", _issue)

    roles = _roles()
    faults["duplicate_peer"] = _refuse("expectations", lambda: _issue((roles[0], replace(roles[1], peer=roles[0].peer))))
    faults["duplicate_owner"] = _refuse("expectations", lambda: _issue((roles[0], replace(roles[1], owner=roles[0].owner))))


def _planes(faults):
    prepared = _issue().prepared
    pin = PINS.execution
    assert handoff._execution_pin(prepared) == pin
    assert prepared.query_planes is prepared.keys[-1][-1][1]
    split = tuple(plane for plane in prepared.query_planes)
    faults["byte_equal_split_row"] = _refuse(
        "row handle", lambda: handoff._execution_pin(replace(prepared, query_planes=split)),
    )
    rows = prepared.keys[-1]
    faults["wrong_position_order"] = _refuse(
        "row handle",
        lambda: handoff._execution_pin(replace(prepared, keys=(*prepared.keys[:-1], (rows[1], rows[0], *rows[2:])))),
    )
    low, high = rows[0][1]
    faults["same_bytes_wrong_shape"] = _refuse(
        "activation planes", lambda: handoff._planes_digest((low.reshape(1, -1), high)),
    )
    faults["same_bytes_wrong_type"] = _refuse(
        "activation planes", lambda: handoff._planes_digest((low.view(np.uint8), high)),
    )
    half = low[:len(low) // 2]
    symmetric = handoff._wide._freeze_array(np.concatenate((half, half[::-1])))
    assert symmetric.tobytes() == symmetric[::-1].tobytes()
    faults["same_bytes_wrong_layout"] = _refuse(
        "shape or order", lambda: handoff._planes_digest((symmetric[::-1], high)),
    )
    read_only_owner = low.copy()
    read_only_owner.flags.writeable = False
    faults["writable_backing"] = _refuse(
        "immutable bytes", lambda: handoff._planes_digest((read_only_owner, high)),
    )
    assert handoff._planes_digest((low, high)) != handoff._planes_digest((high, low))
    faults["swapped_low_high_changes_digest"] = True
    packed = prepared.keys[3]
    wrong_packed = (handoff._wide._freeze_array(packed[0]), *packed[1:])
    faults["byte_equal_packed_substitution"] = _refuse(
        "packed K", lambda: handoff._execution_pin(
            replace(prepared, keys=(*prepared.keys[:3], wrong_packed, *prepared.keys[4:]))),
    )


def _ties(faults):
    gamma = np.ones(handoff._key.WIDTH, dtype="<f4")
    book = handoff._wide.codebook("radix255", gamma)
    half_codes = (0.5, 1.5, 2.5, -0.5, -1.5, -2.5)
    row = np.zeros_like(gamma)
    row[:len(half_codes)] = np.array(half_codes) * float(book.scale)
    radius_squared = handoff._key.WIDTH * Fraction(handoff._wide.DOMAIN_SLACK)**2
    lo, hi = handoff.screen._check_row(row, book, radius_squared)
    actual = (lo.astype(int) + 255 * hi.astype(int))[:len(half_codes)].tolist()
    assert actual == [0, 2, 2, 0, -2, -2]
    faults["signed_nearest_even_tie_codes"] = actual


def _gates(faults):
    for name, first_bound in (("softmax_limit", 1), ("signed_gap", 2**62)):
        dry = _issue()
        score_scale = dry.prepared.composition.projection.floor_scale * dry.prepared.keys[1][0].floor_scale
        bad = 4 * score_scale + first_bound if name == "softmax_limit" else first_bound
        bounds = ((bad, 0, 0, 0, 0),) + ((0,) * 5,) * 13
        with patch.object(dry._screen, "run", return_value={"intersected_bounds": bounds}):
            faults[name] = _refuse("public logit bound", lambda: dry.claim(dry.prepared, _forbidden))
        faults[f"{name}_replay"] = _refuse("already consumed", lambda: dry.claim(dry.prepared, _forbidden))

    dry = _issue()
    values = dry.prepared.composition.kv.values
    first = values[0]
    floor_bounds = handoff._wide.RadixProjection.floor_bounds
    exact_first = 2**41 - sum(row.floor_bounds[0] for row in values[1:])

    def weighted_boundary(row):
        bounds = floor_bounds.fget(row)
        return (exact_first, *bounds[1:]) if row is first else bounds

    with patch.object(handoff._wide.RadixProjection, "floor_bounds", property(weighted_boundary)):
        faults["weighted_equal_limit"] = _refuse("strict signed gap", lambda: dry.claim(dry.prepared, _forbidden))
    faults["weighted_limit_replay"] = _refuse("already consumed", lambda: dry.claim(dry.prepared, _forbidden))


def main():
    faults = {}
    _inputs(faults)
    _planes(faults)
    _ties(faults)
    roles = _roles()
    dry = _issue(roles)
    _copy_refusals(dry, faults, "issued")
    faults["prepared_copy"] = _refuse(
        "not issued", lambda: dry.claim(replace(dry.prepared), _forbidden),
    )
    quote_seen = {}

    def admit(quote):
        faults["reentry_during_reprice"] = _refuse(
            "already consumed", lambda: dry.claim(dry.prepared, _forbidden),
        )
        quote_seen.update(quote)
        return True

    grants = dry.claim(dry.prepared, admit)
    _copy_refusals(dry, faults, "claimed")
    assert grants[0] is not grants[1] and grants[0].role == 0 and grants[1].role == 1
    assert grants[0].binding == grants[1].binding
    assert quote_seen["provisional_rmsnorm_proof_bytes"] == 158_924_800
    subtotal = sum(quote_seen[name] for name in (
        "base_score_subtotal_bytes", "inventory_with_copies_bytes", "frames_bytes", "tensors_bytes",
        "metadata_bytes", "report_and_oracles_bytes", "snapshot_overlap_bytes", "proof_work_bytes",
        "provisional_rmsnorm_proof_bytes",
    ))
    assert quote_seen["subtotal_bytes"] == subtotal
    assert quote_seen["margin_bytes"] == (subtotal + 3) // 4
    assert quote_seen["launch_available_bytes"] == subtotal + (subtotal + 3) // 4 + quote_seen["reserve_bytes"]
    candidates = _candidates(grants, roles)
    first_alias, second_alias = dry, dry
    first_alias.bind_pair(*candidates)
    faults["success_saved_pair_second_alias"] = _refuse(
        "pair not claimable", lambda: second_alias.bind_pair(*candidates),
    )
    _copy_refusals(dry, faults, "retired")
    _verify_terminal(dry, candidates, faults, "success_retirement")
    veto = _issue()
    faults["quote_veto"] = _refuse("reprice refused", lambda: veto.claim(veto.prepared, lambda quote: False))
    _verify_terminal(veto, (None, None), faults, "veto_retirement")
    _test_pair(faults, "missing_second", lambda pair: pair[:1])
    _test_pair(faults, "wrong_second_peer", lambda pair: (pair[0], (*pair[1][:2], b"x" * 32)))
    _test_pair(faults, "wrong_second_owner", lambda pair: (pair[0], (pair[1][0], object(), pair[1][2])))
    _test_pair(faults, "wrong_second_grant", lambda pair: (pair[0], (replace(pair[1][0]), *pair[1][1:])))
    _test_pair(faults, "swapped_roles", lambda pair: pair[::-1])
    changed = _issue(roles)
    changed_grants = changed.claim(changed.prepared, lambda quote: True)
    changed_candidates = _candidates(changed_grants, roles)
    final_plane = changed.prepared.query_planes[0]
    with catch_warnings():
        filterwarnings("ignore", "Setting the shape on a NumPy array", DeprecationWarning)
        final_plane.shape = (1, handoff._key.WIDTH)  # Bytes immutable; ndarray metadata is not.
    faults["post_claim_same_bytes_wrong_shape"] = _refuse(
        "activation planes", lambda: changed.bind_pair(*changed_candidates),
    )
    _verify_terminal(changed, changed_candidates, faults, "post_claim_shape")
    _gates(faults)
    print(json.dumps({"pair": "pass; both grants retired", "binding_sha256": grants[0].binding,
                      "generated_quote_estimate": quote_seen, "faults": faults}, indent=2, sort_keys=True))


if __name__ == "__main__":
    with (patch.object(handoff._key, "_read_bounded_checkpoint", _forbidden),
          patch.object(handoff._resident, "_read_joined_source", _forbidden),
          patch("pllm.runtime.shared_mpc.ReferenceDealer", _forbidden),
          patch("subprocess.Popen", _forbidden), patch("os.posix_spawn", _forbidden),
          patch("os.fork", _forbidden)):
        main()
