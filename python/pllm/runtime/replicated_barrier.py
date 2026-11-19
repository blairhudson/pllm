"""Drain existing three-role frozen waves without changing their wire schedule.

The caller's all_roles operation must await every role, including delivery ACKs.
This establishes router drain only, not native idleness or an admitted body entry.
"""

from dataclasses import dataclass


@dataclass
class BarrierDiagnostics:
    """Process-local cumulative starts, not wire bytes or performance credits.

    Outer advances include the terminal completion probe. Peer waves count only
    nonempty, validated frozen batches; completed waves require matching delivery
    ACKs from all roles. Control starts include failed/cancelled calls, not merely
    successful ACKs. Local controls are coordinator direct calls; remote controls
    are peer RPCs that pass the retired-attempt check, not confirmed sends or
    calls counted again at the receiving worker.
    No request identifiers, payloads, or native state are retained.
    """

    outer_advances: int = 0
    peer_waves: int = 0
    completed_peer_waves: int = 0
    local_controls: int = 0
    remote_controls: int = 0


def _wave_counts(states):
    if (type(states) not in (list, tuple) or len(states) != 3
            or any(type(state) is not dict or set(state) != {"sent"}
                   or type(state["sent"]) is not int or not 0 <= state["sent"] <= 16
                   for state in states)):
        raise ValueError("replicated dispatch acknowledgement differs")
    return tuple(state["sent"] for state in states)


async def drain_peer_waves(all_roles, *, diagnostics: BarrierDiagnostics | None = None):
    for _ in range(1024):
        # Freeze every sender before sending. Replies from a fast peer belong to
        # the next wave and cannot overtake a slow peer's prerequisite opening.
        sent = _wave_counts(await all_roles("prepare_dispatch"))
        if not any(sent):
            return
        if diagnostics is not None:
            diagnostics.peer_waves += 1
        delivered = _wave_counts(await all_roles("dispatch"))
        if delivered != sent:
            raise ValueError("replicated peer wave count differs")
        if diagnostics is not None:
            diagnostics.completed_peer_waves += 1
    raise ValueError("replicated peer round bound exceeded")
