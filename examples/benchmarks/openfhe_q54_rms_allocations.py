"""CPU-only view of raw-prefix windows sampled by the Q54 allocation parser.

Uses the full repack replay for its split limits and custody/order checks.
Per-window coefficient counts exclude installed keys. Native stock windows
report measured metadata and partition bounds separately.
"""

from dataclasses import dataclass

from examples.benchmarks import openfhe_q54_measurement_repack as repack
from examples.benchmarks import openfhe_q54_measurement_rms as rms


_STAGES = frozenset({
    "restore_publish", "key_append_raw", "value_append_raw", "score_clone", "score_drop",
    "value_clone", "value_prefix_drop", "seal_once", "retire_raw_key", "retire_raw_value",
    "attention_keys_import", "attention_entry",
})
_PENDING = frozenset({"operation_pair", "pre_drop", "mod_down"})


@dataclass(frozen=True)
class Window:
    site: rms.Site
    entering_limbs: int
    peak_limbs: int
    closing_limbs: int
    key_import_peak_bytes: int


def raw_prefix_windows(events=None):
    """Summarize the exact raw-prefix trace, including unpublished CT limbs."""
    events = repack.generated_events(raw_prefix=True) if events is None else tuple(events)
    phases = repack.replay(events, raw_prefix=True)
    if not all(phase.split_fits for phase in phases):
        raise ValueError("raw-prefix replay exceeds split reservation")
    return _windows(events)


def _windows(events):
    active = {}
    limbs = importing = 0
    windows = {}
    for event in events:
        entering = limbs
        if event.action == "allocate":
            active[event.backing] = (event.kind, event.size)
            if event.kind in _PENDING:
                limbs += event.size // repack.LIMB
            elif event.kind == "key_import":
                importing += event.size
        elif event.action == "publish":
            _, size = active[event.backing]
            active[event.backing] = ("payload", size)
        elif event.action == "retire":
            kind, size = active.pop(event.backing)
            if kind == "payload" or kind in _PENDING:
                limbs -= size // repack.LIMB
            elif kind == "key_import":
                importing -= size
        site = event.site
        if site.stage in _STAGES:
            previous = windows.get(site, Window(site, entering, entering, entering, 0))
            windows[site] = Window(site, previous.entering_limbs, max(previous.peak_limbs, limbs),
                                   limbs, max(previous.key_import_peak_bytes, importing))
    return tuple(windows.values())


def main():
    print("CPU-only raw-prefix replay (ciphertext limbs; excludes installed keys)")
    for row in raw_prefix_windows():
        state = "/".join(map(str, row.site.state))
        print(f"phase={row.site.ssa} site={row.site.stage} state={state} "
              f"ct_limbs={row.entering_limbs}/{row.peak_limbs}/{row.closing_limbs} "
              f"key_import_peak_bytes={row.key_import_peak_bytes}")


if __name__ == "__main__":
    main()
