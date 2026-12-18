"""Estimate shared-link delivery for byte-exact DCF correction forwarding."""

from dataclasses import dataclass

from pllm.deployment.wan import BENCHMARK_WAN, LinkConditions

from .wan_timeline import WanTimeline

ROOT_BYTES = 16
RELAY_ENVELOPE_BYTES = 120
RELAY_FRAME_PAYLOAD_BYTES = 64 * 1024
HOLDERS = ("a", "b")


@dataclass(frozen=True, slots=True)
class ComparisonDelivery:
    """One holder's direct material, including its complete copy of common DCF data."""

    material_bytes_per_holder: int
    common_bytes_per_holder: int
    online_peer_bytes_per_holder: int = 0

    def __post_init__(self):
        material, common, peer = (
            self.material_bytes_per_holder, self.common_bytes_per_holder,
            self.online_peer_bytes_per_holder,
        )
        if any(type(n) is not int for n in (material, common, peer)):
            raise ValueError("delivery sizes must be integer bytes")
        if not 0 <= common <= material or peer < 0:
            raise ValueError("invalid material, correction or peer bytes")

    @classmethod
    def compact_scalar_quote_bounds(cls, material_bytes, dcf_bytes, online_peer_bytes):
        """Bound common bytes with the scalar native 24+26k codec, k=1..50.

        Input counts are pair totals. Mixed vector or other codecs require their
        own inventory. Estimates retain every non-DCF byte and charge both roots.
        """
        counts = (material_bytes, dcf_bytes, online_peer_bytes)
        if any(type(n) is not int or n < 0 or n % 2 for n in counts) or dcf_bytes > material_bytes:
            raise ValueError("expected nonnegative, symmetric pair totals")
        material, dcf, online = (n // 2 for n in counts)
        min_key, max_key = 24 + 26, 24 + 26 * 50
        # DCF bytes = 24 * num_keys + 26 * sum(input_bits).
        # Thus num_keys must also satisfy 24 * num_keys ≡ dcf (mod 26).
        if dcf % 2:
            raise ValueError("not a scalar DCF quote")
        residue = (-dcf // 2) % 13
        min_keys = (dcf + max_key - 1) // max_key
        max_keys = dcf // min_key
        min_keys += (residue - min_keys) % 13
        max_keys -= (max_keys - residue) % 13
        if min_keys > max_keys:
            raise ValueError("not a scalar DCF quote")
        return {
            "fewer_common_bytes": cls(material, dcf - ROOT_BYTES * max_keys, online),
            "more_common_bytes": cls(material, dcf - ROOT_BYTES * min_keys, online),
        }

    def estimate(self, arm, *, groups=64, one_way_ms=15):
        """Full-duplex fluid estimate: dealer batches ordered by serialization.

        A holder forwards a group's common payload only after the dealer group
        arrives. With overlap, hypothetical independent online peer traffic is
        already ready; this models link contention, not an execution schedule.
        """
        if arm not in ("direct", "single_relay", "alternating_relay"):
            raise ValueError("unknown delivery arm")
        if type(groups) is not int or not 1 <= groups <= 256:
            raise ValueError("expected 1..256 relay groups")
        if arm == "alternating_relay" and groups % 2:
            raise ValueError("alternating relay requires an even group count")

        material = self.material_bytes_per_holder
        common = self.common_bytes_per_holder
        dealer_to = [0, 0]
        relayed = [0, 0]
        frames = 0
        links = []
        for i in range(groups):
            private_chunk = _chunk(material - common, groups, i)
            common_chunk = _chunk(common, groups, i)
            dealer = [private_chunk + common_chunk] * 2
            relay = 0 if arm == "single_relay" else i % 2
            wire = 0
            if arm != "direct" and common_chunk:
                frames_in_group = (common_chunk + RELAY_FRAME_PAYLOAD_BYTES - 1) // RELAY_FRAME_PAYLOAD_BYTES
                frames += frames_in_group
                wire = common_chunk + frames_in_group * RELAY_ENVELOPE_BYTES
                dealer[1 - relay] -= common_chunk
                relayed[relay] += wire
            for role, size in enumerate(dealer):
                dealer_to[role] += size
            links.append((dealer, relay, wire))

        dealer_bytes = sum(dealer_to)
        relay_bytes = sum(relayed)
        prep_download = [dealer_to[i] + relayed[1 - i] for i in range(2)]
        # Decimal Mbps, full duplex: opposite directions have separate budgets.
        online = self.online_peer_bytes_per_holder
        demand = {
            "dealer_upload": dealer_bytes,
            **{f"{role}_upload": relayed[i] + online for i, role in enumerate(HOLDERS)},
            **{f"{role}_download": prep_download[i] + online for i, role in enumerate(HOLDERS)},
        }
        serialization = {
            bucket: size * 8 / (getattr(BENCHMARK_WAN.access(bucket.split("_")[0]),
                                         bucket.split("_")[1] + "_mbps") * 1e6)
            for bucket, size in demand.items()
        }
        return {
            "dealer_upload_bytes": dealer_bytes,
            "dealer_to_holders_bytes": dealer_to,
            "relay_upload_bytes": relayed,
            "holder_delivery_download_bytes": prep_download,
            "all_link_delivery_bytes": dealer_bytes + relay_bytes,
            "forwarding_frames": frames,
            "forwarding_frame_overhead_bytes": frames * RELAY_ENVELOPE_BYTES,
            "seed_bytes": 0,
            "online_peer_bytes_per_direction": online,
            "serialization_seconds_by_direction_with_peer_overlap": serialization,
            "serialization_bottleneck_with_peer_overlap": max(serialization, key=serialization.get),
            "offline_delivery_seconds_estimate": _elapsed(links, one_way_ms, 0),
            "delivery_and_contending_peer_seconds_estimate": _elapsed(links, one_way_ms, online),
        }


def _chunk(size, group_count, index):
    return (size * (index + 1)) // group_count - (size * index) // group_count


def _elapsed(groups, one_way_ms, online):
    timeline = WanTimeline(BENCHMARK_WAN, LinkConditions(latency_ms=one_way_ms))
    after = ()
    if online:
        for src, dst in (HOLDERS, HOLDERS[::-1]):
            timeline.add(size=online, path=(src, dst))
    for dealer, relay, wire in groups:
        sent = ()
        for i, size in enumerate(dealer):
            if size:
                serialized, received = timeline.stream(after, size=size, path=("dealer", HOLDERS[i]))
                sent += (serialized,)
                if i == relay and wire:
                    timeline.add(after=(received,), size=wire, path=(HOLDERS[i], HOLDERS[1 - i]))
        after = sent or after
    return timeline.elapsed()
