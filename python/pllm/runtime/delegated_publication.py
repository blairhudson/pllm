"""Local inputs to the experimental scalar/full GKM publication path."""

from dataclasses import dataclass, field

from .delegated_protocol import DECODER_PUBLICATION_BYTES, PUBLICATION_BYTES


@dataclass(frozen=True, slots=True)
class _PublicationApproval:
    # Native identity: streamed source, semantic plan, lowered plan, runtime
    # context (including the source lock/tokenizer), publication pin. Each is
    # a raw 32-byte digest. This record never enters an HTTP envelope.
    identity: bytes = field(repr=False)

    def __post_init__(self):
        if type(self.identity) is not bytes or len(self.identity) != 5 * 32:
            raise ValueError("GKM invalid local publication approval")


@dataclass(frozen=True, slots=True)
class _ApprovedPublication:
    candidate: bytes = field(repr=False)
    approval: _PublicationApproval | None = field(repr=False)

    def __post_init__(self):
        _check_candidate(self.candidate, "decoder")
        if self.approval is not None and type(self.approval) is not _PublicationApproval:
            raise TypeError("GKM publication approval must be an immutable local record")


def _check_candidate(candidate, capacity):
    limit = DECODER_PUBLICATION_BYTES if capacity == "decoder" else PUBLICATION_BYTES
    if type(candidate) is not bytes or not 0 < len(candidate) <= limit:
        raise ValueError("GKM candidate publication exceeds its admission bound")


def _require_scalar_full(experiment):
    params = experiment.pipeline.components["linear"].params
    if params.get("sharing") != "full" or params.get("execution") is not None:
        raise ValueError("GKM publication approval requires scalar full shares")
