# Six-row Q54 CPU observer

This is a deterministic clear-slot discriminator for the fixed Q54/P20/42-bit
candidate. Its row bounds compare exact serialized binary64 plaintext
semantics with the independent mathematical enclosure. Positive remaining
slack is a budget left over after deterministic error; no encrypted CKKS
error, authenticated execution, or protected residual proof is inferred.

## Generated qualification command

Run only on the approved Darwin host with a fresh, detached source root at
commit `f309446119e63e92a19060e93e8f220cb78e5e6e`, tree
`699fc5ae23e85e9960c0101292bb42aa2e321dea`. Use its ordinary Git files in place.
The sole extra entry, including ignored entries, must be the
`python/pllm/_native.abi3.so` symlink to the exact installed extension beneath
the approved interpreter’s venv. Keep the launcher outside the frozen root.
Freeze launcher, source, interpreter/stdlib and installed packages through
exit. `MODULES`, `WHEELS`, `PYTHON`, `VENV_CFG` and `OBSERVER` in the launcher
are the before/after binding pins. The loaded extension is used for identity
binding; the observer does not invoke native HE, providers, keys or spools.

Set `ROOT` and `LAUNCHER` to their approved absolute paths. For the installed
observer pinned in the handoff, the exact generated command is:

```sh
PYTHON_BIN=/Users/blairhudson/workspace/pllm/.venv/bin/python
LAUNCHER_SHA256=d0d1a2b9aebba659e194d5928d031c8db75c35f5ddd6c2970519863e055b84fd
printf '%s  %s\n' "$LAUNCHER_SHA256" "$LAUNCHER" | /usr/bin/shasum -a 256 -c - >&2 &&
  /usr/bin/env -i PATH=/usr/bin:/bin HF_HUB_OFFLINE=1 UV_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
    /usr/bin/timeout -k 10s 300s "$PYTHON_BIN" -I -S -B -u -X pycache_prefix=/dev/null "$LAUNCHER" \
    --root "$ROOT" --interpreter "$PYTHON_BIN" --generated
```

Use `--binding-only` in a separate fresh invocation for the identity/Darwin
control. It has no operands. `--generated` has no snapshot path; under the
same resource scope as the trained route it exercises seed 642 (all six
energy refusals), then seed 643 (six `deterministic-slack` rows). It returns a
bounded result on stdout and, only on this generated route, a private
`generated worker peak RSS bytes` line on stderr. Retain the latter only after
successful exit. It is Darwin worker `ru_maxrss`, covering inter-sample peaks
and startup in that process. The resource scope separately enforces sampled
aggregate RSS. Keep stderr private. A policy refusal on the approved host
leaves the peak unqualified.

## Trained authorization and release

Training-data access remains held pending actual generated qualification and
a separate parent grant. The parent owns exclusivity and spends a fresh grant
on one exact invocation, binding the verified launcher, frozen root,
interpreter, approved measured peak and absolute local snapshot. In that
invocation only, replace `--generated` with
`--generated-peak-bytes "$APPROVED_PEAK" --checkpoint "$APPROVED_SNAPSHOT"`.
The peak argument is parent-supplied admission evidence; a SHA match or a
reconstructed command does not authorize replay. A failed or cancelled
invocation spends the grant. The launcher keeps no durable grant store.

The reused checkpoint reader enforces its pinned revision, config and shard
hashes, owned bounded slices and descriptor closure. The measuring worker
rechecks launch availability before issuance, binds the single descriptor
tuple to independent copies and freezes the exact candidate wire. The quote
uses the greater of the previous RSS basis and the approved generated peak,
adds 32 MiB staging and 25% margin, and separately charges the full shard
cache. Floors are at least 24 GiB launch and 16 GiB ongoing, with 8 GiB
sampled aggregate RSS, normal pressure, zero swap growth, and 100 ms Darwin
observation. The worker uses a 285-second cooperative deadline. The launcher
stops collecting at 290 seconds, leaving time to retire the worker before
the external timeout.

The existing supervisor retires owned resources, privately projects the
report, performs fresh publication and finish observations, joins its monitor,
and checks successful handoff and deadline. The outer launcher holds at most
one private 4096-byte frame and releases it only after EOF, zero exit status,
absence of the worker process group, schema validation and deadline check.
It aborts on timeout, cancellation, extra output or uncertain retirement. On
any failure the parent treats custody/output as failed and does not retry.

The public result is one strict JSON line. An early or late domain or known
coefficient refusal is a fixed status only. Completed runs include six
scaled input-energy intervals, three phase RMS-coordinate intervals, two
centered and three-denominator interval sets per phase, and six L2 intervals
and slack lower bounds, in implicit fixed order. The threshold is per row:
a lower bound at or above `1/1000` is a deterministic deficit; positive
conservative slack in every row yields deterministic slack; the remaining
case is unresolved. Keep raw diagnostics, paths, bindings and operands private.
