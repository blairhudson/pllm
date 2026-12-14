# Generated BumbleBee native role channel: implementation review

Scope: one generated carry lane on one host, with a trusted native issuer,
trusted launcher and honest native recipients. OS isolation and the absence of
privileged or same-identity process inspection are assumptions to qualify on the
chosen host. The issuer can see both roles. This fixture makes no claims about
malicious roles, restart/rollback resistance, crash wiping, or production security.

## AEAD choice

Fixture-only dev dependency: RustCrypto `chacha20poly1305 = "=0.10.1"` with
`default-features = false`, using only RFC 8439 `ChaCha20Poly1305` and
`AeadInPlace::{encrypt_in_place_detached,decrypt_in_place_detached}`. A direct
dev dependency on `poly1305 = "=0.8.0"` enables `zeroize` with defaults off.

- [Registry release](https://crates.io/crates/chacha20poly1305/0.10.1):
  `10cd79432192d1c0f4e1a0fef9527696cc039165d729fb41b3f4f4f354c2dc35`,
  Apache-2.0 OR MIT. [Tagged manifest and source](https://github.com/RustCrypto/AEADs/tree/chacha20poly1305-v0.10.1/chacha20poly1305):
  Rust 2021, pure Rust, no native build dependency in the manifest. Disabling
  defaults avoids the crate's `alloc` and RNG features; use the workspace's
  existing OS RNG. Rust 1.85.1 Cargo metadata resolved six new crates:
  `aead 0.5.2`, `chacha20 0.9.1`, `chacha20poly1305 0.10.1`,
  `opaque-debug 0.3.1`, `poly1305 0.8.0`, and `universal-hash 0.5.1`.
  The lock keeps existing versions and adds the `cipher` → `zeroize` edge.
  `cargo tree -e features` confirms the test-only AEAD edge and Poly1305
  and ChaCha20 zeroization; Poly1305's transitive default is empty.
- [NCC Group's public review](https://www.nccgroup.com/research/public-report-rustcrypto-aesgcm-and-chacha20pluspoly1305-implementation-review/)
  found no vulnerabilities in the 2020 snapshot, which predates this release.
  The tagged source verifies the full tag before decrypting, using constant-time
  comparison. The portable Poly1305 backend assumes constant-time integer
  multiplication; qualify approved targets, including the backend actually
  selected. Do not treat the historical audit as review of this exact lock or
  the PLLM protocol.
- The AEAD wrapper wipes its held key, enables ChaCha zeroization, and clears
  the temporary Poly1305 key after initializing the MAC. The tagged manifest
  **does not** enable Poly1305's `zeroize` feature. Require it explicitly in
  the resolved graph (candidate: `poly1305 = "=0.8.0"` with its `zeroize`
  feature); verify soft and SIMD state cleanup, including the finalization
  path. Zeroization covers designated live storage on ordinary cleanup. It does
  not establish erasure of compiler temporaries, moves, registers, allocator
  history, kernel buffers, swap, crash/core dumps, or forcibly killed processes.

## Trusted bootstrap and exact bytes

1. A native launcher creates fresh, dedicated anonymous one-way pipes: separate
   key and sealed-packet pipes per role. The launcher owns endpoint assignment
   but handles no key bytes. Inherit only the intended descriptor ends, close
   unused ends and all launcher copies promptly, and prevent inheritance by
   descendants. Require atomic close-on-exec defaults, explicit native spawn
   allowlists, and a verified descriptor census on the target OS. Do not use a
   shell wrapper, temporary files, shared stdio, Python, environment or argv
   for secret delivery. Use public worker errors without packet/key/input
   material, lengths inferred from secret values, or dumps.
2. From trusted fixture inputs and a launch-scoped control path, pin native
   issuer and recipient identities, role, context, issuance ID, nonce and
   deadline before reading the sealed packet. The role codec already has a
   shared carry issuance ID; pin it from the trusted issuer independently of
   the packet, and key the one-use claim by role as well as issuance and
   context. The control path may carry public metadata only; it still needs the
   same descriptor ownership review. Derive BFV commitment from the reviewed
   profile (mode, parameters including ordered limbs and key epoch); derive
   layout commitment from the full ordered coefficient addresses and packing
   definition. Bind product, projection and consumer through the caller's
   operation commitment. Never use digests, identity, length, nonce or
   timestamps asserted by the candidate packet to construct its expectation.
3. Generate an independent 32-byte key and 12-byte nonce for each role using
   native OS entropy. Each key belongs to exactly one sealing attempt and its
   corresponding receive attempt; the two roles may never share a key. Claim
   the sender's sealing ticket before encryption; a failed write, uncertain
   delivery, cancellation or timeout retires it, with no retransmission.
   Transfer only the raw fixed-size key on its private pipe; endpoints close
   and wipe user-space key storage promptly. Read exact key and packet sizes
   plus EOF using bounded deadline-aware reads; reject short or trailing bytes.
   Count partial I/O and every owned buffer against the explicit budget.
4. Encrypt the role packet's **entire** exact canonical envelope in place;
   send ciphertext then the detached 16-byte tag, no extra metadata header.
   Expected sealed lengths are 10,224 bytes for Provider and 28,673 for Client.
   Both endpoints independently rebuild the public schedule and encode AAD via
   the dormant Rust metadata module. Use the same local-host monotonic clock
   domain for the pinned deadline and expiry checks; that module permits only
   a positive remaining lifetime of at most 60 seconds. No clock domain is
   selected by bytes from the wire.
5. Receive into one prequoted owned `Zeroizing` packet buffer using unbuffered
   bounded I/O; keep the detached tag separate. Authenticate/decrypt the buffer
   before any codec parsing. Atomically claim the exact role reservation
   before restore, checking expiry/cancellation again at claim and before
   activation or publication. Unauthenticated input cannot claim a different
   reservation; failed authenticated restore burns the claimed role. On any
   terminal failure retire the launch as a unit, close descriptors, erase
   owned state, and publish no result. Keep authenticated-byte ownership and
   reservation state move-only in a separate future entry point; do not add a
   raw-byte constructor for the existing local issuer capability. Delivery
   success alone is insufficient for publication: require the carry fixture's
   validated completion barrier.

The existing exporter temporarily overlaps source garbling material and a
zeroizing packet; restore overlaps that packet with decoded role state. Future
ownership APIs should move the packet allocation into seal/open/restore and keep
both overlap charges; a slice-to-`Vec` receive adapter would add a plaintext
copy. Packet pipes contain ciphertext and tag only. The key pipe necessarily
copies raw key bytes into kernel buffers, which userspace cannot wipe or inspect
for erasure; close/drain isn't proof of wiping. A same-identity process with
descriptor/ptrace/task inspection, a privileged process, host instrumentation,
or core/swap capture is outside the proposed protection unless deployment
controls establish otherwise. Review descriptor inheritance, restrict debugging
and dumps, and explicitly accept residual kernel copies before implementation;
memory locking alone would not remove them.

## Staged receive and macOS custody review

The `cfg(test)` module `admission/delivery.rs` stages a single fixed-size
receive attempt against the independently built pin and generated schedule.
The slot becomes terminal before allocation or I/O, so deadlines, truncation,
trailing bytes and allocation failure cannot be retried or used to select
another reservation.
`MaterialPacket::read_reserved` receives the ciphertext directly into its
bounded, zeroizing backing; a separate inline lease covers the tag and frame
owner. The test-only AEAD path consumes a locally issued packet and a
one-shot key to seal, and a separate receiver slot and key to open. It checks
the pre-pinned AAD, decrypts the same backing in place, and calls the private
bounded decoder with the trusted context. No received bytes construct a
`VerifiedRolePacket`. A consumed slot refuses replay before any read.
This fixture presumes one trusted slot and paired key owners per attempt;
it does not implement a launch registry or key/FD delivery.

The Python `LocalRoleStop` socketpair (`python/pllm/runtime/_local_role_stop.py`)
provides a useful precedent for per-spawn allowlists, endpoint retirement and
deadline-bound exact reads plus EOF. It is a control exchange, not private
native key delivery. `shared_session.py` binds an already transport-authenticated
identity and does not create one. Native
`crates/pllm-core/src/fd_close_once.rs` provides explicit Darwin close custody,
including an `Unknown` state on failed close; it neither creates nor confines
inherited endpoints. The macOS SDK declares `POSIX_SPAWN_CLOEXEC_DEFAULT` and
explicit spawn file actions; declaration alone does not qualify descriptor
inheritance or isolation.

Review a trusted native launcher with a close-on-exec-default spawn and an
explicit FD allowlist for each child. Confirm atomic creation or serialization
of all descriptor creation and spawn in that launcher, fixed child descriptor
mapping, original-end closure, and child close-on-exec flags before any further
exec. Validate actual FD type and direction as checks on the launch wiring.
They do not identify the peer or prove custody. Qualify the allowlist and its
unused-FD canary in both children, use separate restricted role identities
with cross-role inspection denied, and verify core-dump restrictions, process
ownership and retirement. An ordinary same-UID spawn is insufficient evidence.
The approved confinement/launcher mechanism and acceptance of residual kernel
key copies are still open. Do not adapt the receive slot to a raw FD until
those assumptions are resolved.

## Validation

At `1674b587`, the existing lock passed all ten
`shared_circuit::generated_role_packet` tests (four admission, six codec):

```sh
# Use the rustup Cargo proxy with the matching 1.85.1 rustc on PATH.
RUST_MIN_STACK=8388608 CARGO_TARGET_DIR="$build_dir" \
  cargo +1.85.1 test --locked -j 1 -p pllm-garble --lib \
  shared_circuit::generated_role_packet -- --test-threads=1
```

The command exited zero, swap usage and swapouts stayed flat, and the
build and test processes retired. These tests exercise local metadata and
role packets. The newer in-memory fixture adds an RFC 8439 §2.8.2 known-answer
test, substitution and exact-length cases, and a dual-completion carry oracle.
Qualify the isolated generated launch with wrong endpoint/role/issuance/context,
replay, expiry, extra descriptor inheritance, early EOF, blocked/partial I/O,
allocation failure, and cancellation before the completion barrier. Assert that
rejected deliveries cannot restore/activate material and that neither role
publishes a share on terminal failure.

### Linked native result: generated fixture only

At clean `fa65f05808ac8be128bf245716e8f6fc5c0ae089`, one offline locked run on
local arm64 macOS passed all **20** tests (0 failed, 1,236 filtered out; 0.82 s
test time after a 47.05 s build). Cargo exited 0 and the post-exit native
process check was empty. Host swap used was 2,003.81 MiB at both endpoints;
`Swapouts` stayed at 92,303,285. The command used the direct Rust 1.85.1
toolchain and a disposable target directory:

```sh
T="$HOME/.rustup/toolchains/1.85.1-aarch64-apple-darwin/bin"
mkdir -p target
build_dir=$(mktemp -d "$PWD/target/bumblebee-role.XXXXXX")
PATH="$T:$PATH" RUSTC="$T/rustc" RUST_MIN_STACK=8388608 CARGO_TARGET_DIR="$build_dir" \
  "$T/cargo" test --offline --locked -j 1 -p pllm-garble --lib \
  shared_circuit::generated_role_packet -- --test-threads=1
```

### Darwin arm64 descriptor canary

The private `bumblebee_descriptor_canary` test target self-spawns two roles
from a single-threaded main. `POSIX_SPAWN_CLOEXEC_DEFAULT` and explicit
`dup2` actions map `/dev/null` to stdio and one read-only nonblocking
public-marker pipe to FD 3 (Provider) or FD 4 (Client). Both children must see
exactly their expected descriptors, file identities and flags. The parent
keeps an inheritable sentinel open through both spawns and omits it from
both action lists. Each child must read its exact marker followed by EOF
before the deadline; success requires both exact PIDs reaped with status 0.

The disposable test parent sets and reads back `RLIMIT_CORE` soft and hard limits at 0/0
before spawning. Each child checks both limits and its inherited real and
effective UIDs before reading its marker. After both public children are
reaped, the launch check must refuse with `IdentityCollision`; the canary
has no confidential admission, restore, or publication path. Injected checks
cover set/query failures, either nonzero limit, unknown identity, and absent
confinement evidence. Marker writers are closed once; uncertain closure
fails the canary without a retry.

At clean `c107de9418810fbe0b74b043056089623a459b91`, one local arm64 macOS run
built in 29.16 s and exited 0. Both expected lines appeared after the two exact
child reaps:

```text
BumbleBee descriptor canary: both role censuses, markers, EOFs and exits verified
BumbleBee launch canary: core limits 0/0; IdentityCollision; confidential launch refused
```

The post-exit process check found no native processes, including the canary
and its children. Swap used stayed at 2,003.81 MiB and `Swapouts` stayed at
92,303,285. The earlier descriptor-only run at `1bbeccc4` also exited 0.
Exact command:

```sh
T="$HOME/.rustup/toolchains/1.85.1-aarch64-apple-darwin/bin"
mkdir -p target
build_dir=$(mktemp -d "$PWD/target/bumblebee-fd.XXXXXX")
PATH="$T:$PATH" RUSTC="$T/rustc" RUST_MIN_STACK=8388608 CARGO_TARGET_DIR="$build_dir" \
  /usr/bin/timeout -k 10 600 "$T/cargo" test --offline --locked -j 1 -p pllm-garble \
  --test bumblebee_descriptor_canary
```

This checks public descriptor wiring, per-process core limits, and launch
refusal on shared credentials. It gives no evidence of OS-wide dump suppression
or denial of same-UID inspection. Distinct restricted identities, authenticated
dual-DONE publication and confidential transport remain separate gates.

### Later confidential transport acceptance design

The separate portable `admission::public_done` unit fixture uses `ExpectedRole`
metadata to bind fixed public DONE bytes to the launch,
role, context, and staged output. It consumes the attempt before I/O and
returns the output pair only after exact DONE and EOF from both roles,
acknowledged close, independently observed exact zero exits, and a final
expiry/cancellation check. Ambiguous close leaves custody with the fixture
owner and blocks publication. The tests model retirement; they do not drive
the Darwin launcher. Public DONE digests are not authenticated peer messages.
One offline locked run on local arm64 macOS at clean
`7d663b3cc20338b775bd17fdb6c42d70227ed40f` used the generated-role-packet
unit-test command above with `/usr/bin/timeout -k 10 600` before `"$T/cargo"`.
It exited 0: 25 passed (including all five `public_done` tests), 0 failed,
1,236 filtered out, 0.85 s test time after a 46.24 s build. The post-exit native
process check was empty. Swap used stayed at 2,003.81 MiB and `Swapouts` stayed
at 92,303,285. This validates synthetic in-memory retirement only.

`LiftCohort` binds authenticated centered-lift import and numeric context;
it does not attest DONE or child retirement. The typed `role_coordination`
registry cancels process-local leased native state; it cannot acknowledge
external descriptor closure or child reaping. The fixture keeps their
consume-before-I/O and retire-before-release ordering without importing those
production owners.

1. The trusted test parent acts as issuer and launcher. Spawn exactly two
   distinct role processes, Provider and Client, with separate recipient pins,
   keys and one-way key/sealed-packet descriptors. Pin a fresh shared issuance
   and a host-monotonic deadline before delivery. Supply only the role's local
   words and exact links; close each parent copy of a child endpoint. Exercise a
   sentinel descriptor that must appear in neither child. Before real fixture
   bytes, demonstrate that one role cannot use or inspect the other role's FD
   or process. No checkpoint, serving path, or Python secret handling.
2. For the success case, pass RFC 8439 §2.8.2 on the same AEAD backend, then send
   10,224 Provider bytes and 28,673 Client bytes, each followed by EOF on its
   own packet pipe. Import exactly once per role with no plaintext
   candidate-byte copy; exchange the carry frames Provider `[78, 5118]`,
   Client `[183, 78]` on the designated peer link. Use local phases Provider
   `4722344527977009809792`, Client `1267804416154685797944`. Release a single
   test-oracle observation only after authenticated DONE for both roles,
   output custody and both child exits are confirmed; compare their ring-64
   sum to `exact_oracle`. Keep keys, packets, shares and inputs off stdio and
   out of diagnostics.
3. Use a fresh launch and fresh keys per negative case. Substitute the other
   recipient key and vary pinned issuer, recipient, role, issuance, request
   and schedule one at a time. Flip one ciphertext byte and one tag byte in
   separate runs. Test short/long key, short/trailing packet, withheld EOF
   after full bytes, partial I/O expiry, allocation refusal, duplicate request
   and replay. A same-launch replay must fail before reading/decoding again;
   a prior-launch replay must fail under the new independent key and pins.
   Confirm zero restored roles for rejected deliveries on the affected side.
4. Cancel or corrupt the final Client-bound peer frame after Provider
   completes locally. Require no joint result or share publication. On each
   terminal path, erase userspace owners, close descriptors, and reap both
   children before refund. A failed or ambiguous close retains custody and
   blocks refund until independently resolved. Record only public outcome
   counters and byte geometry; check no lingering owned processes.
