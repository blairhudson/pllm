# Generated BumbleBee native role channel: implementation review

Scope: one generated carry lane on one host, with a trusted native issuer,
trusted launcher and honest native recipients. OS isolation and the absence of
privileged or same-identity process inspection are assumptions to qualify on the
chosen host. The issuer can see both roles. This fixture makes no claims about
malicious roles, restart/rollback resistance, crash wiping, or production security.

## AEAD choice

Proposed dependency: RustCrypto `chacha20poly1305 = "=0.10.1"` with
`default-features = false`, using only RFC 8439 `ChaCha20Poly1305` and
`AeadInPlace::{encrypt_in_place_detached,decrypt_in_place_detached}`. The workspace
already has `getrandom`, `zeroize`, `sha2`, `subtle` and `aes`; the lock has no
native AEAD. Reuse the first four for entropy, owned-buffer erasure, existing
bindings and comparisons where appropriate. AES alone is not an AEAD; wrapping
AES or the existing material checksum would create a new cryptographic protocol.
The Python Ed25519 fixture signs but does not encrypt, and is outside native
secret custody.

- [Registry release](https://crates.io/crates/chacha20poly1305/0.10.1):
  `10cd79432192d1c0f4e1a0fef9527696cc039165d729fb41b3f4f4f354c2dc35`,
  Apache-2.0 OR MIT. [Tagged manifest and source](https://github.com/RustCrypto/AEADs/tree/chacha20poly1305-v0.10.1/chacha20poly1305):
  Rust 2021, pure Rust, no native build dependency in the manifest. Disabling
  defaults avoids the crate's `alloc` and RNG features; use the workspace's
  existing OS RNG. Verify the full resolved feature graph, build scripts, licenses,
  checksums, MSRVs and advisories at the workspace toolchain before landing a
  lockfile; this review did not resolve or build one.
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
role packets. Review dependency and native launch/descriptor design before
adding either. Qualify AEAD with RFC
8439 known-answer tests, full-byte/AAD substitutions and exact-length tests.
Qualify the isolated generated launch with wrong endpoint/role/issuance/context,
replay, expiry, extra descriptor inheritance, early EOF, blocked/partial I/O,
allocation failure, and cancellation before the completion barrier. Assert that
rejected deliveries cannot restore/activate material and that neither role
publishes a share on terminal failure.
