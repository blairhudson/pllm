// Real File writers: String controls, scalar typed control, and typed block stats.
use super::*;

#[derive(Clone, Copy)]
enum Append {
    String(fn(&mut PublicFileWriter, &[u8]) -> Result<(), String>),
    Typed(fn(&mut PublicFileWriter, &[u8]) -> Result<(), PublicWriteError>),
}

#[derive(Debug, PartialEq, Eq)]
enum BoundaryError<E> {
    String(String),
    Typed(E),
}

impl Append {
    fn write(self, writer: &mut PublicFileWriter, bytes: &[u8]) -> Result<(), BoundaryError<PublicWriteError>> {
        match self {
            Self::String(append) => append(writer, bytes).map_err(BoundaryError::String),
            Self::Typed(append) => append(writer, bytes).map_err(BoundaryError::Typed),
        }
    }

    fn finish(self, writer: PublicFileWriter) -> Result<PublicFile, BoundaryError<PublicFileFinishError>> {
        match self {
            Self::String(_) => writer.finish().map_err(BoundaryError::String),
            Self::Typed(_) => writer.finish_typed().map_err(BoundaryError::Typed),
        }
    }

    fn error<E>(self, string: &str, typed: E) -> BoundaryError<E> {
        match self {
            Self::String(_) => BoundaryError::String(string.into()),
            Self::Typed(_) => BoundaryError::Typed(typed),
        }
    }
}

const APPENDS: [(&str, Append); 5] = [
    ("legacy", Append::String(PublicFileWriter::write)),
    ("take-based reducer", Append::String(PublicFileWriter::write_block_stat_for_tests)),
    ("in-place", Append::String(PublicFileWriter::write_in_place_witness)),
    ("scalar typed", Append::Typed(PublicFileWriter::write_typed)),
    ("block stat typed", Append::Typed(PublicFileWriter::write_typed_block_stat_for_tests)),
];

// No quote is exposed on a target that would execute the scalar fallback.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon_reducer_quote {
    use super::*;
    use std::{
        arch::aarch64::{int8x16_t, uint8x16_t},
        mem::{ManuallyDrop, MaybeUninit, size_of as s},
        ptr::NonNull,
        slice::{ChunksExact, Iter},
    };

    const BLOCK_BYTES: usize = 16;
    type View = &'static [u8];
    type Pair = (View, View);
    type Blocks = ChunksExact<'static, u8>;
    type Tail = Iter<'static, u8>;
    type Signed = int8x16_t;
    type Lanes = uint8x16_t;
    type Address = *const ();

    // Rust 1.85.1 (4eb161250e340c8f48f66e2b929ef4a5bed7c181):
    // core/src/slice/{mod,iter,iter/macros,raw}.rs, iter/traits/{collect,iterator}.rs,
    // ptr/{mod,metadata,const_ptr,mut_ptr,non_null}.rs, intrinsics/mod.rs,
    // ub_checks.rs, mem/{maybe_uninit,manually_drop}.rs, convert/num.rs.
    // Its library/stdarch gitlink is 684de0d6fef708cae08214fef9643dd9ec7296e1:
    // crates/core_arch/src/{aarch64/neon/mod,arm_shared/neon/{mod,generated},simd,macros}.rs.
    // Native arm64, not Miri. Include successful debug/UB guards because their
    // enablement is not pinned here. Intrinsics end at their named typed call
    // boundaries; no claim about LLVM, instructions, stack or elapsed time.
    //
    // Core source-union convention: V=N+2K, P=2B(V+1)+D per region. A call
    // contributes its item (ZST), actual/formal inputs and produced/received
    // outputs. Separate rows name bindings, constructions, operators, tests,
    // projections and stores. A callee tail expression uses its result slot.
    macro_rules! call {
        ($c:ident; ($($arg:ty),*) -> $out:ty) => {{
            $c.calls(1)?;
            $c.row::<()>(1)?;
            $($c.row::<$arg>(2)?;)*
            $c.row::<$out>(2)?;
        }};
    }

    fn slice_len(c: &mut LifecycleCensus) -> Option<()> {
        call!(c; (View) -> usize); // [u8]::len
        c.row::<*const [u8]>(1)?; // receiver coercion
        call!(c; (*const [u8]) -> usize); // ptr::metadata
        call!(c; (*const [u8]) -> usize); // ptr_metadata intrinsic
        Some(())
    }

    fn slice_ptr(c: &mut LifecycleCensus) -> Option<()> {
        call!(c; (View) -> *const u8);
        c.row::<*const [u8]>(1)?; // fat pointer before thinning
        Some(())
    }

    fn library_guard(c: &mut LifecycleCensus) -> Option<()> {
        call!(c; () -> bool); // check_library_ub alias of intrinsics::ub_checks
        c.row::<bool>(1) // enabled branch
    }

    fn language_guard(c: &mut LifecycleCensus) -> Option<()> {
        call!(c; () -> bool); // check_language_ub
        call!(c; () -> bool); // intrinsics::ub_checks
        c.row::<bool>(2) // && and enabled branch; dispatch remains open
    }

    fn size_of_value(c: &mut LifecycleCensus) -> Option<()> {
        call!(c; () -> usize); // mem::size_of
        call!(c; () -> usize); // intrinsics::size_of
        Some(())
    }

    fn align_of_value(c: &mut LifecycleCensus) -> Option<()> {
        call!(c; () -> usize); // mem::align_of
        call!(c; () -> usize); // min_align_of intrinsic
        Some(())
    }

    fn ptr_add<P>(c: &mut LifecycleCensus) -> Option<()> {
        call!(c; (P, usize) -> P); // const/mut pointer ::add, same rows
        language_guard(c)?;
        c.row::<Address>(1)?; // this cast
        size_of_value(c)?;
        call!(c; (Address, usize, usize) -> ()); // precondition_check
        call!(c; (Address, usize, usize) -> bool); // runtime_add_nowrap
        c.row::<bool>(1)?; // successful assertion
        call!(c; (P, usize) -> P); // offset intrinsic
        Some(())
    }

    fn raw_slice(c: &mut LifecycleCensus) -> Option<()> {
        call!(c; (*const u8, usize) -> View); // slice::from_raw_parts
        language_guard(c)?;
        c.row::<*mut ()>(1)?; // data cast
        size_of_value(c)?;
        align_of_value(c)?;
        call!(c; (*mut (), usize, usize, usize) -> ()); // data,size,align,len
        c.row::<Address>(1)?; // data coercion for alignment check
        call!(c; (Address, usize, bool) -> bool); // maybe_is_aligned_and_not_null
        call!(c; (usize, usize) -> bool); // is_valid_allocation_size
        c.row::<bool>(6)?; // &&, size==0, branch, divisor-nonzero, <=, assertion
        c.row::<usize>(3)?; // isize::MAX cast, division, max_len binding (nonzero-size arm)
        call!(c; (*const u8, usize) -> *const [u8]); // ptr::slice_from_raw_parts
        call!(c; (*const u8, usize) -> *const [u8]); // ptr::from_raw_parts
        call!(c; (*const u8, usize) -> *const [u8]); // aggregate_raw_ptr intrinsic
        c.row::<View>(1)?; // &*raw view
        Some(())
    }

    // ChunksExact::new uses this once even for a single block. Each successful
    // ChunksExact::next reaches it again via split_at and split_at_checked.
    fn split_views() -> Option<PublicFileLogicalWork> {
        let mut c = LifecycleCensus::default();
        call!(c; (View, usize) -> Pair); // split_at_unchecked
        slice_len(&mut c)?;
        slice_ptr(&mut c)?;
        c.row::<usize>(1)?; // len
        c.row::<*const u8>(1)?; // ptr
        library_guard(&mut c)?;
        call!(c; (usize, usize) -> ()); // precondition_check
        c.row::<bool>(2)?; // mid <= len; successful assertion
        raw_slice(&mut c)?;
        ptr_add::<*const u8>(&mut c)?;
        call!(c; (usize, usize) -> usize); // unchecked_sub intrinsic
        raw_slice(&mut c)?;
        c.row::<Pair>(1)?; // pair construction
        c.quote()
    }

    fn setup() -> Option<PublicFileLogicalWork> {
        let mut c = LifecycleCensus::default();
        call!(c; (View) -> u32); // signed_i8_max_abs entry
        call!(c; (View) -> u32); // signed_i8_max_abs_neon dispatch
        call!(c; (View, usize) -> Blocks); // chunks_exact
        c.row::<bool>(2)?; // chunk_size != 0; successful assert
        call!(c; (View, usize) -> Blocks); // ChunksExact::new
        slice_len(&mut c)?; // len for %
        slice_len(&mut c)?; // len for -
        c.row::<bool>(2)?; // successful divisor-nonzero and subtraction-nowrap checks
        c.row::<usize>(4)?; // % and -, rem and fst_len bindings
        c.row::<View>(2)?; // fst, snd bindings from first split
        c.row::<Blocks>(2)?; // iterator construction; blocks binding
        call!(c; (u8) -> Lanes); // vdupq_n_u8
        call!(c; (u8) -> Lanes); // Lanes::splat
        c.row::<[u8; 1]>(3)?; // splat's [value], repr(simd) JustOne construction, and `one` binding
        // Private repr(simd) JustOne and SimdShuffleIdx<16> use their single
        // array payload widths here; no scalar lane operations are added.
        c.row::<[u32; 16]>(2)?; // const indices array and SimdShuffleIdx wrapper
        call!(c; ([u8; 1], [u8; 1], [u32; 16]) -> Lanes); // simd_shuffle intrinsic
        c.row::<Lanes>(1)?; // lanes binding
        call!(c; (&mut Blocks) -> &mut Blocks); // IntoIterator identity
        c.row::<&mut Blocks>(1)?; // for-loop iter binding
        c.quote()
    }

    fn block_next(c: &mut LifecycleCensus) -> Option<()> {
        call!(c; (&mut &mut Blocks) -> Option<View>); // for-loop Iterator::next
        call!(c; (&mut Blocks) -> Option<View>); // forwarded (**self).next()
        c.row::<View>(1)?; // self.v projection
        slice_len(c)?;
        c.row::<usize>(1)?; // self.chunk_size projection
        c.row::<bool>(2)?; // len < chunk_size and next's branch
        c.row::<Option<View>>(2) // Some/None construction and caller's match
    }

    fn block() -> Option<PublicFileLogicalWork> {
        let mut c = LifecycleCensus::default();
        block_next(&mut c)?;
        c.row::<View>(1)?; // self.v receiver for the split
        c.row::<usize>(1)?; // self.chunk_size argument for the split
        call!(c; (View, usize) -> Pair); // split_at
        call!(c; (View, usize) -> Option<Pair>); // split_at_checked
        slice_len(&mut c)?;
        c.row::<bool>(2)?; // mid <= len and checked-split branch
        c.row::<Option<Pair>>(2)?; // Some(pair), match
        c.row::<Pair>(1)?; // split_at's match binding
        c.row::<View>(4)?; // fst/snd, store self.v, loop block binding

        slice_ptr(&mut c)?;
        call!(c; (*const u8) -> *const i8); // ptr::cast
        call!(c; (*const i8) -> Signed); // vld1q_s8
        call!(c; (*const i8) -> *const Signed); // stdarch ptr.cast()
        call!(c; (*const Signed) -> Signed); // free ptr::read_unaligned
        call!(c; () -> MaybeUninit<Signed>); // MaybeUninit::uninit
        c.row::<()>(1)?; // uninit union field
        c.row::<MaybeUninit<Signed>>(2)?; // tmp construction and binding
        call!(c; (&mut MaybeUninit<Signed>) -> *mut Signed); // tmp.as_mut_ptr()
        c.row::<*mut MaybeUninit<Signed>>(1)?; // intermediate transparent cast
        c.row::<*const u8>(1)?; // byte source cast
        c.row::<*mut u8>(1)?; // byte destination cast
        size_of_value(&mut c)?; // byte copy count = size_of::<Signed>()
        call!(c; (*const u8, *mut u8, usize) -> ()); // copy_nonoverlapping::<u8> wrapper
        language_guard(&mut c)?;
        c.row::<Address>(1)?; // src cast to *const ()
        c.row::<*mut ()>(1)?; // dst cast to *mut (), retained in precondition signature
        size_of_value(&mut c)?; // size_of::<u8>()
        align_of_value(&mut c)?; // align_of::<u8>()
        call!(c; (Address, *mut (), usize, usize, usize) -> ()); // precondition_check
        c.row::<bool>(7)?; // both zero comparisons, ||, zero_size, both &&, assertion
        call!(c; (Address, usize, bool) -> bool); // source alignment/non-null
        c.row::<Address>(1)?; // coerce dst for alignment check
        call!(c; (Address, usize, bool) -> bool); // destination alignment/non-null
        c.row::<Address>(1)?; // independently coerce dst for non-overlap check
        call!(c; (Address, Address, usize, usize) -> bool); // non-overlap
        call!(c; (*const u8, *mut u8, usize) -> ()); // copy_nonoverlapping intrinsic
        call!(c; (MaybeUninit<Signed>) -> Signed); // assume_init
        call!(c; () -> ()); // assert_inhabited intrinsic
        c.row::<ManuallyDrop<Signed>>(1)?; // self.value field
        call!(c; (ManuallyDrop<Signed>) -> Signed); // into_inner
        c.row::<Signed>(1)?; // signed binding

        call!(c; (Signed) -> Signed); // vabsq_s8
        call!(c; (Signed) -> Signed); // vabsq_s8_ intrinsic
        c.row::<Signed>(1)?; // signed magnitude binding
        call!(c; (Signed) -> Lanes); // vreinterpretq_u8_s8
        call!(c; (Signed) -> Lanes); // transmute intrinsic
        c.row::<Lanes>(1)?; // unsigned magnitude binding
        call!(c; (Lanes, Lanes) -> Lanes); // vmaxq_u8
        call!(c; (Lanes, Lanes) -> Lanes); // vmaxq_u8_ intrinsic
        c.row::<Lanes>(1)?; // lanes store
        // D: only the original backing read; tmp is already in the typed rows.
        PublicFileLogicalWork::checked_source_union(c.nominal, c.calls, c.bytes, 16)
    }

    fn terminal() -> Option<PublicFileLogicalWork> {
        let mut c = LifecycleCensus::default();
        block_next(&mut c)?; // None, even after exactly one block
        call!(c; (Lanes) -> u8); // vmaxvq_u8
        call!(c; (Lanes) -> u8); // vmaxvq_u8_ intrinsic
        call!(c; (u8) -> u32); // From<u8> for u32 (body is cast)
        c.row::<u32>(1)?; // max binding

        call!(c; (&Blocks) -> View); // remainder (empty); projects self.rem
        c.row::<View>(1)?; // self.rem projection
        call!(c; (View) -> Tail); // IntoIterator for &[u8]
        call!(c; (View) -> Tail); // slice.iter()
        call!(c; (View) -> Tail); // Iter::new
        slice_len(&mut c)?;
        c.row::<usize>(1)?; // len binding
        call!(c; (View) -> NonNull<[u8]>); // NonNull::from
        call!(c; (View) -> NonNull<[u8]>); // NonNull::from_ref
        c.row::<*const [u8]>(1)?; // from_ref cast
        call!(c; (NonNull<[u8]>) -> NonNull<u8>); // NonNull::cast
        call!(c; (NonNull<[u8]>) -> *mut [u8]); // as_ptr
        call!(c; (NonNull<[u8]>) -> *mut [u8]); // transmute
        c.row::<*mut u8>(1)?; // thin cast in NonNull::cast
        c.row::<NonNull<u8>>(1)?; // ptr binding
        c.row::<bool>(1)?; // T::IS_ZST branch
        call!(c; (NonNull<u8>) -> *mut u8); // ptr.as_ptr()
        call!(c; (NonNull<u8>) -> *mut u8); // transmute
        ptr_add::<*mut u8>(&mut c)?; // .add(0), still issued
        c.row::<*const u8>(1)?; // end_or_len binding (coerced)
        c.row::<std::marker::PhantomData<&u8>>(1)?;
        c.row::<Tail>(2)?; // iterator construction and for-loop binding

        call!(c; (&mut Tail) -> Option<&u8>); // terminal next on empty tail
        c.row::<bool>(2)?; // if_zst! non-ZST and is_empty! branch
        c.row::<*const *const u8>(1)?; // &raw const end_or_len
        call!(c; (*const *const u8) -> *const NonNull<u8>); // cast in if_zst!
        c.row::<NonNull<u8>>(1)?; // end binding
        call!(c; (&NonNull<u8>, &NonNull<u8>) -> bool); // self.ptr == end
        c.row::<NonNull<u8>>(1)?; // self.ptr projection
        for _ in 0..2 {
            call!(c; (NonNull<u8>) -> *mut u8); // NonNull::as_ptr
            call!(c; (NonNull<u8>) -> *mut u8); // transmute
        }
        c.row::<Option<&u8>>(2)?; // None construction and loop match
        c.row::<u32>(1)?; // tail expression loads max into reducer result
        c.quote()
    }

    const _: () = {
        assert!(s::<ChunksExact<'_, u8>>() == 40);
        assert!(s::<&mut ChunksExact<'_, u8>>() == 8);
        assert!(s::<*const u8>() == 8 && s::<*const i8>() == 8);
        assert!(s::<&[u8]>() == 16 && s::<Option<&[u8]>>() == 16);
        assert!(s::<int8x16_t>() == 16 && s::<uint8x16_t>() == 16);
        assert!(s::<Tail>() == 16 && s::<Pair>() == 32 && s::<Option<Pair>>() == 32);
    };

    // The enabled paths above include the typed check calls and their visible
    // branches. These particular interiors are still open, not zero-cost:
    // const_eval_select dispatch in check_language_ub (and in alignment/
    // non-overlap checks), runtime_add_nowrap's successful address arithmetic
    // (checked_mul, addr, overflowing_add), and the alignment/non-null and
    // non-overlap helper bodies (including addr, checked_mul and abs_diff).
    // No panic or failed precondition branch is taken on this domain.
    #[derive(Debug, PartialEq, Eq)]
    struct OpenChecks {
        language_ub_dispatch: u64,
        runtime_add_nowrap: u64,
        aligned_and_not_null: u64,
        nonoverlapping: u64,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct ReducerCensus {
        covered: PublicFileLogicalWork,
        splits: u64,
        open_checks: OpenChecks,
    }

    /// Successful reducer call only, including the empty-tail probe but no
    /// scalar tail body, fallback, writer guards, max merge, File/SHA or drops.
    /// This is a checked covered subtotal plus open obligations, not a tariff.
    fn quote(byte_len: usize) -> Option<ReducerCensus> {
        if byte_len == 0 || byte_len > MAX_CHUNK_BYTES || byte_len % BLOCK_BYTES != 0 {
            return None;
        }
        let blocks = u64::try_from(byte_len / BLOCK_BYTES).ok()?;
        let splits = blocks.checked_add(1)?;
        let covered = setup()?.checked_add(split_views()?.checked_scale(splits)?)?
            .checked_add(block()?.checked_scale(blocks)?)?.checked_add(terminal()?)?;
        Some(ReducerCensus {
            covered,
            splits,
            open_checks: OpenChecks {
                // Two raw views and one add per split; one copy per block;
                // one pointer add in empty-tail Iter::new.
                language_ub_dispatch: splits.checked_mul(3)?.checked_add(blocks)?.checked_add(1)?,
                runtime_add_nowrap: splits.checked_add(1)?,
                aligned_and_not_null: splits.checked_add(blocks)?.checked_mul(2)?,
                nonoverlapping: blocks,
            },
        })
    }

    #[test]
    fn quote_bounds() {
        // Independent arm64 endpoint ledger (K, N, B, D):
        // setup without first split (14, 99, 1223, 0): includes the u8 `one` binding.
        // one unchecked split       (42, 274, 1754, 0): one usize cast per raw view.
        // one success without split (40, 262, 2339, 16): two dst const coercions.
        // both exits and reduction  (37, 222, 1774, 0): includes the fat `self.rem` projection.
        // Apply P to each region before summing, with b+1 splits for b blocks.
        assert_eq!(MAX_CHUNK_BYTES, 1_048_576);
        for (byte_len, blocks, k, v, p, bytes) in [
            (16, 1, 175, 1_481, 5_490_158, 8_844),
            (32, 2, 257, 2_181, 8_354_100, 12_937),
            (1024, 64, 5_341, 45_581, 185_918_504, 266_703),
            (7168, 448, 36_829, 314_381, 1_285_672_232, 1_838_415),
            (32768, 2048, 168_029, 1_434_381, 5_867_979_432, 8_387_215),
            (MAX_CHUNK_BYTES, 65536, 5_374_045, 45_875_981, 187_693_929_128, 268_243_599),
        ] {
            assert_eq!(quote(byte_len), Some(ReducerCensus {
                covered: PublicFileLogicalWork {
                    helper_calls: k, visits: v, potential_bytes: p, control_bytes: bytes,
                },
                splits: blocks + 1,
                open_checks: OpenChecks {
                    language_ub_dispatch: 4 * blocks + 4,
                    runtime_add_nowrap: blocks + 2,
                    aligned_and_not_null: 4 * blocks + 2,
                    nonoverlapping: blocks,
                },
            }), "byte_len={byte_len}");
        }
        for byte_len in [0, 1, 15, 17, MAX_CHUNK_BYTES - 1, MAX_CHUNK_BYTES + 1,
            MAX_CHUNK_BYTES + BLOCK_BYTES, usize::MAX] {
            assert_eq!(quote(byte_len), None, "byte_len={byte_len}");
        }
    }

    #[test]
    fn split_quotes_each_include_fixed_work() {
        let first = quote(16).unwrap();
        let second = quote(48).unwrap();
        let joined = quote(64).unwrap();
        assert_eq!((first.splits, second.splits, joined.splits), (2, 4, 5));
        // Splitting adds setup, the initial split and both terminal probes,
        // not another successful block or 16-byte backing read.
        assert_eq!(first.covered.checked_add(second.covered), joined.covered.checked_add(
            PublicFileLogicalWork {
                helper_calls: 93, visits: 781, potential_bytes: 2_626_216, control_bytes: 4_751,
            },
        ));
        let (a, b, j) = (first.open_checks, second.open_checks, joined.open_checks);
        assert_eq!(a.language_ub_dispatch + b.language_ub_dispatch, j.language_ub_dispatch + 4);
        assert_eq!(a.runtime_add_nowrap + b.runtime_add_nowrap, j.runtime_add_nowrap + 2);
        assert_eq!(a.aligned_and_not_null + b.aligned_and_not_null, j.aligned_and_not_null + 2);
        assert_eq!(a.nonoverlapping + b.nonoverlapping, j.nonoverlapping);
    }

    #[test]
    fn quote_normal_writer_frame() {
        let mut bytes = vec![3; 32 * 1024];
        *bytes.last_mut().unwrap() = 0x80;
        assert_eq!(quote(bytes.len()).unwrap().covered.total_work(), Some(5_869_581_842));
        let mut writer = PublicFileWriter::new_computed(bytes.len() as u64).unwrap();
        writer.write_block_stat_for_tests(&bytes).unwrap();
        assert_snapshot(&writer.finish().unwrap(), &bytes);
    }
}

fn assert_closed(mut writer: PublicFileWriter, name: &str, append: Append) {
    assert!(writer.pending.is_none(), "{name}");
    for bytes in [b"x".as_slice(), b""] {
        assert_eq!(append.write(&mut writer, bytes).unwrap_err(),
            append.error("public snapshot writer is closed", PublicWriteError::Closed), "{name}");
    }
    assert_eq!(append.finish(writer).err().unwrap(),
        append.error("public snapshot writer is closed", PublicFileFinishError::Closed), "{name}");
}

fn assert_snapshot(snapshot: &PublicFile, bytes: &[u8]) {
    // Expected values come from the original input, not either writer's output.
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    assert_eq!(snapshot.size(), bytes.len() as u64);
    assert_eq!(snapshot.digest(), digest);
    assert_eq!(snapshot.max_i8(), signed_i8_max_abs_oracle(bytes));
    let mut actual = vec![0; bytes.len()];
    snapshot.read(0, &mut actual).unwrap();
    assert_eq!(actual, bytes);
    assert_eq!(snapshot.file.metadata().unwrap().len(), bytes.len() as u64);
}

#[test]
fn block_stat_writer_exact_roundtrip_minimum_in_block_tail_and_without_minimum() {
    for (position, extreme, max) in [(0, 0x80, 128), (32, 0x80, 128), (0, 0x81, 127)] {
        let mut bytes = vec![3; 79];
        bytes[32] = 91;
        bytes[64] = 0xff;
        bytes[position] = extreme;
        assert_eq!(signed_i8_max_abs_oracle(&bytes), max);
        for authenticated in [false, true] {
            let digest: [u8; 32] = Sha256::digest(&bytes).into();
            for (name, append) in APPENDS {
                let mut writer = if authenticated {
                    PublicFileWriter::new(bytes.len() as u64, digest).unwrap()
                } else {
                    PublicFileWriter::new_computed(bytes.len() as u64).unwrap()
                };
                // Each append has full vectors plus a tail. The final, smaller
                // maximum must not overwrite the earlier 128 (or 127).
                for (start, end) in [(0, 33), (33, 79)] {
                    append.write(&mut writer, &bytes[start..end]).unwrap();
                    let pending = writer.pending.as_ref().unwrap();
                    assert_eq!(pending.max_i8, signed_i8_max_abs_oracle(&bytes[..end]), "{name}");
                    assert_eq!(pending.written, end as u64, "{name}");
                    let digest: [u8; 32] = Sha256::digest(&bytes[..end]).into();
                    assert_eq!(<[u8; 32]>::from(pending.hash.clone().finalize()), digest, "{name}");
                }
                assert_snapshot(&append.finish(writer).unwrap(), &bytes);
            }
        }
    }
}

#[test]
fn block_stat_writer_bounds_precede_readonly_io_and_retire_sticky() {
    let mut named = tempfile::NamedTempFile::new().unwrap();
    named.write_all(b"kept").unwrap();
    let oversized = vec![0; MAX_CHUNK_BYTES + 1];
    // Include remaining-size refusal after a successful append and checked-add
    // overflow; read-only backing would yield a native error if I/O ran first.
    // The chunk-cap case fits its declared size, so only the cap refuses it.
    // Remaining-size cases use inputs within the cap, independently.
    for (size, written, bytes) in [(4, 0, b"".as_slice()), (4, 0, b"abcde"),
        (oversized.len() as u64, 0, oversized.as_slice()),
        (4, 3, b"de"), (4, u64::MAX, b"x")] {
        for (name, append) in APPENDS {
            let mut writer = PublicFileWriter::new_computed(size).unwrap();
            if written == 3 {
                append.write(&mut writer, b"abc").unwrap();
            }
            let pending = writer.pending.as_mut().unwrap();
            pending.file = File::open(named.path()).unwrap();
            pending.written = written;
            assert_eq!(append.write(&mut writer, bytes).unwrap_err(),
                append.error("public snapshot chunk exceeds bounds", PublicWriteError::Bounds), "{name}");
            assert_eq!(std::fs::read(named.path()).unwrap(), b"kept");
            assert_closed(writer, name, append);
        }
    }
}

#[test]
fn block_stat_writer_native_io_parity_and_failure_directory_sponsorship() {
    let mut named = tempfile::NamedTempFile::new().unwrap();
    named.write_all(b"kept").unwrap();
    let native = File::open(named.path()).unwrap().write_all(b"abcd").unwrap_err().to_string();
    for bounds in [false, true] {
        for (name, append) in APPENDS {
            let owner = Arc::new(Location { directory: tempfile::tempdir().unwrap(), reject: false });
            let weak = Arc::downgrade(&owner);
            let path = owner.path().to_path_buf();
            let mut writer = PublicFileWriter::new_computed_in(4, owner.clone()).unwrap();
            writer.pending.as_mut().unwrap().file = File::open(named.path()).unwrap();
            let bytes = if bounds { b"".as_slice() } else { b"abcd" };
            let expected = if bounds {
                append.error("public snapshot chunk exceeds bounds", PublicWriteError::Bounds)
            } else {
                append.error(&native, PublicWriteError::Io)
            };
            assert_eq!(append.write(&mut writer, bytes).unwrap_err(), expected, "{name}");
            assert_closed(writer, name, append);
            assert_eq!(std::fs::read(named.path()).unwrap(), b"kept");
            // Independent concrete sponsor survives failed append retirement.
            assert!(weak.upgrade().is_some());
            assert!(path.is_dir());
            drop(owner);
            assert!(weak.upgrade().is_none());
            assert!(!path.exists());
        }
    }
}

#[test]
fn block_stat_writer_short_and_digest_finish_failures_release_directory() {
    for short in [false, true] {
        let bytes = if short { b"abc".as_slice() } else { b"abcd" };
        let digest: [u8; 32] = Sha256::digest(bytes).into();
        assert_ne!(digest, [0; 32]);
        for (name, append) in APPENDS {
            let owner = Arc::new(Location { directory: tempfile::tempdir().unwrap(), reject: false });
            let weak = Arc::downgrade(&owner);
            let path = owner.path().to_path_buf();
            // In the short case, isolate size failure from authentication failure.
            let expected = if short { digest } else { [0; 32] };
            let mut writer = PublicFileWriter::new_in(4, expected, owner.clone()).unwrap();
            append.write(&mut writer, bytes).unwrap();
            assert_eq!(append.finish(writer).err().unwrap(),
                append.error("public snapshot digest or size differs", PublicFileFinishError::ContentMismatch), "{name}");
            assert!(weak.upgrade().is_some());
            assert!(path.is_dir());
            drop(owner);
            assert!(weak.upgrade().is_none());
            assert!(!path.exists());
        }
    }
}

#[test]
fn block_stat_writer_success_retains_directory_until_last_snapshot_clone() {
    let bytes = [0x80; 33];
    for (name, append) in APPENDS {
        let owner = Arc::new(Location { directory: tempfile::tempdir().unwrap(), reject: false });
        let weak = Arc::downgrade(&owner);
        let path = owner.path().to_path_buf();
        let mut writer = PublicFileWriter::new_computed_in(33, owner.clone()).unwrap();
        append.write(&mut writer, &bytes).unwrap();
        let snapshot = append.finish(writer).unwrap();
        let clone = snapshot.clone();
        drop(owner);
        // No other writer or external sponsor can mask a custody loss.
        assert!(weak.upgrade().is_some(), "{name}");
        assert!(path.is_dir(), "{name}");
        assert_snapshot(&snapshot, &bytes);
        drop(snapshot);
        assert!(weak.upgrade().is_some(), "{name}");
        assert!(path.is_dir(), "{name}");
        assert_snapshot(&clone, &bytes);
        drop(clone);
        assert!(weak.upgrade().is_none(), "{name}");
        assert!(!path.exists(), "{name}");
    }
    // Custody only, not descriptor close or storage retirement.
}

#[test]
fn in_place_writer_unwind_retires_pending_after_real_write() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    let owner = Arc::new(Location { directory: tempfile::tempdir().unwrap(), reject: false });
    let weak = Arc::downgrade(&owner);
    let path = owner.path().to_path_buf();
    let mut writer = PublicFileWriter::new_computed_in(5, owner).unwrap();
    writer.write_in_place_witness(b"ab").unwrap();
    let observer = writer.pending.as_ref().unwrap().file.try_clone().unwrap();
    let panic = catch_unwind(AssertUnwindSafe(|| writer.write_in_place_panic_witness(b"cde")))
        .unwrap_err();
    assert_eq!(panic.downcast_ref::<AfterWrite>(), Some(&AfterWrite));
    // Read the same file without a snapshot or the retired pending slot.
    let mut actual = [0; 5];
    read_at_unformatted(&observer, &mut actual, 0).unwrap();
    assert_eq!(&actual, b"abcde");
    assert_eq!(observer.metadata().unwrap().len(), 5);
    assert!(weak.upgrade().is_none());
    assert!(!path.exists());
    assert_closed(writer, "in-place after unwind", Append::String(PublicFileWriter::write_in_place_witness));
}

#[test]
fn block_stat_writer_drops_pending_file_before_last_directory_owner() {
    use std::{io::Read, os::{fd::OwnedFd, unix::net::UnixStream}, sync::mpsc};

    struct Probe {
        location: Location,
        peer: UnixStream,
        observed: mpsc::Sender<io::Result<usize>>,
    }
    impl SnapshotDirectory for Probe {
        fn path(&self) -> &Path { self.location.path() }
        fn check_file(&self, file: FileBacking) -> Result<(), String> {
            self.location.check_file(file)
        }
    }
    impl Drop for Probe {
        fn drop(&mut self) {
            let _ = self.observed.send(self.peer.read(&mut [0]));
        }
    }

    for (name, append) in APPENDS {
        let (endpoint, mut peer) = UnixStream::pair().unwrap();
        peer.set_nonblocking(true).unwrap();
        assert_eq!(peer.read(&mut [0]).unwrap_err().kind(), io::ErrorKind::WouldBlock);
        let (observed, result) = mpsc::channel();
        let owner = Arc::new(Probe {
            location: Location { directory: tempfile::tempdir().unwrap(), reject: false },
            peer,
            observed,
        });
        let mut writer = PublicFileWriter::new_computed_in(1, owner).unwrap();
        writer.pending.as_mut().unwrap().file = File::from(OwnedFd::from(endpoint));
        assert_eq!(append.write(&mut writer, b"").unwrap_err(),
            append.error("public snapshot chunk exceeds bounds", PublicWriteError::Bounds), "{name}");
        // Pending declares file before directory. Its sole socket endpoint must
        // already be gone when the last directory owner's Drop runs: EOF, not
        // WouldBlock. This probes bounds retirement, not regular-file close status.
        assert_eq!(result.try_recv().unwrap().unwrap(), 0, "{name}");
        assert_closed(writer, name, append);
    }
}
