// Shared witness from b2a73b5352224aadc08af10d1b19df18407d4ffb.
struct Guard<'a> {
    slot: &'a mut Option<Pending<File>>,
    armed: bool,
}

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        if self.armed {
            drop(self.slot.take());
        }
    }
}

// The empty expansion is the witness body. Only the panic sibling inserts a
// statement, after native write success and before any bookkeeping.
macro_rules! emit_in_place_append {
    ($(#[$attr:meta])* $vis:vis $name:ident, [$($after_write:tt)*]) => {
        $(#[$attr])*
        $vis fn $name(&mut self, bytes: &[u8]) -> Result<(), String> {
            let mut guard = Guard { slot: &mut self.pending, armed: true };
            let pending = match &mut *guard.slot {
                Some(pending) => pending,
                None => return Err("public snapshot writer is closed".into()),
            };
            let len = bytes.len();
            if len == 0 || len > MAX_CHUNK_BYTES {
                return Err("public snapshot chunk exceeds bounds".into());
            }
            let end = match pending.written.checked_add(len as u64) {
                Some(end) if end <= pending.size => end,
                _ => return Err("public snapshot chunk exceeds bounds".into()),
            };
            if let Err(error) = pending.file.write_all(bytes) {
                return Err(error.to_string());
            }
            $($after_write)*
            // The write uses the same slice and leaves `written` and `size`
            // unchanged, so the checked end still holds. Bookkeeping starts
            // only after the write succeeds and the splice returns.
            pending.hash.update(bytes);
            pending.written = end;
            pending.max_i8 = pending.max_i8.max(signed_i8_max_abs(bytes));
            guard.armed = false;
            Ok(())
        }
    };
}

impl PublicFileWriter {
    emit_in_place_append!(
        /// Test-only String append with an in-place pending borrow.
        #[doc(hidden)]
        pub write_in_place_witness, []
    );
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
struct AfterWrite;

#[cfg(test)]
impl PublicFileWriter {
    emit_in_place_append!(
        #[allow(unreachable_code, unused_mut, unused_variables)]
        write_in_place_panic_witness, [std::panic::panic_any(AfterWrite);]
    );
}
