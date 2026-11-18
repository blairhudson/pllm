//! Dormant raw F32-word snapshot boundary; no publisher route is activated.
//!
//! Creation requires the caller's retained collection directory, never an ambient
//! fallback. Core creates and checks the file there, and retains that directory
//! through the last backing owner. This is location custody, not source trust,
//! admission, or a retirement acknowledgement.
//!
//! Return contract: create/write/finish preserve Core's concrete typed errors.
//! Offset/word-width refusals are sticky write Bounds; subsequent writes and
//! finish report Closed. Short finish consumes the writer with ContentMismatch.
//! Successful finish returns only PublicByteFile: exact size and computed digest,
//! no coefficient capability, numeric validation, or source authentication.
//!
//! Not yet sponsored: adapter argument/return and Option moves, word arithmetic,
//! branch/control slots and discard endpoints, plus the checked read-view call.
//! Existing Core byte-file lifecycle quotes cover only their own boundaries;
//! neither those quotes nor the publisher's variable append quote includes this
//! adapter. Directory callbacks, native I/O/errors, hashing, Arc creation/release
//! and file/directory cleanup retain Core's opaque endpoint qualifications. No
//! admission or complete memory/work/physical-I/O closure is claimed here.

#![allow(dead_code)] // Staged boundary only; intentionally not publisher wiring.

use pllm_core::public_file::{
    PublicByteFile, PublicByteFileWriter, PublicFileCreateError, PublicFileFinishError,
    PublicReadError, PublicWriteError, SnapshotDirectory,
};
use std::sync::Arc;

const WORD_BYTES: usize = 4;

/// One ordered raw tensor. No frame buffer, second write, or numeric traversal.
pub(super) struct OrderedRawFileWriter {
    writer: Option<PublicByteFileWriter>,
    next_word: usize,
}

impl OrderedRawFileWriter {
    pub(super) fn new(
        words: usize,
        directory: Arc<dyn SnapshotDirectory>,
    ) -> Result<Self, PublicFileCreateError> {
        let size = u64::try_from(words)
            .ok()
            .and_then(|words| words.checked_mul(WORD_BYTES as u64))
            .ok_or(PublicFileCreateError::Bounds)?;
        let writer = PublicByteFileWriter::new_computed_in_typed(size, directory)?;
        Ok(Self { writer: Some(writer), next_word: 0 })
    }

    /// The caller supplies complete raw words at the next word offset. Core sees
    /// exactly frame.len() bytes once, not a padded/re-encoded word view.
    pub(super) fn write(
        &mut self,
        word_offset: usize,
        frame: &[u8],
    ) -> Result<(), PublicWriteError> {
        // Taking first makes even adapter-level refusals close the backing.
        let mut writer = self.writer.take().ok_or(PublicWriteError::Closed)?;
        if word_offset != self.next_word || frame.len() % WORD_BYTES != 0 {
            return Err(PublicWriteError::Bounds);
        }
        let next_word = word_offset.checked_add(frame.len() / WORD_BYTES)
            .ok_or(PublicWriteError::Bounds)?;
        writer.write_typed(frame)?;
        self.next_word = next_word;
        self.writer = Some(writer);
        Ok(())
    }

    /// No readback or second snapshot. Core seals the single existing backing.
    pub(super) fn finish(self) -> Result<PublicByteFile, PublicFileFinishError> {
        self.writer.ok_or(PublicFileFinishError::Closed)?.finish_typed()
    }
}

/// Checked word-offset view into the returned byte snapshot. Caller owns the
/// destination; Core performs one bounded positional read, with no extra buffer.
pub(super) fn read_words(
    snapshot: &PublicByteFile,
    word_offset: usize,
    bytes: &mut [u8],
) -> Result<(), PublicReadError> {
    if bytes.len() % WORD_BYTES != 0 {
        return Err(PublicReadError::Bounds);
    }
    let offset = u64::try_from(word_offset)
        .ok()
        .and_then(|words| words.checked_mul(WORD_BYTES as u64))
        .ok_or(PublicReadError::Bounds)?;
    snapshot.read_unformatted(offset, bytes)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use pllm_core::public_file::{FileBacking, SnapshotDirectoryError};
    use sha2::{Digest, Sha256};
    use std::{os::unix::fs::MetadataExt, path::Path, sync::Mutex};

    struct Directory {
        directory: tempfile::TempDir,
        observations: Mutex<Vec<FileBacking>>,
    }

    impl Directory {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                directory: tempfile::tempdir().unwrap(),
                observations: Mutex::new(Vec::new()),
            })
        }
    }

    impl SnapshotDirectory for Directory {
        fn path(&self) -> &Path { self.directory.path() }

        fn check_file(&self, _: FileBacking) -> Result<(), String> {
            panic!("typed adapter must not use legacy directory check")
        }

        fn check_file_typed(&self, file: FileBacking) -> Result<(), SnapshotDirectoryError> {
            let metadata = self.directory.path().metadata().map_err(|_| SnapshotDirectoryError::Io)?;
            if metadata.dev() != file.device {
                return Err(SnapshotDirectoryError::DeviceMismatch);
            }
            self.observations.lock().unwrap().push(file);
            Ok(())
        }
    }

    #[test]
    fn split_frames_preserve_bytes_backing_digest_size_and_directory() {
        let directory = Directory::new();
        // Includes signed zero, infinity and NaN payloads: raw bytes, not numbers.
        let bytes = [0, 0, 0, 128, 0, 0, 128, 127, 69, 35, 193, 127, 255, 128, 127, 0];
        let mut writer = OrderedRawFileWriter::new(4, directory.clone()).unwrap();
        writer.write(0, &bytes[..4]).unwrap();
        writer.write(1, &bytes[4..12]).unwrap();
        writer.write(3, &bytes[12..]).unwrap();
        let snapshot: PublicByteFile = writer.finish().unwrap();
        assert_eq!(snapshot.size(), bytes.len() as u64);
        assert_eq!(snapshot.digest(), <[u8; 32]>::from(Sha256::digest(bytes)));
        let created = directory.observations.lock().unwrap();
        assert_eq!(created.len(), 1);
        let backing = snapshot.backing().unwrap().unwrap();
        assert_eq!((backing.device, backing.file), (created[0].device, created[0].file));
        drop(created);
        let mut actual = [0; 16];
        read_words(&snapshot, 0, &mut actual).unwrap();
        assert_eq!(actual, bytes);
        let mut middle = [0; 8];
        read_words(&snapshot, 1, &mut middle).unwrap();
        assert_eq!(middle, bytes[4..12]);
        let clone = snapshot.clone();
        let weak = Arc::downgrade(&directory);
        drop(directory);
        drop(snapshot);
        assert!(weak.upgrade().is_some());
        drop(clone);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn short_finish_consumes_and_releases_directory() {
        let directory = Directory::new();
        let mut writer = OrderedRawFileWriter::new(2, directory.clone()).unwrap();
        writer.write(0, &[1; 4]).unwrap();
        assert_eq!(writer.finish().err(), Some(PublicFileFinishError::ContentMismatch));
        assert_eq!(Arc::strong_count(&directory), 1);
    }

    #[test]
    fn failed_write_closes_after_core_or_adapter_refusal() {
        let directory = Directory::new();
        for (offset, frame) in [(1, &[][..]), (1, &[1; 3][..]),
            (2, &[1; 4][..]), (1, &[1; 8][..])] {
            let mut writer = OrderedRawFileWriter::new(2, directory.clone()).unwrap();
            writer.write(0, &[0; 4]).unwrap();
            assert_eq!(writer.write(offset, frame), Err(PublicWriteError::Bounds));
            assert_eq!(Arc::strong_count(&directory), 1);
            assert_eq!(writer.write(1, &[0; 4]), Err(PublicWriteError::Closed));
            assert_eq!(writer.finish().err(), Some(PublicFileFinishError::Closed));
        }
    }

    #[test]
    fn checked_sizes_and_word_read_bounds() {
        let directory = Directory::new();
        for words in [0, usize::MAX] {
            assert_eq!(OrderedRawFileWriter::new(words, directory.clone()).err(),
                Some(PublicFileCreateError::Bounds));
        }
        assert!(directory.observations.lock().unwrap().is_empty());
        let mut writer = OrderedRawFileWriter::new(1, directory.clone()).unwrap();
        writer.write(0, &[0; 4]).unwrap();
        let snapshot = writer.finish().unwrap();
        for (offset, length) in [(usize::MAX, 4), (1, 4), (0, 3), (0, 0)] {
            assert!(matches!(read_words(&snapshot, offset, &mut [0; 4][..length]),
                Err(PublicReadError::Bounds)));
        }
    }
}
