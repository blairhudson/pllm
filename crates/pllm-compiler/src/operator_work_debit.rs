//! Dormant, method-neutral local operator work debit delivery witness.
//!
//! The operator must control the absolute path and its ancestors. Database
//! replacement/rollback, cross-exec custody and wheel portability are unqualified.
//! Only tests provision accounts; nothing here reads models or registers Python.
//! Setup, transfer and refusal are explicitly unpriced. This witness neither
//! authorizes source inspection nor funds any existing compiler ingress/ledger.

use std::ffi::{c_char, c_int, CString};
use std::marker::PhantomData;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::rc::Rc;

const OK: c_int = 0;
const ROW: c_int = 100;
const DONE: c_int = 101;
const INTEGER: c_int = 1;
const TEXT: c_int = 3;
const OPEN_READWRITE: c_int = 2; // Deliberately no CREATE and no URI expansion.

// Opaque SQLite handles; all dereferencing and ownership remain inside SQLite.
#[repr(C)]
struct Sqlite { _private: [u8; 0] }
#[repr(C)]
struct SqliteStatement { _private: [u8; 0] }

#[link(name = "sqlite3")]
unsafe extern "C" {
    fn sqlite3_open_v2(name: *const c_char, db: *mut *mut Sqlite, flags: c_int,
                       vfs: *const c_char) -> c_int;
    fn sqlite3_close(db: *mut Sqlite) -> c_int;
    fn sqlite3_close_v2(db: *mut Sqlite) -> c_int;
    fn sqlite3_prepare_v2(db: *mut Sqlite, sql: *const c_char, bytes: c_int,
                          statement: *mut *mut SqliteStatement,
                          tail: *mut *const c_char) -> c_int;
    fn sqlite3_step(statement: *mut SqliteStatement) -> c_int;
    fn sqlite3_finalize(statement: *mut SqliteStatement) -> c_int;
    fn sqlite3_column_type(statement: *mut SqliteStatement, column: c_int) -> c_int;
    fn sqlite3_column_int64(statement: *mut SqliteStatement, column: c_int) -> i64;
    fn sqlite3_column_text(statement: *mut SqliteStatement, column: c_int) -> *const u8;
    fn sqlite3_column_bytes(statement: *mut SqliteStatement, column: c_int) -> c_int;
    fn sqlite3_changes(db: *mut Sqlite) -> c_int;
    fn sqlite3_get_autocommit(db: *mut Sqlite) -> c_int;
}

#[derive(Debug, PartialEq, Eq)]
struct DebitError(&'static str);
type Result<T> = std::result::Result<T, DebitError>;

// Neither handle may cross threads. Statements borrow their sole connection.
struct Connection {
    raw: *mut Sqlite,
    _local: PhantomData<Rc<()>>,
}

impl Connection {
    fn open(path: &Path) -> Result<Self> {
        if !path.is_absolute() {
            return Err(DebitError("account path must be absolute"));
        }
        let name = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| DebitError("account path contains NUL"))?;
        let mut raw = ptr::null_mut();
        // SAFETY: name is terminated; raw is a valid out pointer. SQLite may
        // allocate a connection even on failure, so install its RAII owner first.
        let status = unsafe {
            sqlite3_open_v2(name.as_ptr(), &mut raw, OPEN_READWRITE, ptr::null())
        };
        let db = Self { raw, _local: PhantomData };
        if status != OK || db.raw.is_null() {
            return Err(DebitError("existing account open failed"));
        }
        db.execute("PRAGMA synchronous=FULL")?;
        // Do not assume a successful setter actually selected FULL.
        {
            let statement = db.prepare("PRAGMA synchronous")?;
            if statement.step()? != ROW || statement.integer(0)? != 2
                || statement.step()? != DONE
            {
                return Err(DebitError("FULL synchronous not confirmed"));
            }
            statement.finish()?;
        }
        Ok(db)
    }

    fn prepare(&self, sql: &str) -> Result<Statement<'_>> {
        let sql = CString::new(sql).map_err(|_| DebitError("SQL contains NUL"))?;
        let mut raw = ptr::null_mut();
        // SAFETY: live exclusive-thread connection and terminated SQL; SQLite
        // copies the SQL before this CString is dropped. Owner covers failure.
        let status = unsafe {
            sqlite3_prepare_v2(self.raw, sql.as_ptr(), -1, &mut raw, ptr::null_mut())
        };
        let statement = Statement { raw, _db: self };
        if status != OK || raw.is_null() {
            return Err(DebitError("SQL prepare failed"));
        }
        Ok(statement)
    }

    fn execute(&self, sql: &str) -> Result<()> {
        let statement = self.prepare(sql)?;
        if statement.step()? != DONE {
            return Err(DebitError("unexpected SQL result row"));
        }
        statement.finish()
    }

    fn autocommit(&self) -> bool {
        // SAFETY: connection remains live and confined to this thread.
        unsafe { sqlite3_get_autocommit(self.raw) != 0 }
    }

    fn close(mut self) -> Result<()> {
        // SAFETY: all safely borrowed statements have been finalized. A failure
        // is terminal; Drop only releases resources, never confirms or retries
        // the debit, COMMIT, or marker delivery.
        if unsafe { sqlite3_close(self.raw) } != OK {
            return Err(DebitError("account close not confirmed"));
        }
        self.raw = ptr::null_mut();
        Ok(())
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: owns this connection. close_v2 is cleanup only; it also
            // rolls back uncommitted work. No result can authorize delivery.
            // Deferred close handles a BUSY explicit close without leaking.
            unsafe { sqlite3_close_v2(self.raw); }
        }
    }
}

struct Statement<'db> {
    raw: *mut SqliteStatement,
    _db: &'db Connection,
}

impl Statement<'_> {
    fn step(&self) -> Result<c_int> {
        // SAFETY: statement and borrowed connection are live, thread-confined.
        match unsafe { sqlite3_step(self.raw) } {
            status @ (ROW | DONE) => Ok(status),
            _ => Err(DebitError("SQL step failed")),
        }
    }

    fn integer(&self, column: c_int) -> Result<i64> {
        // SAFETY: callers use only columns of a currently stepped result row.
        if unsafe { sqlite3_column_type(self.raw, column) } != INTEGER {
            return Err(DebitError("account requires exact SQLite integer"));
        }
        Ok(unsafe { sqlite3_column_int64(self.raw, column) })
    }

    fn identity(&self) -> Result<[u8; 64]> {
        // SAFETY: column 1 is in the current account result row. Type checked
        // before text conversion; bytes copied before any further step/finalize.
        unsafe {
            if sqlite3_column_type(self.raw, 1) != TEXT {
                return Err(DebitError("account identity requires SQLite text"));
            }
            let text = sqlite3_column_text(self.raw, 1);
            if text.is_null() || sqlite3_column_bytes(self.raw, 1) != 64 {
                return Err(DebitError("invalid account identity length"));
            }
            let mut identity = [0; 64];
            identity.copy_from_slice(std::slice::from_raw_parts(text, 64));
            if !identity.iter().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte)) {
                return Err(DebitError("account identity requires lowercase hex"));
            }
            Ok(identity)
        }
    }

    fn finish(mut self) -> Result<()> {
        let raw = std::mem::replace(&mut self.raw, ptr::null_mut());
        // SAFETY: sole ownership; finalize destroys even when returning error.
        if unsafe { sqlite3_finalize(raw) } != OK {
            return Err(DebitError("SQL finalize failed"));
        }
        Ok(())
    }
}

impl Drop for Statement<'_> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: sole statement owner; connection outlives this borrow.
            unsafe { sqlite3_finalize(self.raw); }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct AccountSnapshot {
    identity: [u8; 64],
    initial: i64,
    remaining: i64,
    generation: i64,
}

impl AccountSnapshot {
    fn read(db: &Connection) -> Result<Self> {
        // Whole table, not a filtered desired identity: extra rows are invalid.
        let statement = db.prepare(
            "SELECT singleton, account_id, initial, remaining, generation FROM account"
        )?;
        if statement.step()? != ROW || statement.integer(0)? != 1 {
            return Err(DebitError("account requires singleton row"));
        }
        let account = Self {
            identity: statement.identity()?,
            initial: statement.integer(2)?,
            remaining: statement.integer(3)?,
            generation: statement.integer(4)?,
        };
        if account.initial <= 0 || account.remaining < 0
            || account.remaining > account.initial || account.generation < 0
            || statement.step()? != DONE
        {
            return Err(DebitError("invalid finite singleton account"));
        }
        statement.finish()?;
        Ok(account)
    }
}

// Private, non-Clone, exact snapshot and explicitly chosen work; no caller cap.
struct PendingDebit {
    path: PathBuf,
    expected: AccountSnapshot,
    work: i64,
    pid: u32,
}

// No monetary handoff, ingress authority, cold funding, or refund capability.
#[derive(Debug)]
struct CommittedDebit {
    _work: i64,
    _pid: u32,
}

impl PendingDebit {
    fn prepare(path: &Path, identity: &[u8; 64], work: i64) -> Result<Self> {
        if work <= 0 {
            return Err(DebitError("chosen work must be positive"));
        }
        let db = Connection::open(path)?;
        let expected = AccountSnapshot::read(&db)?;
        if &expected.identity != identity {
            return Err(DebitError("foreign account identity"));
        }
        db.close()?;
        Ok(Self { path: path.to_owned(), expected, work, pid: std::process::id() })
    }

    // Taking self burns the pending attempt before PID checking or opening SQL.
    fn commit(self) -> Result<CommittedDebit> {
        if self.pid != std::process::id() {
            return Err(DebitError("pending debit belongs to another process"));
        }
        let db = Connection::open(&self.path)?;
        db.execute("BEGIN IMMEDIATE")?;
        if db.autocommit() {
            return Err(DebitError("transaction start not confirmed"));
        }
        let actual = AccountSnapshot::read(&db)?;
        if actual != self.expected {
            return Err(DebitError("stale or foreign account snapshot"));
        }
        let remaining = actual.remaining.checked_sub(self.work)
            .filter(|value| *value >= 0)
            .ok_or(DebitError("insufficient work"))?;
        let generation = actual.generation.checked_add(1)
            .ok_or(DebitError("exhausted account generation"))?;
        // Identity was validated as exactly lowercase hex and all numbers are
        // i64: no untrusted SQL syntax or text quoting enters this statement.
        let identity = std::str::from_utf8(&actual.identity)
            .map_err(|_| DebitError("invalid account identity"))?;
        db.execute(&format!(
            "UPDATE account SET remaining = {remaining}, generation = {generation} \
             WHERE singleton = 1 AND account_id = '{identity}' AND initial = {} \
             AND remaining = {} AND generation = {} AND remaining >= {}",
            actual.initial, actual.remaining, actual.generation, self.work
        ))?;
        // SAFETY: live connection; changes counts the direct UPDATE, not triggers.
        if unsafe { sqlite3_changes(db.raw) } != 1 {
            return Err(DebitError("compare-and-debit changed-row count is not one"));
        }
        // Also reject trigger-induced changes to the resulting singleton row.
        let updated = AccountSnapshot::read(&db)?;
        if updated != (AccountSnapshot { identity: actual.identity,
            initial: actual.initial, remaining, generation })
        {
            return Err(DebitError("debit result differs from exact update"));
        }
        db.execute("COMMIT")?; // Any error is terminal, even if already durable.
        if !db.autocommit() {
            return Err(DebitError("debit commit not confirmed"));
        }
        db.close()?; // Never create the marker before confirmed close.
        Ok(CommittedDebit { _work: self.work, _pid: self.pid })
    }
}

// Owned synthetic bytes only, not a model declaration or Python claim. The
// deliberately tiny permitted lengths define this witness's exact work unit.
const DORMANT_DECLARATIONS: [&[u8]; 2] = [b"pllm:v01", b"pllm:dormant:v01"];
const DORMANT_LENGTHS: [usize; 2] = [8, 16];

struct DormantDeclaration {
    bytes: Vec<u8>,
    length: usize,
}

impl DormantDeclaration {
    fn synthetic(length: usize) -> Self {
        let bytes = match length {
            16 => DORMANT_DECLARATIONS[1],
            _ => DORMANT_DECLARATIONS[0],
        };
        Self { bytes: bytes.to_vec(), length }
    }

    fn exact_work(&self) -> Result<i64> {
        let index = DORMANT_LENGTHS.iter().position(|length| *length == self.length)
            .ok_or(DebitError("unsupported dormant length"))?;
        if self.bytes.len() != self.length || self.bytes != DORMANT_DECLARATIONS[index] {
            return Err(DebitError("wrong dormant declaration"));
        }
        Ok(self.length as i64)
    }
}

// No Clone, public export, caller-selected recipient or callback. Approval
// borrows this exact live launch: equal declaration bytes are not identity.
struct DormantDebitWitnessLaunch {
    declaration: DormantDeclaration,
    pid: u32,
    recipient: std::cell::RefCell<Option<DormantRecipient>>,
}

struct DormantRecipient {
    work: i64,
    pid: u32,
}

struct DormantLaunchApproval<'launch> {
    launch: &'launch DormantDebitWitnessLaunch,
    pending: PendingDebit,
}

struct ReservedDormantDelivery {
    recipient: DormantRecipient,
    pending: PendingDebit,
}

#[derive(Debug, PartialEq, Eq)]
enum DormantWitnessStop {
    ColdEntryUnavailable,
}

impl DormantDebitWitnessLaunch {
    fn new(declaration: DormantDeclaration) -> Result<Self> {
        let work = declaration.exact_work()?;
        let pid = std::process::id();
        Ok(Self {
            declaration,
            pid,
            recipient: std::cell::RefCell::new(Some(DormantRecipient { work, pid })),
        })
    }

    // This is the only witness approval operation. No scalar funding argument:
    // account custody is bound to work derived from this owned declaration.
    fn approve(&self, path: &Path, identity: &[u8; 64]) -> Result<DormantLaunchApproval<'_>> {
        let work = self.declaration.exact_work()?;
        if self.pid != std::process::id() {
            return Err(DebitError("dormant launch belongs to another process"));
        }
        if self.recipient.borrow().is_none() {
            return Err(DebitError("dormant recipient already reserved"));
        }
        let pending = PendingDebit::prepare(path, identity, work)?;
        Ok(DormantLaunchApproval { launch: self, pending })
    }

    // Approval is moved in and burned on every outcome, including wrong launch.
    // Reserving is entirely before opening the debit transaction. Even SQL
    // failure permanently consumes this recipient; no refund/retry protocol.
    fn reserve(&self, approval: DormantLaunchApproval<'_>) -> Result<ReservedDormantDelivery> {
        if !ptr::eq(self, approval.launch) {
            return Err(DebitError("approval belongs to another dormant launch"));
        }
        let work = self.declaration.exact_work()?;
        if self.pid != std::process::id() || approval.pending.pid != self.pid {
            return Err(DebitError("dormant launch belongs to another process"));
        }
        if work != approval.pending.work {
            return Err(DebitError("dormant work differs from pending debit"));
        }
        // Move the sole recipient out, not a clone/reference that could enter
        // twice. The empty slot remains empty after SQL error or lost delivery.
        let recipient = self.recipient.borrow_mut().take()
            .ok_or(DebitError("dormant recipient already reserved"))?;
        if recipient.pid != self.pid {
            return Err(DebitError("dormant launch belongs to another process"));
        }
        if recipient.work != work {
            return Err(DebitError("dormant work differs from pending debit"));
        }
        Ok(ReservedDormantDelivery { recipient, pending: approval.pending })
    }

    fn deliver(&self, approval: DormantLaunchApproval<'_>) -> Result<DormantWitnessStop> {
        self.reserve(approval)?.deliver()
    }
}

impl ReservedDormantDelivery {
    fn deliver(self) -> Result<DormantWitnessStop> {
        // Actual non-Clone marker moves straight from confirmed COMMIT/close
        // into the one reserved entry, never reconstructed from work or ledger.
        self.recipient.enter(self.pending.commit()?)
    }
}

impl DormantRecipient {
    fn enter(self, marker: CommittedDebit) -> Result<DormantWitnessStop> {
        if marker._pid != std::process::id() || marker._pid != self.pid {
            return Err(DebitError("committed debit belongs to another process"));
        }
        if marker._work != self.work {
            return Err(DebitError("invalid dormant recipient delivery"));
        }
        // Marker is consumed here. There is deliberately no cold-entry authority,
        // source inspection, existing-ledger shortcut or refund on this stop.
        Ok(DormantWitnessStop::ColdEntryUnavailable)
    }
}

#[cfg(test)]
#[path = "operator_work_debit_tests.rs"]
mod tests;
