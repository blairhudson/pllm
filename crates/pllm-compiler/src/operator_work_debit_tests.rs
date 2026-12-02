use super::*;
use std::fs::{self, OpenOptions};
use std::sync::atomic::{AtomicU64, Ordering};

const ID: [u8; 64] = [b'a'; 64];
static NEXT: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    directory: PathBuf,
    path: PathBuf,
}

impl Fixture {
    fn empty() -> Self {
        // Exclusive directory creation: never adopt or inspect operator accounts.
        let directory = std::env::temp_dir().join(format!(
            "pllm-operator-debit-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .unwrap().as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("account.sqlite");
        Self { directory, path }
    }

    fn with_schema(schema: &str, row: &str) -> Self {
        let fixture = Self::empty();
        // The only provisioning in this foundation is an explicitly new test DB.
        OpenOptions::new().write(true).create_new(true).open(&fixture.path).unwrap();
        let db = Connection::open(&fixture.path).unwrap();
        db.execute(schema).unwrap();
        if !row.is_empty() {
            db.execute(&format!("INSERT INTO account VALUES {row}")).unwrap();
        }
        db.close().unwrap();
        fixture
    }

    fn account(remaining: i64, generation: i64) -> Self {
        Self::with_schema(
            "CREATE TABLE account (\
             singleton INTEGER PRIMARY KEY CHECK(singleton = 1), \
             account_id TEXT NOT NULL UNIQUE, \
             initial INTEGER NOT NULL CHECK(typeof(initial) = 'integer' AND initial > 0), \
             remaining INTEGER NOT NULL CHECK(typeof(remaining) = 'integer' \
             AND remaining >= 0 AND remaining <= initial), \
             generation INTEGER NOT NULL CHECK(typeof(generation) = 'integer' \
             AND generation >= 0))",
            &format!("(1, '{}', 100, {remaining}, {generation})", "a".repeat(64)),
        )
    }

    fn snapshot(&self) -> AccountSnapshot {
        let db = Connection::open(&self.path).unwrap();
        let snapshot = AccountSnapshot::read(&db).unwrap();
        db.close().unwrap();
        snapshot
    }

    fn execute(&self, sql: &str) {
        let db = Connection::open(&self.path).unwrap();
        db.execute(sql).unwrap();
        db.close().unwrap();
    }

    fn pending(&self, work: i64) -> PendingDebit {
        PendingDebit::prepare(&self.path, &ID, work).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        // Exclusively created test directory, never an operator-controlled path.
        let _ = fs::remove_dir_all(&self.directory);
    }
}

#[test]
fn exact_debit_and_marker_drop_never_refunds() {
    let fixture = Fixture::account(100, 0);
    let pending = fixture.pending(37);
    assert_eq!(fixture.snapshot().remaining, 100); // Approval does not debit.
    let marker = pending.commit().unwrap();
    assert_eq!(marker._work, 37);
    assert_eq!(marker._pid, std::process::id());
    drop(marker);
    assert_eq!(fixture.snapshot(), AccountSnapshot {
        identity: ID, initial: 100, remaining: 63, generation: 1,
    });
    fixture.pending(63).commit().unwrap();
    assert_eq!(fixture.snapshot().remaining, 0);
    assert_eq!(fixture.snapshot().generation, 2);
}

#[test]
fn stale_pending_cannot_spend_twice() {
    let fixture = Fixture::account(100, 0);
    let stale = fixture.pending(20);
    fixture.pending(10).commit().unwrap();
    assert_eq!(stale.commit().unwrap_err(), DebitError("stale or foreign account snapshot"));
    assert_eq!(fixture.snapshot().remaining, 90);
    assert_eq!(fixture.snapshot().generation, 1);
}

#[test]
fn every_snapshot_field_is_compared() {
    for update in [
        format!("account_id = '{}'", "b".repeat(64)),
        "initial = 101".to_owned(),
        "remaining = 99".to_owned(),
        "generation = 1".to_owned(),
    ] {
        let fixture = Fixture::account(100, 0);
        let pending = fixture.pending(10);
        fixture.execute(&format!("UPDATE account SET {update}"));
        let changed = fixture.snapshot();
        assert!(pending.commit().is_err());
        assert_eq!(fixture.snapshot(), changed);
    }
}

#[test]
fn foreign_identity_and_pid_refused() {
    let fixture = Fixture::account(100, 0);
    assert!(PendingDebit::prepare(&fixture.path, &[b'b'; 64], 10).is_err());
    let mut pending = fixture.pending(10);
    pending.pid = std::process::id().wrapping_add(1);
    assert_eq!(pending.commit().unwrap_err(),
               DebitError("pending debit belongs to another process"));
    assert_eq!(fixture.snapshot().remaining, 100);
}

#[test]
fn exhausted_insufficient_and_nonpositive_refused() {
    for (remaining, generation, work) in [(0, 0, 1), (3, 0, 4), (100, i64::MAX, 1)] {
        let fixture = Fixture::account(remaining, generation);
        let before = fixture.snapshot();
        assert!(fixture.pending(work).commit().is_err());
        assert_eq!(fixture.snapshot(), before);
    }
    let fixture = Fixture::account(100, 0);
    for work in [0, -1, i64::MIN] {
        assert!(PendingDebit::prepare(&fixture.path, &ID, work).is_err());
    }
    assert!(fixture.pending(i64::MAX).commit().is_err());
    assert_eq!(fixture.snapshot().remaining, 100);
}

#[test]
fn missing_and_relative_paths_never_create_accounts() {
    let fixture = Fixture::empty();
    assert!(PendingDebit::prepare(&fixture.path, &ID, 1).is_err());
    assert!(!fixture.path.exists());
    assert!(Connection::open(Path::new("relative-account.sqlite")).is_err());
    assert!(Connection::open(&fixture.directory).is_err());
    OpenOptions::new().write(true).create_new(true).open(&fixture.path).unwrap();
    fs::write(&fixture.path, b"not a SQLite database").unwrap();
    assert!(PendingDebit::prepare(&fixture.path, &ID, 1).is_err());
}

#[test]
fn missing_table_and_empty_or_extra_rows_refused() {
    let schema = "CREATE TABLE account (singleton, account_id, initial, remaining, generation)";
    let fixture = Fixture::with_schema(schema, "");
    assert!(PendingDebit::prepare(&fixture.path, &ID, 1).is_err());
    fixture.execute("DROP TABLE account");
    assert!(PendingDebit::prepare(&fixture.path, &ID, 1).is_err());
    let fixture = Fixture::with_schema(schema, &format!(
        "(1, '{}', 100, 100, 0), (2, '{}', 100, 100, 0)",
        "a".repeat(64), "b".repeat(64)
    ));
    assert!(PendingDebit::prepare(&fixture.path, &ID, 1).is_err());
}

#[test]
fn malformed_sqlite_values_are_not_coerced() {
    let id = format!("'{}'", "a".repeat(64));
    let fields = ["1", &id, "100", "100", "0"];
    let invalid: &[(usize, &str)] = &[
        (0, "'1'"), (0, "1.0"), (0, "2"),
        (1, "NULL"), (1, "'abcd'"),
        (2, "0"), (2, "-1"), (2, "100.0"), (2, "'100'"),
        (2, "9223372036854775808"), (2, "NULL"),
        (3, "-1"), (3, "101"), (3, "100.0"), (3, "'100'"),
        (4, "-1"), (4, "0.0"), (4, "'0'"), (4, "NULL"),
    ];
    for &(column, value) in invalid {
        let mut row = fields;
        row[column] = value;
        let fixture = Fixture::with_schema(
            "CREATE TABLE account (singleton, account_id, initial, remaining, generation)",
            &format!("({})", row.join(",")),
        );
        assert!(PendingDebit::prepare(&fixture.path, &ID, 1).is_err(), "column {column}: {value}");
    }
    for identity in [
        format!("'{}'", "A".repeat(64)),
        format!("'{}'", "g".repeat(64)),
        format!("x'{}'", "61".repeat(64)),
        format!("'{}' || char(0)", "a".repeat(64)),
    ] {
        let fixture = Fixture::with_schema(
            "CREATE TABLE account (singleton, account_id, initial, remaining, generation)",
            &format!("(1, {identity}, 100, 100, 0)"),
        );
        assert!(PendingDebit::prepare(&fixture.path, &ID, 1).is_err());
    }
}

#[test]
fn failed_update_rolls_back_without_marker() {
    let fixture = Fixture::account(100, 0);
    fixture.execute("CREATE TRIGGER refuse_debit AFTER UPDATE ON account \
                     BEGIN SELECT RAISE(ABORT, 'test refusal'); END");
    assert!(fixture.pending(10).commit().is_err());
    assert_eq!(fixture.snapshot().remaining, 100);
    assert_eq!(fixture.snapshot().generation, 0);
    fixture.execute("DROP TRIGGER refuse_debit");
    fixture.pending(10).commit().unwrap(); // Fresh pending, never retry consumed one.
}

#[test]
fn zero_direct_changes_and_trigger_mutation_roll_back() {
    for trigger in [
        "CREATE TRIGGER alter_debit BEFORE UPDATE ON account \
         BEGIN SELECT RAISE(IGNORE); END",
        "CREATE TRIGGER alter_debit AFTER UPDATE ON account \
         BEGIN UPDATE account SET remaining = 0; END",
    ] {
        let fixture = Fixture::account(100, 0);
        fixture.execute(trigger);
        assert!(fixture.pending(10).commit().is_err());
        assert_eq!(fixture.snapshot().remaining, 100);
        assert_eq!(fixture.snapshot().generation, 0);
    }
}

#[test]
fn busy_commit_is_terminal_and_delivers_no_marker() {
    let fixture = Fixture::account(100, 0);
    // Explicit rollback-journal mode gives a real COMMIT failure: an existing
    // reader permits BEGIN IMMEDIATE/UPDATE but prevents the exclusive commit.
    let reader = Connection::open(&fixture.path).unwrap();
    let mode = reader.prepare("PRAGMA journal_mode=DELETE").unwrap();
    assert_eq!(mode.step().unwrap(), ROW);
    assert_eq!(mode.step().unwrap(), DONE);
    mode.finish().unwrap();
    let pending = fixture.pending(10);
    reader.execute("BEGIN").unwrap();
    assert_eq!(AccountSnapshot::read(&reader).unwrap().remaining, 100);
    assert_eq!(pending.commit().unwrap_err(), DebitError("SQL step failed"));
    reader.execute("ROLLBACK").unwrap();
    reader.close().unwrap();
    assert_eq!(fixture.snapshot().remaining, 100);
    assert_eq!(fixture.snapshot().generation, 0);
}

#[test]
fn uncommitted_close_rolls_back_and_busy_close_is_not_confirmation() {
    let fixture = Fixture::account(100, 0);
    {
        let db = Connection::open(&fixture.path).unwrap();
        db.execute("BEGIN IMMEDIATE").unwrap();
        db.execute("UPDATE account SET remaining = 50").unwrap();
        // Refusal/unwind path drops connection, never delivers committed marker.
    }
    assert_eq!(fixture.snapshot().remaining, 100);
    let db = Connection::open(&fixture.path).unwrap();
    let statement = db.prepare("SELECT * FROM account").unwrap();
    let raw = statement.raw;
    std::mem::forget(statement); // Test the otherwise unreachable BUSY close.
    assert_eq!(db.close(), Err(DebitError("account close not confirmed")));
    // SAFETY: leaked statement remains live on close_v2's deferred connection.
    // Finalization releases both; no confirmation or debit retry occurs.
    assert_eq!(unsafe { sqlite3_finalize(raw) }, OK);
    assert_eq!(fixture.snapshot().remaining, 100);
}

fn dormant_launch(length: usize) -> DormantDebitWitnessLaunch {
    DormantDebitWitnessLaunch::new(DormantDeclaration::synthetic(length)).unwrap()
}

#[test]
fn dormant_witness_delivers_exact_debit_only_to_explicit_cold_stop() {
    for length in DORMANT_LENGTHS {
        let fixture = Fixture::account(100, 0);
        let launch = dormant_launch(length);
        let approval = launch.approve(&fixture.path, &ID).unwrap();
        assert_eq!(fixture.snapshot().remaining, 100);
        assert_eq!(launch.deliver(approval).unwrap(), DormantWitnessStop::ColdEntryUnavailable);
        assert_eq!(fixture.snapshot(), AccountSnapshot {
            identity: ID, initial: 100, remaining: 100 - length as i64, generation: 1,
        });
        assert!(launch.approve(&fixture.path, &ID).is_err());
    }
}

#[test]
fn dormant_equal_bytes_on_another_launch_cannot_transplant_approval() {
    let fixture = Fixture::account(100, 0);
    let first = dormant_launch(8);
    let second = dormant_launch(8);
    assert_eq!(first.declaration.bytes, second.declaration.bytes);
    let approval = first.approve(&fixture.path, &ID).unwrap();
    assert_eq!(second.deliver(approval).unwrap_err(),
               DebitError("approval belongs to another dormant launch"));
    assert_eq!(fixture.snapshot().remaining, 100);
    assert_eq!(fixture.snapshot().generation, 0);
    assert!(second.recipient.borrow().is_some());
    // A fresh approval, bound to its own launch, remains independently usable.
    let own = second.approve(&fixture.path, &ID).unwrap();
    assert_eq!(second.deliver(own).unwrap(), DormantWitnessStop::ColdEntryUnavailable);
    assert_eq!(fixture.snapshot().remaining, 92);
}

#[test]
fn dormant_wrong_length_and_declaration_never_debit() {
    let fixture = Fixture::account(100, 0);
    for length in [0, 7, 9, 15, 17, usize::MAX] {
        assert!(DormantDebitWitnessLaunch::new(DormantDeclaration::synthetic(length)).is_err());
    }
    let mut declaration = DormantDeclaration::synthetic(8);
    declaration.bytes[0] ^= 1; // Same length is not exact declaration equality.
    assert!(DormantDebitWitnessLaunch::new(declaration).is_err());
    let declaration = DormantDeclaration { bytes: Vec::new(), length: 8 };
    assert!(DormantDebitWitnessLaunch::new(declaration).is_err());

    // Revalidation also rejects corrupted private state before any debit SQL.
    let mut launch = dormant_launch(8);
    launch.declaration.length = 9;
    assert!(launch.approve(&fixture.path, &ID).is_err());
    launch.declaration.length = 8;
    launch.declaration.bytes.push(0);
    assert!(launch.approve(&fixture.path, &ID).is_err());
    assert_eq!(fixture.snapshot().remaining, 100);
    assert_eq!(fixture.snapshot().generation, 0);
}

#[test]
fn dormant_exact_work_and_pid_checked_before_debit() {
    let fixture = Fixture::account(100, 0);
    let launch = dormant_launch(8);
    let mut approval = launch.approve(&fixture.path, &ID).unwrap();
    approval.pending.work = 16;
    assert_eq!(launch.deliver(approval).unwrap_err(),
               DebitError("dormant work differs from pending debit"));
    let mut approval = launch.approve(&fixture.path, &ID).unwrap();
    approval.pending.pid = std::process::id().wrapping_add(1);
    assert_eq!(launch.deliver(approval).unwrap_err(),
               DebitError("dormant launch belongs to another process"));
    assert!(launch.recipient.borrow().is_some());
    let mut foreign = dormant_launch(8);
    foreign.pid = std::process::id().wrapping_add(1);
    assert!(foreign.approve(&fixture.path, &ID).is_err());
    assert_eq!(fixture.snapshot().remaining, 100);
    assert_eq!(fixture.snapshot().generation, 0);
}

#[test]
fn dormant_reservation_is_one_shot_before_sql_including_refusal() {
    let fixture = Fixture::account(100, 0);
    let launch = dormant_launch(8);
    let first = launch.approve(&fixture.path, &ID).unwrap();
    let second = launch.approve(&fixture.path, &ID).unwrap();
    let reserved = launch.reserve(first).unwrap();
    assert!(launch.recipient.borrow().is_none());
    assert_eq!(fixture.snapshot().remaining, 100);
    assert_eq!(launch.deliver(second).unwrap_err(),
               DebitError("dormant recipient already reserved"));
    fixture.execute("CREATE TRIGGER refuse_dormant AFTER UPDATE ON account \
                     BEGIN SELECT RAISE(ABORT, 'test refusal'); END");
    assert!(reserved.deliver().is_err());
    assert_eq!(fixture.snapshot().remaining, 100);
    assert_eq!(fixture.snapshot().generation, 0);
    assert!(launch.approve(&fixture.path, &ID).is_err());
}

#[test]
fn dormant_postcommit_lost_delivery_burns_debit_without_refund() {
    let fixture = Fixture::account(100, 0);
    let launch = dormant_launch(8);
    let approval = launch.approve(&fixture.path, &ID).unwrap();
    let reserved = launch.reserve(approval).unwrap();
    // Exercise actual SQLite commit/close, then lose the actual marker at the
    // handoff boundary. No callback or alternate delivery route is installed.
    let marker = reserved.pending.commit().unwrap();
    drop(marker);
    drop(reserved.recipient);
    assert!(launch.recipient.borrow().is_none());
    assert!(launch.approve(&fixture.path, &ID).is_err());
    assert_eq!(fixture.snapshot(), AccountSnapshot {
        identity: ID, initial: 100, remaining: 92, generation: 1,
    });
}

#[test]
fn dormant_entry_consumes_postcommit_foreign_pid_marker_without_refund() {
    let fixture = Fixture::account(100, 0);
    let launch = dormant_launch(8);
    let approval = launch.approve(&fixture.path, &ID).unwrap();
    let reserved = launch.reserve(approval).unwrap();
    let mut marker = reserved.pending.commit().unwrap();
    marker._pid = std::process::id().wrapping_add(1);
    assert_eq!(reserved.recipient.enter(marker).unwrap_err(),
               DebitError("committed debit belongs to another process"));
    assert!(launch.approve(&fixture.path, &ID).is_err());
    assert_eq!(fixture.snapshot().remaining, 92);
    assert_eq!(fixture.snapshot().generation, 1);
}
