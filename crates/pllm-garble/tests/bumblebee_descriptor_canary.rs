//! Public-marker-only Darwin arm64 descriptor wiring canary.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {
    eprintln!("BumbleBee descriptor canary skipped: requires arm64 macOS");
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> std::io::Result<()> {
    darwin::run()
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod darwin {
    use pllm_core::fd_close_once::UnixCloseOnceFd;
    use std::env;
    use std::ffi::{c_char, CString};
    use std::fs::{File, OpenOptions};
    use std::io::{self, Read, Write};
    use std::mem::{self, MaybeUninit};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::ptr;
    use std::time::{Duration, Instant};

    const TIMEOUT: Duration = Duration::from_secs(5);
    const PAUSE: Duration = Duration::from_millis(1);
    const SOURCE_MIN: RawFd = 10;
    const PROVIDER: RawFd = 3;
    const CLIENT: RawFd = 4;
    const MARKER_BYTES: usize = 8;

    type UserIds = [libc::uid_t; 2];
    type CoreLimits = (libc::rlim_t, libc::rlim_t);

    #[derive(Debug, PartialEq, Eq)]
    enum Refusal {
        CoreLimitSetFailed,
        CoreLimitQueryFailed,
        CoreLimitNonzero,
        IdentityUnknown,
        IdentityCollision,
        ConfinementEvidenceMissing,
    }

    fn query_core_limits() -> io::Result<CoreLimits> {
        let mut limits = MaybeUninit::<libc::rlimit>::uninit();
        syscall_result(unsafe { libc::getrlimit(libc::RLIMIT_CORE, limits.as_mut_ptr()) })?;
        let limits = unsafe { limits.assume_init() };
        Ok((limits.rlim_cur, limits.rlim_max))
    }

    fn set_zero_core_limits() -> io::Result<()> {
        let limits = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        syscall_result(unsafe { libc::setrlimit(libc::RLIMIT_CORE, &limits) })?;
        Ok(())
    }

    fn require_zero_core_limits(limits: io::Result<CoreLimits>) -> Result<(), Refusal> {
        match limits {
            Ok((0, 0)) => Ok(()),
            Ok(_) => Err(Refusal::CoreLimitNonzero),
            Err(_) => Err(Refusal::CoreLimitQueryFailed),
        }
    }

    fn lower_and_verify_core_limits(
        set: impl FnOnce() -> io::Result<()>,
        query: impl FnOnce() -> io::Result<CoreLimits>,
    ) -> Result<(), Refusal> {
        set().map_err(|_| Refusal::CoreLimitSetFailed)?;
        require_zero_core_limits(query())
    }

    fn user_ids() -> io::Result<UserIds> {
        let ids = unsafe { [libc::getuid(), libc::geteuid()] };
        if ids.contains(&libc::uid_t::MAX) {
            return Err(refused(Refusal::IdentityUnknown));
        }
        Ok(ids)
    }

    // Test-only refusal check. Passing these predicates would establish no
    // authority to admit material; this executable has no confidential path.
    fn check_launch_prerequisites(
        roles: [Option<UserIds>; 2],
        confinement_verified: bool,
    ) -> Result<(), Refusal> {
        let [Some(provider), Some(client)] = roles else {
            return Err(Refusal::IdentityUnknown);
        };
        if provider.contains(&libc::uid_t::MAX) || client.contains(&libc::uid_t::MAX) {
            return Err(Refusal::IdentityUnknown);
        }
        if provider.iter().any(|uid| client.contains(uid)) {
            return Err(Refusal::IdentityCollision);
        }
        if !confinement_verified {
            return Err(Refusal::ConfinementEvidenceMissing);
        }
        Ok(())
    }

    fn refused(reason: Refusal) -> io::Error {
        io::Error::other(format!("canary prerequisite refused: {reason:?}"))
    }

    fn check_refusal_cases() {
        assert_eq!(
            lower_and_verify_core_limits(
                || Err(failure("injected set failure")),
                || { panic!("limit set failure must stop before query") }
            ),
            Err(Refusal::CoreLimitSetFailed)
        );
        assert_eq!(
            lower_and_verify_core_limits(|| Ok(()), || Err(failure("injected query failure"))),
            Err(Refusal::CoreLimitQueryFailed)
        );
        for limits in [(1, 0), (0, 1)] {
            assert_eq!(
                lower_and_verify_core_limits(|| Ok(()), || Ok(limits)),
                Err(Refusal::CoreLimitNonzero)
            );
        }
        assert_eq!(
            check_launch_prerequisites([Some([101, 101]), None], true),
            Err(Refusal::IdentityUnknown)
        );
        assert_eq!(
            check_launch_prerequisites([Some([101, 101]), Some([102, 102])], false),
            Err(Refusal::ConfinementEvidenceMissing)
        );
    }

    fn failure(message: &'static str) -> io::Error {
        io::Error::other(message)
    }

    fn errno_result(status: libc::c_int) -> io::Result<()> {
        if status == 0 {
            Ok(())
        } else {
            Err(io::Error::from_raw_os_error(status))
        }
    }

    fn syscall_result(status: libc::c_int) -> io::Result<libc::c_int> {
        if status == -1 {
            Err(io::Error::last_os_error())
        } else {
            Ok(status)
        }
    }

    fn duplicate(fd: RawFd, command: libc::c_int) -> io::Result<OwnedFd> {
        // A successful F_DUPFD returns a new owned descriptor.
        let fd = syscall_result(unsafe { libc::fcntl(fd, command, SOURCE_MIN) })?;
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    fn marker(role: RawFd) -> io::Result<&'static [u8; MARKER_BYTES]> {
        match role {
            PROVIDER => Ok(b"provider"),
            CLIENT => Ok(b"client!!"),
            _ => Err(failure("unknown child role")),
        }
    }

    fn marker_pipe(role: RawFd) -> io::Result<(OwnedFd, File)> {
        let mut fds = [-1; 2];
        syscall_result(unsafe { libc::pipe(fds.as_mut_ptr()) })?;
        // pipe filled both descriptors; adopt both before any fallible calls.
        let [read, write] = fds.map(|fd| unsafe { OwnedFd::from_raw_fd(fd) });
        for fd in [&read, &write] {
            syscall_result(unsafe {
                libc::fcntl(fd.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC)
            })?;
            syscall_result(unsafe {
                libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK)
            })?;
        }
        let mut write = File::from(write);
        // One short write into an empty nonblocking pipe, before either spawn.
        if write.write(marker(role)?)? != MARKER_BYTES {
            return Err(failure("short parent marker write"));
        }
        Ok((duplicate(read.as_raw_fd(), libc::F_DUPFD_CLOEXEC)?, write))
    }

    type Identity = (libc::dev_t, libc::ino_t);

    fn identity(fd: RawFd, kind: libc::mode_t) -> io::Result<Identity> {
        let mut stat = MaybeUninit::<libc::stat>::uninit();
        syscall_result(unsafe { libc::fstat(fd, stat.as_mut_ptr()) })?;
        // fstat initialized the record on success.
        let stat = unsafe { stat.assume_init() };
        if stat.st_mode & libc::S_IFMT != kind || stat.st_ino == 0 {
            return Err(failure("unexpected descriptor type or missing identity"));
        }
        Ok((stat.st_dev, stat.st_ino))
    }

    fn check_fd(
        fd: RawFd,
        kind: libc::mode_t,
        expected: Identity,
        flags: libc::c_int,
    ) -> io::Result<()> {
        let fd_flags = syscall_result(unsafe { libc::fcntl(fd, libc::F_GETFD) })?;
        let status = syscall_result(unsafe { libc::fcntl(fd, libc::F_GETFL) })?;
        if fd_flags != 0
            || status & (libc::O_ACCMODE | libc::O_NONBLOCK) != flags
            || identity(fd, kind)? != expected
        {
            return Err(failure("unexpected child descriptor identity or flags"));
        }
        Ok(())
    }

    fn census(role: RawFd) -> io::Result<()> {
        // Capacity exceeds the expected count; short, full, and oversized
        // censuses all fail. proc_pidinfo does not open a descriptor in us.
        let mut entries = [libc::proc_fdinfo {
            proc_fd: -1,
            proc_fdtype: 0,
        }; 16];
        let bytes = unsafe {
            libc::proc_pidinfo(
                libc::getpid(),
                libc::PROC_PIDLISTFDS,
                0,
                entries.as_mut_ptr().cast(),
                mem::size_of_val(&entries) as libc::c_int,
            )
        };
        let expected = [0, 1, 2, role];
        if bytes != (mem::size_of::<libc::proc_fdinfo>() * expected.len()) as libc::c_int {
            return Err(failure("unexpected child descriptor count"));
        }
        let mut actual = std::array::from_fn::<_, 4, _>(|index| entries[index].proc_fd);
        actual.sort_unstable();
        if actual != expected {
            return Err(failure("unexpected child descriptor numbers"));
        }
        Ok(())
    }

    fn child(
        role: RawFd,
        endpoint: Identity,
        null: Identity,
        parent_ids: UserIds,
    ) -> io::Result<()> {
        require_zero_core_limits(query_core_limits()).map_err(refused)?;
        if user_ids()? != parent_ids {
            return Err(failure(
                "child credentials differ from inherited credentials",
            ));
        }
        let marker = marker(role)?;
        census(role)?;
        for fd in 0..=2 {
            check_fd(fd, libc::S_IFCHR, null, libc::O_RDWR)?;
        }
        check_fd(
            role,
            libc::S_IFIFO,
            endpoint,
            libc::O_RDONLY | libc::O_NONBLOCK,
        )?;
        // The exact census and identity check established ownership of role.
        let mut input = unsafe { File::from_raw_fd(role) };
        let deadline = Instant::now() + TIMEOUT;
        let mut received = [0; MARKER_BYTES + 1];
        let mut len = 0;
        while Instant::now() < deadline {
            match input.read(&mut received[len..]) {
                Ok(0) if &received[..len] == marker => return Ok(()),
                Ok(0) => return Err(failure("short or wrong marker at EOF")),
                Ok(n) => {
                    len += n;
                    if len > MARKER_BYTES {
                        return Err(failure("trailing marker byte"));
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    std::thread::sleep(PAUSE)
                }
                Err(error) => return Err(error),
            }
        }
        Err(failure("marker EOF deadline exceeded"))
    }

    struct Child(Option<libc::pid_t>);

    impl Child {
        fn wait(&mut self, options: libc::c_int) -> io::Result<Option<libc::c_int>> {
            let pid = self.0.expect("child not yet reaped");
            let mut status = 0;
            match syscall_result(unsafe { libc::waitpid(pid, &mut status, options) }) {
                Ok(reaped) if reaped == pid => {
                    self.0 = None;
                    Ok(Some(status))
                }
                Ok(0) => Ok(None),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => Ok(None),
                Err(error) => {
                    if error.raw_os_error() == Some(libc::ECHILD) {
                        // No owned waitable PID remains; do not signal it.
                        self.0 = None;
                    }
                    Err(error)
                }
                _ => Err(failure("waitpid returned an unexpected PID")),
            }
        }

        fn require_success(&mut self, deadline: Instant) -> io::Result<()> {
            while Instant::now() < deadline {
                if let Some(status) = self.wait(libc::WNOHANG)? {
                    return if libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0 {
                        Ok(())
                    } else {
                        Err(io::Error::other(format!(
                            "child failed: wait status {status:#x}"
                        )))
                    };
                }
                std::thread::sleep(PAUSE);
            }
            Err(failure("child exit deadline exceeded"))
        }
    }

    impl Drop for Child {
        fn drop(&mut self) {
            if let Some(pid) = self.0 {
                // Unreaped direct child: its PID cannot be reused. Always try
                // to reap the exact PID, including if it already exited.
                let killed = syscall_result(unsafe { libc::kill(pid, libc::SIGKILL) });
                if let Err(error) = killed {
                    if error.raw_os_error() != Some(libc::ESRCH) {
                        eprintln!("canary child kill failed: {error}");
                    }
                }
                loop {
                    match self.wait(0) {
                        Ok(None) => continue, // EINTR
                        Ok(Some(_)) => break,
                        Err(error) => {
                            eprintln!("canary child reap failed: {error}");
                            break;
                        }
                    }
                }
            }
        }
    }

    fn spawn(
        executable: &CString,
        role: RawFd,
        pipe: &OwnedFd,
        null: &OwnedFd,
        endpoint: Identity,
        null_identity: Identity,
        parent_ids: UserIds,
    ) -> io::Result<Child> {
        let numbers = [
            role.to_string(),
            endpoint.0.to_string(),
            endpoint.1.to_string(),
            null_identity.0.to_string(),
            null_identity.1.to_string(),
            parent_ids[0].to_string(),
            parent_ids[1].to_string(),
        ]
        .map(|number| CString::new(number).expect("decimal has no NUL"));
        let mut argv = [ptr::null_mut::<c_char>(); 10];
        argv[0] = executable.as_ptr().cast_mut();
        argv[1] = c"--child".as_ptr().cast_mut();
        for (slot, number) in argv[2..9].iter_mut().zip(&numbers) {
            *slot = number.as_ptr().cast_mut();
        }
        let envp = [ptr::null_mut::<c_char>()];
        let mut attr = ptr::null_mut();
        let mut actions = ptr::null_mut();
        // These objects start null, are initialized by libc, and are
        // destroyed exactly once even when file-action setup fails.
        errno_result(unsafe { libc::posix_spawnattr_init(&mut attr) })?;
        let result: io::Result<Child> = (|| {
            errno_result(unsafe {
                libc::posix_spawnattr_setflags(&mut attr, libc::POSIX_SPAWN_CLOEXEC_DEFAULT as _)
            })?;
            errno_result(unsafe { libc::posix_spawn_file_actions_init(&mut actions) })?;
            let result: io::Result<Child> = (|| {
                for fd in 0..=2 {
                    errno_result(unsafe {
                        libc::posix_spawn_file_actions_adddup2(&mut actions, null.as_raw_fd(), fd)
                    })?;
                }
                errno_result(unsafe {
                    libc::posix_spawn_file_actions_adddup2(&mut actions, pipe.as_raw_fd(), role)
                })?;
                let mut pid = 0;
                errno_result(unsafe {
                    libc::posix_spawn(
                        &mut pid,
                        executable.as_ptr(),
                        &actions,
                        &attr,
                        argv.as_ptr(),
                        envp.as_ptr(),
                    )
                })?;
                Ok(Child(Some(pid)))
            })();
            let destroyed =
                errno_result(unsafe { libc::posix_spawn_file_actions_destroy(&mut actions) });
            let child = result?;
            destroyed?;
            Ok(child)
        })();
        let destroyed = errno_result(unsafe { libc::posix_spawnattr_destroy(&mut attr) });
        let child = result?;
        destroyed?;
        Ok(child)
    }

    fn parent() -> io::Result<()> {
        check_refusal_cases();
        lower_and_verify_core_limits(set_zero_core_limits, query_core_limits).map_err(refused)?;
        let parent_ids = user_ids()?;
        let executable = CString::new(env::current_exe()?.as_os_str().as_bytes())?;
        let null = OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/null")?;
        let null = duplicate(null.as_raw_fd(), libc::F_DUPFD_CLOEXEC)?;
        let null_identity = identity(null.as_raw_fd(), libc::S_IFCHR)?;
        let (provider_pipe, provider_write) = marker_pipe(PROVIDER)?;
        let (client_pipe, client_write) = marker_pipe(CLIENT)?;
        let provider_id = identity(provider_pipe.as_raw_fd(), libc::S_IFIFO)?;
        let client_id = identity(client_pipe.as_raw_fd(), libc::S_IFIFO)?;
        if provider_id == client_id {
            return Err(failure("role pipes must have distinct identities"));
        }
        // Unlike the mapped sources, this descriptor is explicitly
        // inheritable and omitted from both action lists.
        let omitted = File::open("/dev/zero")?;
        let sentinel = duplicate(omitted.as_raw_fd(), libc::F_DUPFD)?;
        drop(omitted);
        if syscall_result(unsafe { libc::fcntl(sentinel.as_raw_fd(), libc::F_GETFD) })? != 0 {
            return Err(failure("sentinel must be inheritable"));
        }
        let deadline = Instant::now() + TIMEOUT;
        let mut provider = spawn(
            &executable,
            PROVIDER,
            &provider_pipe,
            &null,
            provider_id,
            null_identity,
            parent_ids,
        )?;
        let mut client = spawn(
            &executable,
            CLIENT,
            &client_pipe,
            &null,
            client_id,
            null_identity,
            parent_ids,
        )?;
        drop((provider_pipe, client_pipe, sentinel, null));
        let mut writers = [provider_write, client_write].map(|writer| {
            let mut owner = UnixCloseOnceFd::new();
            assert!(owner.adopt(writer.into()).is_ok());
            owner
        });
        let closed = writers.each_mut().map(UnixCloseOnceFd::close);
        if closed.iter().any(Result::is_err) {
            return Err(failure("uncertain marker writer close; no retry"));
        }

        provider.require_success(deadline)?;
        client.require_success(deadline)?;
        // Both public child exits confirm their kernel-observed IDs matched
        // parent_ids. No distinct identities or confinement were provisioned.
        if check_launch_prerequisites([Some(parent_ids); 2], false)
            != Err(Refusal::IdentityCollision)
        {
            return Err(failure("expected same-identity launch refusal"));
        }
        println!(
            "BumbleBee descriptor canary: both role censuses, markers, EOFs and exits verified"
        );
        println!("BumbleBee launch canary: core limits 0/0; IdentityCollision; confidential launch refused");
        Ok(())
    }

    fn number<T: std::str::FromStr>(arg: &str) -> io::Result<T> {
        arg.parse()
            .map_err(|_| failure("invalid numeric child argument"))
    }

    pub(super) fn run() -> io::Result<()> {
        let arguments: Vec<_> = env::args().skip(1).collect();
        match arguments.as_slice() {
            [] => parent(),
            [flag, role, pipe_device, pipe_inode, null_device, null_inode, real_uid, effective_uid]
                if flag == "--child" =>
            {
                child(
                    number(role)?,
                    (number(pipe_device)?, number(pipe_inode)?),
                    (number(null_device)?, number(null_inode)?),
                    [number(real_uid)?, number(effective_uid)?],
                )
            }
            _ => Err(failure("unexpected descriptor canary arguments")),
        }
    }
}
