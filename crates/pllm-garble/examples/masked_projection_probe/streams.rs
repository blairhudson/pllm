//! Socket endpoints for the synthetic projection example only.
use super::Result;
use std::{
    io::{self, Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    os::{
        fd::OwnedFd,
        unix::net::UnixStream,
    },
    thread,
    time::{Duration, Instant},
};

pub(super) const LINK_CONTROL: &str = "PLLM_SIGMA_PROBE_LINK_CONTROL";
pub(super) type Links = [[Stream; 2]; 3];
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

pub(super) enum Stream {
    Local(UnixStream),
    Tcp(TcpStream),
}

impl Stream {
    pub(super) fn from_fd(fd: OwnedFd, tcp: bool) -> Self {
        if tcp {
            Self::Tcp(fd.into())
        } else {
            Self::Local(fd.into())
        }
    }

    pub(super) fn into_fd(self) -> OwnedFd {
        match self {
            Self::Local(stream) => stream.into(),
            Self::Tcp(stream) => stream.into(),
        }
    }

    pub(super) fn timed(self) -> io::Result<Self> {
        let timeout = Some(Duration::from_secs(30));
        match &self {
            Self::Local(stream) => {
                stream.set_read_timeout(timeout)?;
                stream.set_write_timeout(timeout)?;
            }
            Self::Tcp(stream) => {
                stream.set_read_timeout(timeout)?;
                stream.set_write_timeout(timeout)?;
                stream.set_nodelay(true)?;
            }
        }
        Ok(self)
    }
}

impl Read for Stream {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Local(stream) => stream.read(buffer),
            Self::Tcp(stream) => stream.read(buffer),
        }
    }
}

impl Write for Stream {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        match self {
            Self::Local(stream) => stream.write(buffer),
            Self::Tcp(stream) => stream.write(buffer),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(super) fn local_links() -> io::Result<Links> {
    let pair = || UnixStream::pair().map(|(a, b)| [Stream::Local(a), Stream::Local(b)]);
    Ok([pair()?, pair()?, pair()?])
}

pub(super) fn tcp_links(path: std::ffi::OsString) -> Result<Links> {
    let address = |port| SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let bind = || TcpListener::bind(address(0));
    let [a, b, peer] = [bind()?, bind()?, bind()?];
    // Only three loopback port numbers each way cross the private control socket.
    let mut control = UnixStream::connect(path)?;
    control.set_read_timeout(Some(CONNECT_TIMEOUT))?;
    control.set_write_timeout(Some(CONNECT_TIMEOUT))?;
    let mut ports = [0_u8; 6];
    for (bytes, listener) in ports.chunks_exact_mut(2).zip([&a, &b, &peer]) {
        bytes.copy_from_slice(&listener.local_addr()?.port().to_be_bytes());
    }
    control.write_all(&ports)?;
    control.read_exact(&mut ports)?;
    drop(control);
    let pair = |listener: TcpListener, port: [u8; 2]| -> Result<[Stream; 2]> {
        let sender = TcpStream::connect_timeout(&address(u16::from_be_bytes(port)), CONNECT_TIMEOUT)?;
        listener.set_nonblocking(true)?;
        let deadline = Instant::now() + CONNECT_TIMEOUT;
        let receiver = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(error)
                    if error.kind() == io::ErrorKind::WouldBlock && Instant::now() < deadline =>
                {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(error) => return Err(error.into()),
            }
        };
        receiver.set_nonblocking(false)?;
        Ok([Stream::Tcp(sender), Stream::Tcp(receiver)])
    };
    Ok([
        pair(a, [ports[0], ports[1]])?,
        pair(b, [ports[2], ports[3]])?,
        pair(peer, [ports[4], ports[5]])?,
    ])
}
