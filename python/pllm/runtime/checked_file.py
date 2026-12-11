"""Descriptor ownership and identity checks for bounded source readers."""

import os
import stat


def _stat_identity(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _open_checked_regular(path, target_identity, *, changed, follow_symlinks):
    """Return an owned descriptor after a nonblocking open and target check."""
    nonblock = getattr(os, "O_NONBLOCK", None)
    nofollow = 0 if follow_symlinks else getattr(os, "O_NOFOLLOW", None)
    if nonblock is None or nofollow is None:
        raise changed
    fd = os.open(path, os.O_RDONLY | nonblock | nofollow | getattr(os, "O_CLOEXEC", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or _stat_identity(info) != target_identity:
            raise changed
        return fd
    except BaseException:
        os.close(fd)
        raise
