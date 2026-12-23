"""Immutable local files beneath an explicitly selected, private project directory."""

import ctypes
import fcntl
import json
import os
import re
import secrets
import stat
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Never

from pydantic import BaseModel

from .story import Record, checksum

_RENAME_EXCL = 0x4
_RENAME_NOREPLACE = 1
_AT_FDCWD = -2 if sys.platform == "darwin" else -100


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def _invalid_constant(value: str) -> Never:
    raise ValueError(f"{value} is not a valid JSON number")


def decode[T: BaseModel](model: type[T], data: bytes | str) -> T:
    text = data.decode("utf-8") if isinstance(data, bytes) else data
    data_object = json.loads(
        text, object_pairs_hook=_unique_fields, parse_constant=_invalid_constant
    )
    return model.model_validate(data_object)


def _flush(descriptor: int) -> None:
    """Reach stable storage. On macOS fsync can leave data in the drive's cache."""
    if sys.platform == "darwin":
        fcntl.fcntl(descriptor, fcntl.F_FULLFSYNC)
    else:
        os.fsync(descriptor)


def _rename_exclusive(directory: int, source: str, target: str) -> None:
    """Publish within one directory without replacing even an empty destination."""
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename, flags = libc.renameatx_np, _RENAME_EXCL
    else:
        rename, flags = libc.renameat2, _RENAME_NOREPLACE

    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    if rename(directory, os.fsencode(source), directory, os.fsencode(target), flags):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), target)


def move_exclusive(source: Path, target: Path) -> None:
    """Move a file or folder back by absolute path, never replacing what is now at the target.

    Absolute paths avoid opening the source directory, which macOS refuses for the Trash.
    """
    _rename_exclusive(_AT_FDCWD, os.fspath(source.absolute()), os.fspath(target.absolute()))
    _sync(target.parent)


def _sync(directory: Path) -> None:
    descriptor = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _flush(descriptor)
    finally:
        os.close(descriptor)


def replace_private(path: Path, data: bytes) -> None:
    """Atomically save mutable preferences or an unapproved proposal."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temporary:
        temporary.write(data)
        temporary.flush()
        _flush(temporary.fileno())
        os.replace(temporary.name, path)
        _sync(path.parent)


class ContentManager:
    def __init__(self, root: Path) -> None:
        self.root = Path(os.path.abspath(root))
        if root.resolve() != self.root:
            raise ValueError("Choose a direct project path without symbolic links")

    def create(self) -> None:
        self.root.mkdir(parents=True, mode=0o700)
        _sync(self.root.parent)

    def publish_directory(self, destination: Path) -> None:
        if destination.parent != self.root.parent:
            raise ValueError("Publish a book in the same directory as its temporary copy")
        directory = os.open(self.root.parent, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            _rename_exclusive(directory, self.root.name, destination.name)
            _flush(directory)
        finally:
            os.close(directory)

    def start_work(self) -> None:
        self.path("work").mkdir(mode=0o700)
        _sync(self.root)

    @contextmanager
    def lock(self, *, repairing: bool = False) -> Iterator[None]:
        directory = os.open(self.root, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (
                not repairing
                and self.root.name.startswith(".")
                and self.root.name.endswith(".repair")
                and (self.root / "repair.json").exists()
            ):
                raise ValueError("Incomplete repair. Resume repair from the original book.")
            yield
        finally:
            os.close(directory)

    def path(self, name: str) -> Path:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or not relative.name:
            raise ValueError("Invalid relative project path")
        path = self.root / relative
        if path.resolve() != path:
            raise ValueError("Symbolic link in project path")
        if path.exists():
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Project files must be private regular files")
        return path

    def read(self, name: str) -> bytes:
        return self.path(name).read_bytes()

    def write(self, name: str, data: bytes) -> Path:
        """Publish by exclusive link. A retry can only reproduce the same bytes."""
        target = self.path(name)
        if target.exists():
            if target.read_bytes() != data:
                raise FileExistsError(f"Different content already exists at {target}")
            _sync(target.parent)
            return target
        if not target.parent.exists():
            target.parent.mkdir(mode=0o700)
            _sync(target.parent.parent)
        directory = os.open(target.parent, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if hasattr(os, "O_TMPFILE"):
                # An unnamed Linux inode has exactly one name even after a crash during publication.
                descriptor = os.open(".", os.O_TMPFILE | os.O_WRONLY, 0o600, dir_fd=directory)
                with os.fdopen(descriptor, "wb") as temporary:
                    temporary.write(data)
                    temporary.flush()
                    os.fsync(descriptor)
                    os.link(f"/proc/self/fd/{descriptor}", target.name, dst_dir_fd=directory)
                    os.fsync(directory)
            elif sys.platform == "darwin":
                self._publish_darwin(directory, target.name, data)
            else:
                raise OSError("Publishing project files needs Linux O_TMPFILE or macOS")
        finally:
            os.close(directory)
        return target

    @staticmethod
    def _publish_darwin(directory: int, name: str, data: bytes) -> None:
        """Exclusive rename keeps one name per file. A crash can leave only a hidden temporary."""
        temporary_name = f".{name}.{secrets.token_hex(8)}.partial"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        descriptor = os.open(temporary_name, flags, 0o600, dir_fd=directory)
        try:
            with os.fdopen(descriptor, "wb") as temporary:
                temporary.write(data)
                temporary.flush()
                _flush(descriptor)
            _rename_exclusive(directory, temporary_name, name)
        except BaseException:
            try:
                os.unlink(temporary_name, dir_fd=directory)
            except FileNotFoundError:
                pass
            raise
        _flush(directory)

    def put(self, value: Record | str) -> str:
        data = value.encode()
        digest = checksum(data)
        self.write(f"work/{digest}", data)
        return digest

    def text(self, digest: str) -> str:
        if re.fullmatch(r"[a-f0-9]{64}", digest) is None:
            raise ValueError("Invalid content reference")
        data = self.read(f"work/{digest}")
        if checksum(data) != digest:
            raise ValueError("Work file checksum mismatch")
        return data.decode()

    def get[T: Record](self, model: type[T], digest: str) -> T:
        return decode(model, self.text(digest))
