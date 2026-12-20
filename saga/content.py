"""Immutable local files beneath an explicitly selected, private project directory."""

import fcntl
import json
import os
import re
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Never

from pydantic import BaseModel

from .story import Record, checksum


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


def _sync(directory: Path) -> None:
    descriptor = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def replace_private(path: Path, data: bytes) -> None:
    """Atomically save mutable preferences or an unapproved proposal."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temporary:
        temporary.write(data)
        temporary.flush()
        os.fsync(temporary.fileno())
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

    def start_work(self) -> None:
        self.path("work").mkdir(mode=0o700)
        _sync(self.root)

    @contextmanager
    def lock(self) -> Iterator[None]:
        directory = os.open(self.root, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
            # An unnamed Linux inode has exactly one name even after a crash during publication.
            descriptor = os.open(".", os.O_TMPFILE | os.O_WRONLY, 0o600, dir_fd=directory)
            with os.fdopen(descriptor, "wb") as temporary:
                temporary.write(data)
                temporary.flush()
                os.fsync(descriptor)
                os.link(f"/proc/self/fd/{descriptor}", target.name, dst_dir_fd=directory)
                os.fsync(directory)
        finally:
            os.close(directory)
        return target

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
