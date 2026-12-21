import fcntl
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
INSTALLER = ROOT / "install.sh"
linux_installer = pytest.mark.skipif(sys.platform != "linux", reason="Linux installer only")


def install(home: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(INSTALLER), *arguments],
        cwd=home,
        env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=600 if "--no-launch" in arguments else 10,
    )


def test_public_installer_and_source_use_the_release_branch() -> None:
    guide = (ROOT / "README.md").read_text()
    scripts = re.findall(r"https://raw\.githubusercontent\.com/\S+/install\.sh", guide)
    archives = re.findall(r"https://codeload\.github\.com/\S+", INSTALLER.read_text())
    assert set(scripts) == {"https://raw.githubusercontent.com/Lanerra/saga/master/install.sh"}
    assert set(archives) == {"https://codeload.github.com/Lanerra/saga/tar.gz/refs/heads/master"}


@linux_installer
def test_release_installer_matches_source_and_rejects_modified_packages(tmp_path: Path) -> None:
    checked = install(tmp_path, "--check-source", str(ROOT))
    assert checked.returncode == 0, checked.stderr
    assert "verified" in checked.stdout
    sample = tmp_path / "sample"
    shutil.copytree(ROOT / "saga", sample / "saga", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("LICENSE", "pyproject.toml", "uv.lock", "README.md", ".python-version"):
        shutil.copy(ROOT / name, sample)
    (sample / "saga" / "additional.py").write_text("unexpected")
    changed = install(tmp_path, "--check-source", str(sample))
    assert changed.returncode != 0 and "checksum" in changed.stderr
    assert not (tmp_path / ".local").exists()


@linux_installer
def test_installer_never_replaces_a_foreign_launcher(tmp_path: Path) -> None:
    path = tmp_path / ".local/bin/saga-desktop"
    path.parent.mkdir(parents=True)
    path.write_text("existing app")
    result = install(tmp_path, "--source", str(ROOT), "--no-launch")
    assert result.returncode != 0 and "existing" in result.stderr
    assert path.read_text() == "existing app"


@linux_installer
@pytest.mark.parametrize("busy", [True, False])
def test_uninstall_preserves_the_library_and_unrelated_files(tmp_path: Path, busy: bool) -> None:
    home = tmp_path / "new author"
    data = home / ".local/share/saga"
    path = data / "books" / "first" / "book.json"
    path.parent.mkdir(parents=True)
    path.write_text("manuscript")
    marker = data / "app" / "unrelated"
    marker.parent.mkdir()
    marker.touch()
    with path.open() as book:
        directory = os.open(data, os.O_DIRECTORY)
        try:
            if busy:
                fcntl.flock(directory, fcntl.LOCK_EX)
            result = install(home, "--uninstall")
        finally:
            os.close(directory)
        assert book.read() == path.read_text() == "manuscript"
    if busy:
        assert "Close SAGA" in result.stderr and result.returncode != 0
    else:
        assert result.returncode == 0
    assert marker.exists()


@linux_installer
def test_install_upgrade_and_uninstall_from_clean_home(
    tmp_path: Path, pytestconfig: pytest.Config
) -> None:
    if not pytestconfig.getoption("--live-installer"):
        pytest.skip("Needs --live-installer for network downloads")
    home = tmp_path / "New Author"
    home.mkdir()
    data = home / ".local/share/saga"
    current = data / "app/current"
    launcher = home / ".local/bin/saga-desktop"
    entry = home / ".local/share/applications/io.github.Lanerra.SAGA.desktop"
    files = [
        data / "books/first/book.json",
        data / "graphs/first/store",
        home / ".config/saga/settings.json",
    ]
    args = ("--no-launch", "--source", str(ROOT))
    first = install(home, *args)
    assert first.returncode == 0, first.stderr
    original = current.resolve(strict=True)
    assert launcher.is_file() and entry.is_file()
    for file in files:
        file.parent.mkdir(parents=True)
        file.write_bytes(b"keep")
    upgraded = install(home, *args)
    assert upgraded.returncode == 0, upgraded.stderr
    assert launcher.is_file() and entry.is_file() and not original.exists()
    assert current.resolve(strict=True) != original
    assert all(file.read_bytes() == b"keep" for file in files)
    removed = install(home, "--uninstall")
    assert removed.returncode == 0, removed.stderr
    assert not any(path.is_symlink() or path.exists() for path in (current, entry, launcher))
    assert all(file.read_bytes() == b"keep" for file in files)


def test_mac_launcher_from_checkout_with_spaces(tmp_path: Path) -> None:
    if sys.platform == "darwin":
        rejected = install(tmp_path, "--no-launch")
        assert rejected.returncode == 1 and "start-mac.sh" in rejected.stderr
        assert not (tmp_path / ".local").exists()
    checkout = tmp_path / "SAGA checkout"
    checkout.mkdir()
    launcher = shutil.copy2(ROOT / "start-mac.sh", checkout)
    missing = subprocess.run([launcher], capture_output=True, text=True)
    assert missing.returncode == 1 and "uv sync --locked" in missing.stderr
    command = checkout / ".venv/bin/saga-desktop"
    command.parent.mkdir(parents=True)
    command.write_text("#!/bin/sh\npwd\n")
    command.chmod(0o700)
    assert subprocess.check_output([launcher], text=True).strip() == str(checkout)
