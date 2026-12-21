"""One authenticated, loopback-only Neo4j process for the active book."""

import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable, SessionExpired

from ..content import replace_private
from .profiles import Profile, Shelf

NEO4J_VERSION = (2026, 10, 2)


def _neo4j_version(lib: Path) -> tuple[int, ...] | None:
    versions = [
        tuple(int(part) for part in found.groups())
        for jar in lib.glob("neo4j-*.jar")
        if (found := re.fullmatch(r"neo4j-(\d+)\.(\d+)\.(\d+)\.jar", jar.name)) and jar.is_file()
    ]
    return versions[0] if len(versions) == 1 else None


def _homebrew(prefixes: tuple[Path, ...]) -> tuple[Path, Path]:
    for prefix in prefixes:
        neo4j = prefix / "opt/neo4j/libexec"
        java = prefix / "opt/openjdk@21/libexec/openjdk.jdk/Contents/Home"
        if not (neo4j.is_dir() and (java / "bin/java").is_file()):
            continue
        version = _neo4j_version(neo4j / "lib")
        if not version or not NEO4J_VERSION <= version < (2026, 12, 0):
            raise ValueError(
                "Private storage requires Homebrew Neo4j 2026.10.2 through 2026.11.x. "
                "Restore a compatible installation before reopening this book."
            )
        return neo4j.resolve(), java.resolve()
    raise FileNotFoundError(
        "Run brew install neo4j openjdk@21 for private storage or choose an external database."
    )


def programs(runtime: Path) -> tuple[Path, Path]:
    neo4j = runtime / "neo4j/usr/share/neo4j"
    java = runtime / "java"
    if not runtime.exists():
        if sys.platform == "darwin":
            return _homebrew((Path("/opt/homebrew"), Path("/usr/local")))
        neo4j = Path("/usr/share/neo4j")
        if command := shutil.which("java"):
            java = Path(command).resolve().parent.parent
    if not ((neo4j / "lib/neo4j-2026.10.2.jar").is_file() and (java / "bin/java").is_file()):
        raise FileNotFoundError(
            "Managed storage needs Neo4j Community 2026.10.2 and Java. Run the standard SAGA installer or choose an external database."
        )
    return neo4j, java


class ManagedGraph:
    def __init__(self, shelf: Shelf, runtime: Path | None = None) -> None:
        self.root = shelf.data / "graphs"
        self.runtime = runtime or Path(sys.prefix).resolve().parent / "runtime"
        self.process: subprocess.Popen[bytes] | None = None
        self.active: str | None = None

    def close(self) -> None:
        process = self.process
        if process and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=60)
        self.process = None
        self.active = None

    def release(self, profile: Profile) -> Path | None:
        """Stop this book's own database and locate its files, refusing one in use elsewhere."""
        if not profile.managed:
            return None
        if self.active == profile.managed:
            self.close()
        port = urlsplit(profile.services.neo4j_uri or "").port
        with socket.socket() as probe:
            probe.settimeout(2)
            if port and probe.connect_ex(("127.0.0.1", port)) == 0:
                raise OSError(
                    f"The local graph port {port} is busy. Close the other instance and try again."
                )
        return self.root / profile.managed

    def open(self, profile: Profile, *, create: bool) -> None:
        if self.active == profile.managed and self.process and self.process.poll() is None:
            return
        self.close()
        if not profile.managed:
            return
        store = self.root / profile.managed
        if store.resolve() != store:
            raise ValueError("Use a private storage directory without symbolic links.")
        settings = profile.services
        uri = settings.neo4j_uri
        port = urlsplit(uri or "").port
        if not port or uri != f"bolt://127.0.0.1:{port}" or not settings.neo4j_password:
            raise ValueError("Invalid local graph settings.")
        if not create and not (store / "data/databases/neo4j").is_dir():
            raise FileNotFoundError("Missing story graph. Please restore its data directory.")
        with socket.socket() as listener:
            try:
                listener.bind(("127.0.0.1", port))
            except OSError as error:
                raise OSError(
                    f"The local graph port {port} is busy. Close the other instance and try again."
                ) from error
        neo4j, java = programs(self.runtime)
        conf = store / "conf"
        store.mkdir(parents=True, exist_ok=True, mode=0o700)
        conf.mkdir(exist_ok=True, mode=0o700)
        configuration = f"""server.directories.lib={neo4j}/lib
server.memory.heap.initial_size=256m
server.memory.heap.max_size=512m
server.memory.pagecache.size=128m
server.jvm.additional=-XX:ActiveProcessorCount=2
server.default_listen_address=127.0.0.1
server.bolt.enabled=true
server.bolt.listen_address=127.0.0.1:{port}
server.bolt.advertised_address=127.0.0.1:{port}
server.http.enabled=false
server.https.enabled=false
server.fleet_discovery.enabled=false
dbms.security.auth_enabled=true
dbms.usage_report.enabled=false
"""
        replace_private(conf / "neo4j.conf", configuration.encode())
        env = dict(
            PATH="/usr/bin:/bin",
            LANG="C.UTF-8",
            HOME=str(store),
            JAVA_HOME=str(java),
            NEO4J_HOME=str(store),
            NEO4J_CONF=str(conf),
        )
        log = store / "console.log"
        password = settings.neo4j_password.get_secret_value()
        with log.open("ab") as output:
            if (
                create
                and not (store / "data/dbms/auth.ini").exists()
                and not (store / "data/databases").exists()
            ):
                with tempfile.NamedTemporaryFile(dir=conf) as credentials:
                    credentials.write(password.encode())
                    credentials.flush()
                    result = subprocess.run(
                        [
                            neo4j / "bin/neo4j-admin",
                            "dbms",
                            "set-initial-password",
                            "@" + credentials.name,
                        ],
                        cwd=store,
                        env=env,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        timeout=45,
                    )
                if result.returncode:
                    raise OSError(f"Could not initialize the story database. See {log}")
            self.process = subprocess.Popen(
                [neo4j / "bin/neo4j", "console"],
                cwd=store,
                env=env,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        try:
            deadline = time.monotonic() + 75
            while self.process.poll() is None and time.monotonic() < deadline:
                try:
                    with GraphDatabase.driver(
                        uri,
                        auth=("neo4j", password),
                        connection_timeout=2,
                        max_transaction_retry_time=1,
                    ) as driver:
                        driver.verify_connectivity()
                    self.active = profile.managed
                    return
                except (ServiceUnavailable, SessionExpired):
                    time.sleep(0.35)
            raise OSError(f"The story database did not start. See {log}")
        finally:
            if self.active is None:
                self.close()
