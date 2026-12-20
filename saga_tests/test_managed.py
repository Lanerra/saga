import socket
from pathlib import Path

import pytest
from neo4j import GraphDatabase

from saga.config.settings import Services
from saga.desktop.profiles import Shelf


def test_occupied_port_never_touches_an_existing_listener(tmp_path: Path) -> None:
    from saga.desktop.managed import ManagedGraph

    shelf = Shelf(tmp_path / "data", tmp_path / "conf")
    profile = shelf.bind(shelf.new_path(), Services(model="writer"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", int(str(profile.services.neo4j_uri).split(":")[-1])))
        listener.listen()
        with pytest.raises(OSError, match="port"):
            ManagedGraph(shelf).open(profile, create=True)
        listener.setblocking(False)
        with pytest.raises(BlockingIOError):
            listener.accept()
    assert not (shelf.data / "graphs").exists()


def test_missing_graph_fails_closed_on_resume(tmp_path: Path) -> None:
    from saga.desktop.managed import ManagedGraph

    shelf = Shelf(tmp_path / "data", tmp_path / "conf")
    profile = shelf.bind(shelf.new_path(), Services(model="writer"))
    with pytest.raises(FileNotFoundError, match="restore"):
        ManagedGraph(shelf).open(profile, create=False)
    assert not (shelf.data / "graphs").exists()


def test_managed_database_switch_restart_and_persistence(
    tmp_path: Path, pytestconfig: pytest.Config
) -> None:
    from saga.desktop.managed import ManagedGraph
    from saga.desktop.profiles import Profile

    runtime: Path | None = pytestconfig.getoption("--managed-runtime")
    if not runtime:
        pytest.skip("Needs --managed-runtime for private Neo4j stores")
    shelf = Shelf(tmp_path / "data path", tmp_path / "config")
    server = ManagedGraph(shelf, runtime)
    first = shelf.bind(shelf.new_path(), Services(model="writer"))
    second = shelf.bind(shelf.new_path(), Services(model="writer"))

    def count(profile: Profile, create: bool, add: bool = False) -> int:
        server.open(profile, create=create)
        connection = profile.services
        assert connection.neo4j_uri
        with GraphDatabase.driver(
            connection.neo4j_uri, auth=("neo4j", connection.neo4j_password.get_secret_value())
        ) as driver:
            if add:
                driver.execute_query("CREATE (:Example)", database_="neo4j")
            value: int = driver.execute_query(
                "MATCH (n:Example) RETURN count(n)", database_="neo4j"
            ).records[0][0]
            return value

    try:
        assert count(first, True, True) == 1
        assert count(first, False) == 1
        assert count(second, True) == 0
        assert count(first, False) == 1
    finally:
        server.close()
    for profile in [first, second]:
        assert profile.managed
        store = shelf.data / "graphs" / profile.managed
        assert (store / "data/databases/neo4j").is_dir()
        assert (
            "server.fleet_discovery.enabled=false"
            in (store / "conf/neo4j.conf").read_text().splitlines()
        )
        assert "broadcasts have been enabled" not in (store / "console.log").read_text()
        assert (
            profile.services.neo4j_password.get_secret_value()
            not in (store / "console.log").read_text()
        )
        with socket.socket() as probe:
            assert (
                probe.connect_ex(("127.0.0.1", int(str(profile.services.neo4j_uri).split(":")[-1])))
                != 0
            )
