"""Launch the optional native application without loading Qt in CLI commands."""

import os
import signal
import sys
from importlib.util import find_spec


def has_display() -> bool:
    """X11 and Wayland announce a session in the environment. macOS does not, so leave it to Qt."""
    return sys.platform == "darwin" or any(
        os.environ.get(key) for key in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")
    )


def main() -> None:
    if find_spec("PySide6") is None:
        raise SystemExit("Install the SAGA desktop package or run uv sync --extra desktop first.")
    if not has_display():
        raise SystemExit(
            "SAGA desktop needs a graphical session. Use saga --help for CLI commands."
        )

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    from ..content import ContentManager
    from .jobs import Activity
    from .profiles import Shelf
    from .window import Window

    app = QApplication(["saga-desktop"])
    if app.primaryScreen() is None:
        raise SystemExit(
            "SAGA desktop needs a graphical session. Start it from a signed-in desktop "
            "or use saga --help for CLI commands."
        )
    app.setApplicationName("SAGA")
    app.setDesktopFileName("io.github.Lanerra.SAGA")
    shelf = Shelf.local()
    shelf.data.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with ContentManager(shelf.data).lock():
            window = Window(shelf)
            window.show()
            if not (shelf.config / "settings.json").exists():
                QTimer.singleShot(0, window.setup)
            timer = QTimer()
            timer.timeout.connect(lambda: None)
            timer.start(300)
            signal.signal(signal.SIGTERM, lambda *_: app.quit())
            signal.signal(signal.SIGHUP, lambda *_: app.quit())
            signal.signal(signal.SIGINT, lambda *_: app.quit())
            try:
                app.exec()
            finally:
                for activity in window.findChildren(Activity):
                    if activity.worker:
                        activity.cancel()
                        activity.worker.wait()
                window.server.close()
    except BlockingIOError:
        QMessageBox.information(None, "SAGA", "SAGA is already open or updating.")
