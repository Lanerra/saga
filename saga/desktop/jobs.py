"""Run a single checkpointed operation away from the Qt event loop."""

import asyncio
import threading
from collections.abc import Awaitable, Callable
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal, Slot

from .widgets import problem

type Progress = Callable[[str], None]
type Operation[T] = Callable[[Progress], Awaitable[T]]


class Worker(QThread):
    progress = Signal(str)

    def __init__(self, operation: Operation[object]) -> None:
        super().__init__()
        self.operation = operation
        self.result: object = None
        self.error: Exception | None = None
        self.task: asyncio.Task[object] | None = None
        self.guard = threading.Lock()

    async def perform(self) -> object:
        with self.guard:
            if self.isInterruptionRequested():
                raise asyncio.CancelledError()
            self.task = asyncio.current_task()
        try:
            return await self.operation(self.progress.emit)
        finally:
            with self.guard:
                self.task = None

    def run(self) -> None:
        try:
            self.result = asyncio.run(self.perform())
        except asyncio.CancelledError:
            self.error = ValueError(
                "Stopped. Reopen the book to continue from the last saved step."
            )
        except Exception as error:
            self.error = error

    def cancel(self) -> None:
        with self.guard:
            if self.isInterruptionRequested():
                return
            self.requestInterruption()
            if self.task:
                self.task.get_loop().call_soon_threadsafe(self.task.cancel)


class Activity(QObject):
    progress = Signal(str)
    changed = Signal(bool)
    failed = Signal(str)

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self.worker: Worker | None = None
        self.success: Callable[[Any], None] | None = None

    @property
    def busy(self) -> bool:
        return self.worker is not None

    def start[T](self, operation: Operation[T], success: Callable[[T], None]) -> None:
        if self.busy:
            raise ValueError("Wait for the current operation to finish.")
        self.success = success
        self.worker = Worker(operation)
        self.worker.progress.connect(self.progress)
        self.worker.finished.connect(self.complete)
        self.changed.emit(True)
        self.worker.start()

    @Slot()
    def cancel(self) -> None:
        if self.worker:
            self.worker.cancel()

    @Slot()
    def complete(self) -> None:
        worker = self.worker
        success = self.success
        assert worker and success
        worker.wait()
        worker.deleteLater()
        self.worker = None
        self.success = None
        self.changed.emit(False)
        if worker.error:
            self.failed.emit(problem(worker.error))
            return
        try:
            success(worker.result)
        except (ValueError, OSError) as error:
            self.failed.emit(problem(error))
