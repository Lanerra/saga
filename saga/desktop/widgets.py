"""Shared controls and presentation for the desktop."""

import sqlite3
from collections.abc import Callable
from html import escape

import httpx
from neo4j.exceptions import DriverError, Neo4jError
from pydantic import ValidationError
from PySide6.QtCore import Qt
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


def problem(error: Exception) -> str:
    if isinstance(error, ValidationError):
        issue = error.errors(include_input=False, include_url=False)[0]
        location = " › ".join(
            str(k + 1) if isinstance(k, int) else str(k).replace("_", " ") for k in issue["loc"]
        )
        message = issue["msg"].removeprefix("Value error, ")
        return f"{location} — {message}" if location else message
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        if status in (400, 422) and error.request.url.path.endswith("/chat/completions"):
            return (
                f"Writer rejected the request (HTTP {status}). Check JSON Schema support "
                "and try a smaller output limit in Advanced generation settings."
            )
        return f"Model service returned HTTP {status}. Check the address, key and model."
    if isinstance(error, httpx.TimeoutException):
        return "The model service timed out. Check the server and your connection."
    if isinstance(error, TimeoutError):
        return "The request timed out. Check the server. For a slow writer, set Timeout to 0 in Settings."
    if isinstance(error, httpx.HTTPError):
        return "Could not reach the model service. Check the server address and try again."
    if isinstance(error, (DriverError, Neo4jError)):
        return "Could not open the story graph. Check the database, credentials and service."
    if isinstance(error, BlockingIOError):
        return "This book is busy. Close other SAGA sessions and try again."
    if isinstance(error, (ValueError, OSError, sqlite3.Error)):
        return str(error)
    return f"Operation stopped ({type(error).__name__}). Reopen the book to resume."


class BookTitle(QLabel):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("heading")
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setMinimumWidth(0)

    def display(self, title: str) -> None:
        self.setAccessibleName(title)
        self.setToolTip(f"<qt>{escape(title)}</qt>")
        self.fit()

    def fit(self) -> None:
        self.setText(
            self.fontMetrics().elidedText(
                self.accessibleName(), Qt.TextElideMode.ElideRight, self.width()
            )
        )

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.fit()


def label(text: str, role: str = "") -> QLabel:
    view = QLabel()
    view.setTextFormat(Qt.TextFormat.PlainText)
    view.setText(text)
    view.setObjectName(role)
    view.setWordWrap(True)
    return view


def button(text: str, slot: Callable[[], object], role: str = "") -> QPushButton:
    control = QPushButton(text)
    control.setObjectName(role)
    control.setCursor(Qt.CursorShape.PointingHandCursor)
    control.setAutoDefault(False)
    control.clicked.connect(slot)
    return control


def row(*controls: QWidget | None) -> QHBoxLayout:
    layout = QHBoxLayout()
    layout.setSpacing(10)
    for control in controls:
        if control is None:
            layout.addStretch()
        else:
            layout.addWidget(control)
    return layout


def panel(margin: int = 0, spacing: int = 14) -> tuple[QWidget, QVBoxLayout]:
    view = QWidget()
    layout = QVBoxLayout(view)
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(spacing)
    return view, layout


def scroll(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(widget)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return area


def form() -> QFormLayout:
    layout = QFormLayout()
    layout.setHorizontalSpacing(16)
    layout.setVerticalSpacing(12)
    layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    return layout


def choice(items: list[str], editable: bool = False) -> QComboBox:
    combo = QComboBox()
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(6)
    combo.setEditable(editable)
    combo.addItems(items)
    return combo


def number(low: int, high: int, value: int) -> QSpinBox:
    count = QSpinBox()
    count.setRange(low, high)
    count.setValue(value)
    return count


def area(height: int, placeholder: str = "") -> QPlainTextEdit:
    text = QPlainTextEdit()
    text.setFixedHeight(height)
    text.setPlaceholderText(placeholder)
    text.setTabChangesFocus(True)
    return text
