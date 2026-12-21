"""Application colors and type."""

import sys
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPalette
from PySide6.QtWidgets import QApplication, QLabel

SERIF = "Georgia" if sys.platform == "darwin" else "Liberation Serif"
ICON = Path(__file__).with_name("saga.svg")


def illustration(view: QLabel, width: int) -> None:
    view.setAlignment(Qt.AlignmentFlag.AlignCenter)
    view.setPixmap(
        QIcon(str(ICON.with_name("coast.svg"))).pixmap(QSize(width, round(width * 0.91)))
    )


def apply_theme(app: QApplication, dark: bool) -> None:
    app.setStyle("Fusion")
    app.setWindowIcon(QIcon(str(ICON)))
    app.setFont(QFont("Helvetica Neue" if sys.platform == "darwin" else "Lato", 11))
    paper, base, ink, muted, line, surface, accent, warning = (
        ("#1a2626", "#202f2f", "#f7f2e7", "#b1c0bc", "#3a504f", "#293c3b", "#9ed8bb", "#ffa986")
        if dark
        else (
            "#f7f6f1",
            "#fffefa",
            "#1c3634",
            "#576967",
            "#d8dfd8",
            "#ebefea",
            "#176556",
            "#9f4227",
        )
    )
    palette = app.palette()
    for name, color in (
        ("Window", paper),
        ("WindowText", ink),
        ("Text", ink),
        ("Button", base),
        ("ButtonText", ink),
        ("Base", base),
        ("PlaceholderText", muted),
        ("Highlight", "#266d61"),
        ("Link", accent),
        ("HighlightedText", "#ffffff"),
        ("ToolTipBase", base),
        ("ToolTipText", ink),
        ("AlternateBase", surface),
    ):
        palette.setColor(QPalette.ColorRole[name], QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(f"""
    QMainWindow,QDialog,QStackedWidget,QScrollArea,QScrollArea>QWidget>QWidget {{ background:{paper}; }}
    QWidget {{ font-size:15px; color:{ink}; }}
    QScrollArea, QTextBrowser, QListWidget {{ border:none; }}
    QLabel {{ background:transparent; }}
    QLabel#heading {{ font-family:"{SERIF}"; font-size:31px; font-weight:600; }}
    QLabel#subheading {{ font-size:17px; font-weight:650; }}
    QLabel#muted,QLabel#message {{ color:{muted}; font-size:14px; }}
    QLabel#error {{ color:{warning}; }}
    QLabel#tag {{ color:{accent}; font-size:12px; font-weight:700; letter-spacing:1px; }}
    QWidget#sidebar {{ background:#163532; }}
    #sidebar QLabel {{ color:#f9f5e7; }}
    #sidebar QLabel#wordmark {{font-family:"{SERIF}"; font-size:29px; font-weight:600; letter-spacing:3px;}}
    #sidebar QLabel#kicker {{ color:#e9c28b; font-size:12px; font-weight:700; letter-spacing:1px; }}
    #sidebar QLabel#aside {{ color:#d5e5da; font-size:16px; }}
    #sidebar QPushButton {{ color:#e0ede5; border:none; background:transparent; text-align:left; padding:9px 12px; }}
    #sidebar QPushButton:hover {{ background:#28504b; }}
    #sidebar QPushButton#new {{ background:#edcf96; color:#18332e; text-align:center; font-weight:700; }}
    #sidebar QPushButton#new:hover {{ background:#f6ddaf; }}
    #sidebar QListWidget {{ background:transparent; outline:none; color:#e0ede5; }}
    #sidebar QListWidget::item {{ padding:10px; border-radius:7px; margin:1px 0; }}
    #sidebar QListWidget::item:selected {{ background:#315955;color:#fffdf3; }}
    #sidebar QListWidget::item:hover {{ background:#274945; }}
    QLineEdit,QPlainTextEdit,QComboBox,QAbstractSpinBox,QTableWidget {{
        border:1px solid {line}; background:{base}; border-radius:6px; padding:7px 9px; selection-background-color:#266d61; }}
    QComboBox QLineEdit,QAbstractSpinBox QLineEdit {{ background:transparent; padding:0; border:none; }}
    QComboBox QAbstractItemView {{ background:{base}; color:{ink}; selection-background-color:#266d61; selection-color:white; }}
    QLineEdit:focus,QPlainTextEdit:focus,QComboBox:focus,QAbstractSpinBox:focus {{ border-color:{accent}; }}
    QComboBox QLineEdit:focus,QAbstractSpinBox QLineEdit:focus {{border:none;}}
    QCheckBox {{ spacing:9px; }}
    QCheckBox::indicator {{ width:16px; height:16px; }}
    QPushButton {{ padding:8px 15px; border-radius:7px; border:1px solid {line}; background:{base}; font-weight:600; }}
    QPushButton:hover {{ background:{surface}; border-color:{accent}; }}
    QPushButton:focus {{ border-color:{accent}; }}
    QPushButton#primary {{ background:#1b6657; color:white; border-color:#1b6657; }}
    QPushButton#primary:hover {{ background:#124d43; }}
    QPushButton:disabled,QPushButton#primary:disabled {{ background:{surface}; border-color:{line}; color:{muted}; }}
    QPushButton:checked {{ color:{accent}; border-color:{accent}; background:{surface}; }}
    QTabWidget::pane {{ border:0; border-top:1px solid {line}; }}
    QTabBar::tab {{ color:{muted}; background:transparent; padding:10px 9px; border-bottom:2px solid transparent; }}
    QTabBar::tab:selected {{color:{accent};border-bottom:2px solid {accent};font-weight:700;}}
    QTabBar::tab:disabled {{color:{"#778e88" if dark else "#939e99"};}}
    QTabBar::tab:hover {{color:{ink};}}
    QTextBrowser {{ background:{base}; border:1px solid {line};border-radius:10px;padding:10px; }}
    QProgressBar {{ border:0; background:{line}; max-height:3px; }}
    QProgressBar::chunk {{background:{accent};}}
    QScrollBar:vertical {{width:10px;background:transparent;}}
    QScrollBar::handle:vertical {{background:{line};border-radius:5px;min-height:32px;}}
    QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {{height:0;}}
    """)
