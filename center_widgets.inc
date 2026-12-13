from PySide6.QtWidgets import QStackedWidget,QComboBox,QAbstractButton,QButtonGroup
from PySide6.QtGui import QFont
STYLE+="""
QWidget#main {background:#f6f8f9}
QFrame#sidebar {background:#fff;border-right:1px solid #e4eaea;}
QFrame#panel {border-radius:14px;border:1px solid #e3e9e9}
QLabel#heading {font-size:25px;font-weight:700;color:#152e32}
QLabel#caption {color:#62777c;font-size:12px}
QLabel#badge {background:#ddf2ea;color:#126c58;border-radius:10px;padding:4px 10px;font-size:12px}
QLabel#section {font-size:14px;font-weight:600;color:#193639}
QPushButton#nav {text-align:left;padding:12px 18px;border-radius:10px;font-size:15px;color:#53666c}
QPushButton#nav:hover {background:#f3f7f6}
QPushButton#nav:checked {background:#dcf2ea;color:#096b58;font-weight:600}
QPushButton#outline,QComboBox {background:#fff;border:1px solid #d7e1e1;border-radius:7px;padding:6px 12px;color:#254446}
QPushButton#outline:hover,QComboBox:hover {border-color:#479987;background:#f3fbf8}
QComboBox {min-width:147px;padding-right:18px}
QComboBox::drop-down {border:none;width:24px}
QComboBox QAbstractItemView {background:white;selection-background-color:#dff4eb;selection-color:#0d6154;padding:4px}
QFrame#rule {background:#edf1f0;max-height:1px}
QLabel#demo {background:#e9f3ef;border-radius:10px;padding:14px;color:#126f60;font-size:16px;}
QDialog {background:#f7f9f9}
QPlainTextEdit {background:#fff;border:1px solid #dce5e3;border-radius:9px;padding:9px}
QMenu {border:1px solid #dce7e4;border-radius:6px}
"""
class Toggle(QAbstractButton):
    def __init__(self):
        super().__init__()
        self.setCheckable(True)
        self.setFixedSize(42,24)
        self.setCursor(Qt.PointingHandCursor)
    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor('#12816b' if self.isChecked() else '#c6d1d3') if self.isEnabled() else QColor('#e1e6e7'))
        p.drawRoundedRect(1,1,40,22,11,11)
        p.setBrush(QColor('#ffffff'))
        p.drawEllipse(22 if self.isChecked() else 4,4,16,16)
        if self.hasFocus():
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor('#125c53'),1))
            p.drawRoundedRect(0,0,41,23,11,11)
        p.end()
    def hitButton(self,pos): return self.rect().contains(pos)
