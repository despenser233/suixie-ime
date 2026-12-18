import sys, json, os, ctypes, ctypes.wintypes
from pathlib import Path
import learning, preferences, completions
ROOT = Path(__file__).resolve().parent
try:
    _ptr = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local') / 'SuixieIME' / 'root.txt'
    _ptr.parent.mkdir(parents=True, exist_ok=True)
    _ptr.write_text(str(ROOT), encoding='utf8')
except OSError:
    pass
sys.path.insert(0,str(ROOT/'ui-runtime'))
# Anaconda also ships icuuc.dll, with versioned exports incompatible with Qt.
icu = ctypes.WinDLL(str(Path(os.environ['SystemRoot'])/'System32'/'icuuc.dll'))
from PySide6.QtCore import Qt, QProcess, QTimer, QLockFile, QProcessEnvironment
from PySide6.QtGui import QIcon, QPixmap, QImage, QPainter, QColor, QPen
from PySide6.QtWidgets import (QApplication,QWidget,QFrame,QLabel,QPushButton,QSlider,
    QVBoxLayout,QHBoxLayout,QSystemTrayIcon,QMenu,QCheckBox,QMessageBox,QInputDialog,QDialog,QPlainTextEdit,QFileDialog)
from candidate_bar import render

STYLE = """
QWidget { color:#202c30; font:14px 'Microsoft YaHei UI'; }
QWidget#main {background:#f4f6f6;}
QFrame#panel {background:white;border:1px solid #e0e6e6;border-radius:16px;}
QLabel#title {font-size:24px;font-weight:700;}
QLabel#head {font-size:17px;font-weight:600;}
QLabel#muted {color:#657479;font-size:13px;}
QLabel#value {color:#126e62;font-weight:600;}
QLabel#sample {background:#edf3f2;border-radius:11px;}
QLabel#key {background:#f3f5f6;border:1px solid #e4e8e9;border-radius:5px;padding:3px 9px;font-size:12px;}
QPushButton {border:0;padding:7px 12px;border-radius:8px;color:#56666a;}
QPushButton:hover {background:#e5ebeb;}
QPushButton#primary {background:#126f60;color:white;padding:10px 22px;font-weight:600;}
QPushButton#primary:hover {background:#095749;}
QPushButton:disabled {color:#99abab;}
QSlider {height:23px;background:transparent;}
QSlider::groove:horizontal {height:5px;border-radius:2px;background:#e5ebeb;}
QSlider::sub-page:horizontal {background:#218778;border-radius:2px;}
QSlider::handle:horizontal {background:white;border:3px solid #187869;width:12px;margin:-7px 0;border-radius:9px;}
QSlider:disabled::sub-page:horizontal {background:#c4cecc;}
QCheckBox {spacing:8px;}
QMenu {background:white;padding:5px;}
QMenu::item {padding:7px 20px;}
QMenu::item:selected {background:#e2f2ef;}
"""
class Slider(QSlider):
    def paintEvent(self,event):
        painter=QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        y=self.height()//2
        x=9+round((self.width()-18)*(self.value()-self.minimum())/(self.maximum()-self.minimum()))
        color=QColor('#187869' if self.isEnabled() else '#b7c4c2')
        painter.setPen(QPen(QColor('#e5ebeb'),5,Qt.SolidLine,Qt.RoundCap))
        painter.drawLine(9,y,self.width()-9,y)
        painter.setPen(QPen(color,5,Qt.SolidLine,Qt.RoundCap))
        painter.drawLine(9,y,x,y)
        painter.setPen(QPen(color,3))
        painter.setBrush(QColor('white'))
        painter.drawEllipse(x-7,y-7,14,14)
        painter.end()

def label(text,kind=''):
    obj=QLabel(text)
    obj.setObjectName(kind)
    return obj

def button(text,action,kind=''):
    obj=QPushButton(text)
    obj.setObjectName(kind)
    obj.clicked.connect(action)
    return obj

def row(layout,*items):
    line=QHBoxLayout()
    for item in items:
        if item is None: line.addStretch()
        else: line.addWidget(item)
    layout.addLayout(line)

def panel(parent,weight):
    frame=QFrame()
    frame.setObjectName('panel')
    layout=QVBoxLayout(frame)
    layout.setContentsMargins(24,20,24,20)
    layout.setSpacing(10)
    parent.addWidget(frame,weight)
    return layout

def icon():
    image=QPixmap(64,64)
    image.fill(Qt.transparent)
    p=QPainter(image)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor('#126f60'))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(0,0,64,64,16,16)
    p.setPen(QPen(QColor('white'),7,Qt.SolidLine,Qt.RoundCap))
    p.drawLine(18,44,43,19)
    p.drawLine(33,45,47,45)
    p.end()
    return QIcon(image)

from PySide6.QtWidgets import QStackedWidget,QScrollArea,QLayout,QComboBox,QAbstractButton,QButtonGroup,QLineEdit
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
QPushButton#tab {background:#fff;border:1px solid #d7e1e1;border-radius:7px;padding:5px 11px;color:#53666c;font-size:13px}
QPushButton#tab:hover {border-color:#479987;background:#f3fbf8}
QPushButton#tab:checked {background:#dcf2ea;border-color:#74b9a8;color:#096b58;font-weight:600}
QLineEdit#search {background:#fff;border:1px solid #d7e1e1;border-radius:7px;padding:5px 10px;color:#202c30;font-size:13px}
QLineEdit#search:focus {border-color:#479987}
QComboBox {min-width:147px;padding-right:18px}
QComboBox::drop-down {border:none;width:24px}
QComboBox QAbstractItemView {background:white;selection-background-color:#dff4eb;selection-color:#0d6154;padding:4px}
QFrame#rule {background:#edf1f0;max-height:1px}
QLabel#demo {background:#e9f3ef;border-radius:10px;padding:14px;color:#126f60;font-size:16px;}
QDialog {background:#f7f9f9}
QPlainTextEdit {background:#fff;border:1px solid #dce5e3;border-radius:9px;padding:9px}
QMenu {border:1px solid #dce7e4;border-radius:6px}
"""
class Choice(QComboBox):
    def paintEvent(self,event):
        super().paintEvent(event)
        painter=QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor('#46746b'),1.6,Qt.SolidLine,Qt.RoundCap))
        x,y=self.width()-16,self.height()//2
        painter.drawLine(x-4,y-2,x,y+2)
        painter.drawLine(x,y+2,x+4,y-2)
        painter.end()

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

class Window(QWidget):
    def __init__(self, demo=False):
        super().__init__()
        self.setWindowTitle('随写拼音 · 设置中心')
        self.setObjectName('main')

        self.setMinimumWidth(800)
        self.opts=preferences.read()
        self.closing=False
        self.demo=demo
        self.inbox=None
        self.auto_training=False
        self.cancelled=False
        self.auto_failed=False
        self.training_ids=set()
        self.trainer=QProcess(self)
        self.trainer.finished.connect(self.trained)
        self.trainer.errorOccurred.connect(lambda *_: self.saved.setText('训练进程异常，请检查环境'))
        self.proc=QProcess(self)
        self.proc.setWorkingDirectory(str(ROOT))
        self.proc.readyReadStandardOutput.connect(self.read_status)
        self.proc.finished.connect(self.finished)
        self.proc.errorOccurred.connect(lambda *_:self.update_state('error'))
        self.controls={}
        self.valueLabels={}
        self.saveTimer=QTimer(self)
        self.saveTimer.setSingleShot(True)
        self.saveTimer.timeout.connect(self.persist)
        self.state='off'
        self.resize(938,min(790,app.primaryScreen().availableGeometry().height()-55))
        self.setMinimumSize(840,650)
        layout=QHBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(0)
        aside=QFrame()
        aside.setObjectName('sidebar')
        aside.setFixedWidth(206)
        layout.addWidget(aside)
        side=QVBoxLayout(aside)
        side.setContentsMargins(16,28,16,20)
        side.setSpacing(7)
        logo=label('')
        logo.setPixmap(icon().pixmap(36,36))
        row(side,logo,label('随写拼音','head'),None)
        side.addSpacing(27)
        self.nav=[]
        self.group=QButtonGroup(self)
        self.pages=QStackedWidget()
        self.titles=['常规设置','AI 联想','外观设置','个性化学习']
        self.descriptions=['选择拼音方式，调整日常输入习惯。','上屏后由本地模型预测下一段文字。','调整系统候选窗和桌面浮窗的显示效果。','在本机管理样本、常用语和个人模型。']
        for i,title in enumerate(self.titles):
            b=button('       '+title,lambda checked=False,i=i:self.navigate(i),'nav')
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            self.group.addButton(b)
            glyph=QLabel(chr([0xe713,0xe945,0xe790,0xe77b][i]),b)
            glyph.setStyleSheet('font:17px "Segoe MDL2 Assets";color:#387069')
            glyph.move(16,13)
            glyph.setAttribute(Qt.WA_TransparentForMouseEvents)
            self.nav.append(b)
            side.addWidget(b)
        side.addStretch()
        side.addWidget(label('  本地推理引擎','caption'))
        self.engineLabel=label('  Qwen3.5  0.8B Base','section')
        side.addWidget(self.engineLabel)
        side.addSpacing(12)
        side.addWidget(button('收起到系统托盘',self.hide_tray,'outline'))
        side.addWidget(button('退出设置中心',self.quit_app))
        body=QVBoxLayout()
        body.setContentsMargins(30,26,30,16)
        body.setSpacing(12)
        layout.addLayout(body,1)
        self.heading=label('','heading')
        self.badge=label('','badge')
        row(body,self.heading,None,self.badge)
        self.desc=label('','muted')
        self.desc.setMinimumHeight(20)
        body.addWidget(self.desc)
        body.addSpacing(2)
        body.addWidget(self.pages,1)
        self.saved=label('更改自动保存','caption')
        row(body,self.saved,None,button('恢复默认',self.reset))
        def page():
            w=QWidget()
            scroll=QScrollArea()
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.setStyleSheet("QScrollArea, QScrollArea>QWidget>QWidget {background:transparent} QScrollBar:vertical {width:7px;background:transparent} QScrollBar::handle:vertical{background:#c7d8d5;border-radius:3px;min-height:30px} QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical{height:0px}")
            scroll.setWidget(w)
            self.pages.addWidget(scroll)
            v=QVBoxLayout(w)
            v.setSizeConstraint(QLayout.SetMinimumSize)
            v.setSpacing(12)
            v.setContentsMargins(0,0,0,0)
            return v
        def card(v,title):
            box=panel(v,0)
            box.setContentsMargins(20,14,20,15)
            box.setSpacing(8)
            box.addWidget(label(title,'head'))
            box.setSizeConstraint(QLayout.SetMinimumSize)
            return box
        def item(box,name,obj,tip=''):
            line=QFrame()
            line.setObjectName('rule')
            line.setFixedHeight(1)
            box.addWidget(line)
            r=QHBoxLayout()
            col=QVBoxLayout()
            col.setSpacing(3)
            col.setSizeConstraint(QLayout.SetMinimumSize)
            col.addWidget(label(name,'section'))
            if tip:
                tip_lbl=label(tip,'caption')
                tip_lbl.setWordWrap(True)
                col.addWidget(tip_lbl)
            r.addLayout(col,1)
            r.addWidget(obj)
            box.addLayout(r)
        def field(box,key,name,choices=None,tip='',unit=''):
            value=self.opts[key]
            if choices:
                obj=Choice()
                obj.setFixedHeight(34)
                obj.addItems(choices)
                obj.setCurrentIndex(value)
                obj.currentIndexChanged.connect(self.changed)
                item(box,name,obj,tip)
            elif unit:
                obj=Slider(Qt.Horizontal)
                lo,hi,_=preferences.LIMITS[key]
                obj.setRange(lo,hi)
                obj.setValue(value)
                obj.setFixedWidth(178)
                obj.valueChanged.connect(self.changed)
                holder=QWidget()
                h=QHBoxLayout(holder)
                h.setContentsMargins(0,0,0,0)
                h.addWidget(obj)
                x=label('','value')
                x.setFixedWidth(68)
                x.setAlignment(Qt.AlignRight|Qt.AlignVCenter)
                h.addWidget(x)
                self.valueLabels[key]=(x,unit)
                item(box,name,holder,tip)
            else:
                obj=Toggle()
                obj.setChecked(bool(value))
                obj.toggled.connect(self.changed)
                item(box,name,obj,tip)
            obj.setAccessibleName(name)
            self.controls[key]=obj
            return obj
        v=page()
        box=card(v,'输入方式')
        field(box,'mode','拼音方案',['仅全拼','全拼 + 简拼','全拼 + 简拼 + 混拼'])
        field(box,'accept','其他联想采纳键',['Tab','Tab 或空格'])
        self.example=label('','demo')
        self.example.setWordWrap(True)
        self.example.setMinimumHeight(50)
        box.addWidget(self.example)
        box=card(v,'常用快捷键')
        for name,key in [('切换系统输入法','Win  +  空格'),('拼音与 AI 候选直选','1 – 8'),('直接输入数字','Esc 后输入   /   小键盘'),('移动候选焦点','↑    ↓'),('取消候选','Esc')]:
            row(box,label(name),None,label(key,'key'))
        box=card(v,'桌面辅助')
        self.status=label('未运行','caption')
        self.toggle=button('启动浮窗',self.switch,'outline')
        row(box,self.status,None,self.toggle)
        box.addWidget(label('使用微软拼音时可开启。使用随写拼音时建议关闭，避免两组候选。','caption'))
        v.addStretch()
        v=page()
        box=card(v,'预测引擎')
        field(box,'ai','启用 AI 联想',tip='关闭后仍可正常使用拼音选词。')
        field(box,'model','模型版本',['0.8B Base · 标准版 (834 MB)','0.8B Base · 轻量 Q4 (547 MB)','2B Base · Q4_K_M (1.26 GB)'],'系统输入法下次预测时切换，首次加载可能稍有延迟。')
        field(box,'context','上下文长度',unit=' token')
        box=card(v,'候选内容')
        field(box,'count','候选词数量',unit=' 个')
        self.probability=field(box,'probability','显示预测概率')
        self.short=field(box,'short','短语预测',tip='高置信度时额外补全 1 步，生成 2 token 中文短语。')
        box=card(v,'桌面浮窗')
        self.idle=field(box,'idle','光标停稳后预测')
        field(box,'delay','停留时间',unit=' ms')
        v.addStretch()
        v=page()
        box=card(v,'系统候选窗')
        field(box,'layout','排列方向',['竖排','横排'])
        field(box,'font','候选字体',['微软雅黑','宋体','黑体'])
        field(box,'size','候选字号',unit=' px')
        self.imeSample=label('','demo')
        self.imeSample.setMinimumHeight(114)
        self.imeSample.setAlignment(Qt.AlignCenter)
        box.addWidget(self.imeSample)
        box=card(v,'桌面浮窗 · 样式预览')
        lower=QHBoxLayout()
        controls=QVBoxLayout()
        lower.addLayout(controls,1)
        self.sample=label('','sample')
        self.sample.setFixedSize(200,192)
        self.sample.setAlignment(Qt.AlignCenter)
        lower.addWidget(self.sample)
        box.addLayout(lower)
        field(controls,'theme','配色',['松绿','晴蓝','墨黑'])
        field(controls,'radius','圆角',unit=' px')
        field(controls,'opacity','透明度 · 不透明比例',unit='%')
        box.addWidget(label('系统候选窗由 PIME 绘制，配色、圆角和透明度仅用于桌面浮窗。','caption'))
        v.addStretch()
        v=page()
        box=card(v,'本地学习')
        self.collect=field(box,'learning','允许学习',tip='自动收录输入法确认的完整句子，新增满 1000 字后自动微调并启用个人 LoRA；关闭则停止收录并恢复基础模型。')
        self.progress=label('','value')
        self.manualTrainButton=button('立即训练 LoRA',self.manual_train,'outline')
        self.trainButton=button('样本与微调',self.learning_dialog,'primary')
        row(box,self.progress,None,self.manualTrainButton,self.trainButton)
        box.addWidget(label(f'新增样本满 {learning.THRESHOLD} 字时自动训练。请保持设置中心在托盘运行。','caption'))
        box=card(v,'词库导入')
        imp_tip=label('可导入微软拼音个人词库或自定义 UTF-8 词表，仅导入词库外新词到独立文件，不改动手工 custom_phrase.txt。','caption')
        imp_tip.setWordWrap(True)
        box.addWidget(imp_tip)
        row(box,None,button('查看词库',self.vocab_dialog,'outline'),button('导入微软拼音词库',self.import_ms_pinyin_dict,'outline'),button('导入 TXT 词表',self.import_txt_dict,'outline'),button('撤销导入',self.clear_imported_dict,'outline'))
        box=card(v,'隐私与存储')
        box.addWidget(label('训练样本以明文保存在本机。可在「样本与微调」查看或清除。','muted'))
        box.addWidget(label('模型文件保存在本机，未加密。','caption'))
        v.addStretch()
        self.tray=QSystemTrayIcon(self.windowIcon(),self)
        self.menu=QMenu(self)
        self.menu.addAction('打开随写拼音',self.restore)
        self.aiAction=self.menu.addAction('暂停 AI 联想',self.controls['ai'].toggle)
        self.trayToggle=self.menu.addAction('启动桌面浮窗',self.switch)
        self.menu.addSeparator()
        self.menu.addAction('个性化学习',lambda:(self.navigate(3),self.restore()))
        self.menu.addAction('退出设置中心',self.quit_app)
        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(lambda r:self.restore() if r in (QSystemTrayIcon.Trigger,QSystemTrayIcon.DoubleClick) else None)
        self.learningTimer=QTimer(self)
        self.learningTimer.timeout.connect(self.learn_tick)
        self.collect.toggled.connect(self.allow_learning)
        self.navigate(0)
        if not demo:
            self.allow_learning(self.collect.isChecked())
            self.tray.show()

    def navigate(self,i):
        self.nav[i].setChecked(True)
        self.pages.setCurrentIndex(i)
        self.heading.setText(self.titles[i])
        self.desc.setText(self.descriptions[i])
        self.refresh()

    def refresh(self):
        for k,obj in self.controls.items():
            self.opts[k]=obj.currentIndex() if isinstance(obj,QComboBox) else obj.value() if isinstance(obj,Slider) else int(obj.isChecked())
        self.opts['associations']=0
        self.opts['personal']=0
        self.opts['sentences']=self.opts['learning']
        self.opts['lora']=self.opts['learning']
        o=self.opts
        for k,(x,u) in self.valueLabels.items(): x.setText(str(o[k])+u)
        self.controls['delay'].setEnabled(bool(o['idle']))
        self.example.setText(['wo jue de','wo jue de   /   wjd','wo jue de   /   wjd   /   wojd'][o['mode']]+'     →     我觉得')
        self.badge.setText('  ●  AI 联想开启  ' if o['ai'] else '  仅拼音  ')
        self.engineLabel.setText(('  Qwen3.5  0.8B Base','  Qwen3.5  0.8B Q4','  Qwen3.5  2B Q4')[o['model']])
        self.aiAction.setText('暂停 AI 联想' if o['ai'] else '启用 AI 联想')
        self.tray.setToolTip('随写拼音 · '+self.badge.text().strip())
        if self.pages.currentIndex()==3:
            try: self.progress.setText(f'新增样本   {learning.pending()} / {learning.THRESHOLD} 字')
            except (OSError,ValueError): self.progress.setText('无法解密样本')
        if self.pages.currentIndex()!=2: return
        font=['Microsoft YaHei UI','SimSun','SimHei'][o['font']]
        self.imeSample.setStyleSheet(f'font:{o["size"]}px "{font}";padding:8px')
        self.imeSample.setMinimumHeight(60 if o['layout'] else 112)
        self.imeSample.setText(('      ' if o['layout'] else '\n').join(['1   我觉得','2   文具店','3   文件袋']))
        words=['可以试试','觉得','希望','想','认为','应该','需要','建议'][:o['count']]
        probs=[.236,.147,.093,.052,.028,.019,.014,.010][:o['count']] if o['probability'] else None
        img=render(words,0,round(96*o['size']/14),probs,o)
        pix=QPixmap.fromImage(QImage(img.tobytes(),img.width,img.height,QImage.Format_RGBA8888).copy())
        self.sample.setPixmap(pix.scaled(192,184,Qt.KeepAspectRatio,Qt.SmoothTransformation))

    def allow_learning(self,on):
        self.learningTimer.stop()
        self.document=None
        self.inbox=None
        if on and not self.demo:
            self.inbox=learning.Inbox()
            try:
                if learning.linked(): self.document=learning.SavedDocument()
            except (OSError,ValueError):
                self.saved.setText('关联文稿不可用，请重新选择')
            self.auto_failed=False
            self.learningTimer.start(3000)
        elif not on and self.auto_training and self.trainer.state()!=QProcess.NotRunning:
            self.cancelled=True
            self.trainer.kill()

    def manual_train(self):
        if self.trainer.state()!=QProcess.NotRunning: return
        if self.saveTimer.isActive(): self.persist()
        try:
            lines=learning.clean(learning.read())
        except (OSError,ValueError):
            QMessageBox.warning(self,'无法读取','无法读取本地训练样本。')
            return
        if len(lines)<8:
            QMessageBox.information(self,'样本不足','至少需要 8 条有效句子样本。')
            return
        self.begin_training(False)

    def _run_vocab_import(self,ih,extra_txt,source_label):
        import import_mspinyin
        try:
            preview=import_mspinyin.import_ms_pinyin(ih_path=ih,text_paths=extra_txt,seed_freq=False,dry_run=True)
        except (OSError,ValueError) as exc:
            QMessageBox.warning(self,'无法解析',f'读取{source_label}失败：{exc}')
            return
        if preview['oov_added']==0:
            QMessageBox.information(self,'无需导入',f"共扫描 {preview['extracted_total']} 条有效中文词条（词典内匹配 {preview['in_dict_total']} 条），没有需要新增的词库外词条。")
            return
        msg=(f"从{source_label}检测到 {preview['extracted_total']} 条有效中文词条：\n"
             f"· 将新增词库外个人词（人名/专名等）：{preview['oov_added']} 条\n"
             f"· 词典内匹配词（保持默认词频不预热）：{preview['in_dict_total']} 条\n\n"
             f"注意：导入词条将以 UTF-8 明文保存在本机独立文件 mspinyin_import.txt，\n"
             f"敏感词过滤无法覆盖所有隐私词条；可随时点「撤销导入」移除，不影响手工 custom_phrase.txt。\n"
             f"确定继续导入吗？")
        if QMessageBox.question(self,f'导入{source_label}',msg)!=QMessageBox.Yes:
            return
        try:
            res=import_mspinyin.import_ms_pinyin(ih_path=ih,text_paths=extra_txt,seed_freq=False,dry_run=False)
        except (OSError,ValueError) as exc:
            QMessageBox.warning(self,'导入失败',f'写入词库失败：{exc}')
            return
        QMessageBox.information(self,'导入完成',
            f"已导入 {res['oov_added']} 条词库外个人词。\n"
            f"保存路径：{res['import_phrase_path']}\n"
            f"（新词将在下次重启输入法后生效）")

    def import_ms_pinyin_dict(self):
        import import_mspinyin
        ih=import_mspinyin.default_ih_path()
        if ih is None:
            picked,_=QFileDialog.getOpenFileName(self,'选择微软拼音 ChsPinyinIH.dat','','微软拼音词库 (ChsPinyinIH.dat);;所有文件 (*)')
            if not picked: return
            ih=Path(picked)
        self._run_vocab_import(ih,[],'微软拼音词库')

    def import_txt_dict(self):
        picked,_=QFileDialog.getOpenFileName(self,'选择 UTF-8 词表文件','','文本词表 (*.txt);;所有文件 (*)')
        if not picked: return
        self._run_vocab_import(None,[picked],'TXT 词表')

    def clear_imported_dict(self):
        import import_mspinyin
        p=import_mspinyin.import_phrase_path()
        if not p.exists():
            QMessageBox.information(self,'无导入词库','当前没有已导入的 mspinyin_import.txt 文件。')
            return
        if QMessageBox.question(self,'撤销导入',f'确定删除导入词库 {p.name} 吗？\n手工维护的 custom_phrase.txt 不会被删除。')!=QMessageBox.Yes:
            return
        try:
            p.unlink(missing_ok=True)
        except OSError as exc:
            QMessageBox.warning(self,'删除失败',f'无法删除 {p.name}：{exc}')
            return
        QMessageBox.information(self,'已撤销导入',f'已删除 {p.name}（重启输入法后生效）。')

    def vocab_dialog(self):
        import import_mspinyin
        dlg=QDialog(self)
        dlg.setWindowTitle('随写 · 个人词库')
        dlg.resize(700,520)
        box=QVBoxLayout(dlg)
        box.addWidget(label('个人词库   ·   本机词条与习惯记忆总览','head'))
        box.addWidget(label('下方展示当前本机保存的各类个人词库与高频记忆，仅作只读查看与检索。'))
        box.addWidget(label('词库均以明文保存在本机；导入词库与手工短语互不覆盖。','muted'))
        path_label=label('','muted')
        state={'sections':[],'idx':0}
        def open_dir():
            if not state['sections']: return
            p=Path(state['sections'][state['idx']]['path']).parent
            p.mkdir(parents=True,exist_ok=True)
            os.startfile(str(p))
        row(box,path_label,None,button('打开所在目录',open_dir,'outline'))
        tabs_row=QHBoxLayout()
        tabs_row.setSpacing(6)
        group=QButtonGroup(dlg)
        group.setExclusive(True)
        tab_buttons=[]
        search=QLineEdit()
        search.setObjectName('search')
        search.setPlaceholderText('筛选词条…')
        search.setClearButtonEnabled(True)
        search.setMinimumWidth(160)
        area=QPlainTextEdit()
        area.setReadOnly(True)
        count_label=label('')
        def render_view():
            if not state['sections']: return
            sec=state['sections'][state['idx']]
            p=Path(sec['path'])
            path_label.setText(f"{sec['title']} · {p}")
            q=search.text().strip().lower()
            total_all=sum(s['count'] for s in state['sections'])
            if sec['error']:
                area.setPlainText(f"读取失败：{sec['error']}")
                count_label.setText(f"{sec['title']} 读取异常（全部词库共 {total_all} 条）")
                return
            lines=sec['lines']
            if q:
                matched=[ln for ln in lines if q in ln.lower()]
                area.setPlainText('\n'.join(matched) if matched else '（无匹配词条）')
                count_label.setText(f"匹配 {len(matched)} 条 · {sec['title']} {sec['count']} 条（全部词库共 {total_all} 条）")
            elif lines:
                area.setPlainText('\n'.join(lines))
                count_label.setText(f"{sec['title']} {sec['count']} 条（全部词库共 {total_all} 条）")
            else:
                area.setPlainText(f"当前暂无词条。\n\n说明：{sec['description']}")
                count_label.setText(f"{sec['title']} 0 条（全部词库共 {total_all} 条）")
        def select_tab(i):
            state['idx']=i
            tab_buttons[i].setChecked(True)
            render_view()
        def reload_data():
            state['sections']=import_mspinyin.collect_vocab_sections()
            for i,sec in enumerate(state['sections']):
                tab_buttons[i].setText(f"{sec['title']} ({sec['count']})")
            render_view()
        state['sections']=import_mspinyin.collect_vocab_sections()
        for i,sec in enumerate(state['sections']):
            btn=QPushButton(f"{sec['title']} ({sec['count']})")
            btn.setObjectName('tab')
            btn.setCheckable(True)
            btn.clicked.connect(lambda _=False,idx=i:select_tab(idx))
            group.addButton(btn,i)
            tabs_row.addWidget(btn)
            tab_buttons.append(btn)
        tabs_row.addStretch()
        tabs_row.addWidget(search)
        box.addLayout(tabs_row)
        box.addWidget(area)
        search.textChanged.connect(render_view)
        select_tab(0)
        row(box,count_label,None,button('刷新',reload_data,'outline'),button('关闭',dlg.accept,'primary'))
        dlg.exec()

    def begin_training(self,automatic):
        self.auto_training=automatic
        self.cancelled=False
        self.training_model=self.opts.get('model',0)
        self.training_ids=learning.fingerprints()
        tag='2B' if self.training_model==2 else '0.8B'
        self.saved.setText(f'正在本机训练 {tag} LoRA…')
        self.manualTrainButton.setEnabled(False)
        self.trainButton.setEnabled(False)
        self.trainer.start(str(ROOT/'qwen35-env'/'Scripts'/'python.exe'),['-X','utf8',str(ROOT/'train_personal.py'),'--gui','--model',str(self.training_model)])

    def learn_tick(self):
        if not self.inbox or self.trainer.state()!=QProcess.NotRunning or QApplication.activeModalWidget(): return
        try:
            self.inbox.poll()
            if self.document: self.document.poll()
            n=learning.pending()
            self.progress.setText(f'新增样本   {n} / {learning.THRESHOLD} 字')
            if self.auto_failed:
                self.saved.setText('自动训练暂停，请检查样本后重新开启学习')
            elif n>=learning.THRESHOLD and learning.variety()<8:
                self.saved.setText('至少需要 8 种不同词组或正文，继续收集中')
            elif n>=learning.THRESHOLD:
                self.begin_training(True)
            else:
                self.saved.setText(f'已保存   ·   自动学习开启   ·   新样本 {n} / {learning.THRESHOLD} 字')
        except (OSError,ValueError):
            self.saved.setText('无法读取关联文稿或学习数据')

    def learning_dialog(self):
        dlg=QDialog(self)
        dlg.setWindowTitle('随写 · 本地学习')
        dlg.resize(660,480)
        box=QVBoxLayout(dlg)
        box.addWidget(label('训练样本   ·   每行 5–160 个字符，保留最近 1000 条','head'))
        box.addWidget(label('下方是完整句子样本，个人 LoRA 仅使用这里的句子进行微调。样本以明文保存在本机。'))
        box.addWidget(label('自动过滤部分数字串、链接及重复行。每次从基础模型重新训练，替换个人 LoRA。','muted'))
        def open_inbox():
            learning.INBOX.mkdir(exist_ok=True)
            os.startfile(str(learning.INBOX))
        row(box,label('跨应用提交 · 开启后将成稿另存为 *.final.txt（UTF-8）','muted'),None,button('打开成稿目录',open_inbox))
        area=QPlainTextEdit()
        area.setPlaceholderText('粘贴你自己写的句子，或导入 UTF-8 文本文件。至少需要 8 条有效样本。')
        try: original=learning.read()
        except (OSError,ValueError):
            QMessageBox.warning(dlg,'无法解密','请用原 Windows 账户查看。不会覆盖现有样本。')
            return
        if learning.linked():
            linklabel=label('关联文稿 · '+Path(learning.linked()).name[:36],'muted')
            def unlink():
                learning.link(None)
                self.document=None
                linklabel.setText('已取消关联')
            row(box,linklabel,None,button('取消关联',unlink))
        area.setPlainText(original)
        box.addWidget(area)
        count=label('')
        def refresh():
            count.setText(f'有效样本 {len(learning.clean(area.toPlainText()))} 条')
        area.textChanged.connect(refresh)
        refresh()
        def load():
            name,_=QFileDialog.getOpenFileName(dlg,'选择自己的文本','','文本文件 (*.txt)')
            if name:
                try:
                    with open(name,encoding='utf-8-sig') as f: text=f.read(1000001)
                    if len(text)>1000000: raise ValueError()
                    area.appendPlainText(text)
                except (OSError,ValueError): QMessageBox.warning(dlg,'导入失败','请选择不超过一百万字符的 UTF-8 文本。')
        def store(train=False):
            lines=learning.clean(area.toPlainText())
            if train and len(lines)<8:
                QMessageBox.information(dlg,'样本不足','至少需要 8 条有效句子样本。')
                return
            if learning.read()!=original:
                QMessageBox.warning(dlg,'样本有更新','已有其他样本写入。请暂存你的修改并重新打开，避免覆盖。')
                return
            try: learning.save(area.toPlainText())
            except OSError:
                QMessageBox.warning(dlg,'保存失败','请检查样本文件权限。')
                return
            dlg.accept()
            if train:
                self.begin_training(False)
        def clear():
            if QMessageBox.question(dlg,'清除学习数据','清除学习样本、训练记录和个人 LoRA，并停止学习？外部提交的原始文件将保留。')==QMessageBox.Yes:
                self.collect.setChecked(False)
                self.persist()
                try:
                    learning.link(None)
                    learning.HISTORY.unlink(missing_ok=True)
                    learning.habits.FILE.unlink(missing_ok=True)
                    learning.habits.LEGACY_FILE.unlink(missing_ok=True)
                    learning.habits.CODE_FILE.unlink(missing_ok=True)
                    learning.habits.LEGACY_CODE_FILE.unlink(missing_ok=True)
                    learning.habits.personal_vocab.clear_all()
                    (learning.habits.FILE.parent/'shadow_stats.json').unlink(missing_ok=True)
                    (learning.habits.FILE.parent/'shadow_events.jsonl').unlink(missing_ok=True)
                    (learning.habits.FILE.parent/'ranker_weights.json').unlink(missing_ok=True)
                    (learning.habits.FILE.parent/'ranker_feat_cache.npz').unlink(missing_ok=True)
                    (learning.habits.FILE.parent/'user_words.json').unlink(missing_ok=True)
                    learning.en_dict.USER_DICT_FILE.unlink(missing_ok=True)
                    learning.completions.FILE.unlink(missing_ok=True)
                    learning.completions.CANDIDATES_FILE.unlink(missing_ok=True)
                    learning.associations.FILE.unlink(missing_ok=True)
                    learning.DATA.unlink(missing_ok=True)
                    learning.LEGACY_DATA.unlink(missing_ok=True)
                    p_ime=str(ROOT/'suixie-ime'/'python')
                    if p_ime not in sys.path: sys.path.insert(0,p_ime)
                    from input_methods.suixie import rime_engine
                    rime_engine.request_reset_userdb()
                    (rime_engine.default_user_dir()/'mspinyin_import.txt').unlink(missing_ok=True)
                    for m in (0,2):
                        p=learning.model_for(m)
                        p.with_suffix('.staged').unlink(missing_ok=True)
                        p.unlink(missing_ok=True)
                except OSError: QMessageBox.warning(dlg,'删除未完成','请检查文件是否被占用。')
                dlg.accept()
        row(box,count,None,button('导入文本',load),button('清除学习数据',clear))
        row(box,button('取消',dlg.reject),None,button('保存样本',lambda:store()),button('保存并微调',lambda:store(True)))
        dlg.exec()

    def trained(self,code,*_):
        self.manualTrainButton.setEnabled(True)
        self.trainButton.setEnabled(True)
        target=learning.model_for(getattr(self,'training_model',0))
        stage=target.with_suffix('.staged')
        if self.cancelled:
            stage.unlink(missing_ok=True)
            self.saved.setText('自动学习已暂停')
            return
        if code==0 and stage.exists():
            try:
                stage.replace(target)
                learning.remember(self.training_ids)
            except OSError:
                self.saved.setText('无法保存训练结果')
                self.auto_failed=True
                return
            tag='2B' if getattr(self,'training_model',0)==2 else '0.8B'
            self.saved.setText(f'{tag} LoRA 微调完成，下次预测自动加载')
        else:
            self.auto_failed=True
            self.saved.setText('训练失败，原模型未变')
            QMessageBox.warning(self,'微调失败','有效样本不足，请补充较长的句子。' if code==2 else '请检查显存和本地训练环境。')

    def changed(self,*_):
        self.refresh()
        self.saveTimer.start(200)

    def reset(self):
        for k,obj in self.controls.items():
            val=preferences.LIMITS[k][2]
            if isinstance(obj,Slider): obj.setValue(val)
            elif isinstance(obj,QComboBox): obj.setCurrentIndex(val)
            else: obj.setChecked(bool(val))
        self.changed()

    def persist(self):
        if self.demo: return
        if self.proc.state()==QProcess.Running: self.proc.write(('settings '+json.dumps(self.opts)+'\n').encode())
        try:
            preferences.save(self.opts)
            self.saved.setText('设置已保存')
        except OSError:
            self.saved.setText('设置保存失败，请检查目录权限')

    def update_state(self,state):
        self.state=state
        text,action={'ready':('●  桌面浮窗运行中','暂停浮窗'),'paused':('桌面浮窗已暂停','恢复浮窗'),
                     'loading':('正在加载模型…','加载中'),'error':('服务未启动','重新启动')}[state]
        self.status.setText(text)
        self.refresh()
        for obj in (self.toggle,self.trayToggle):
            obj.setText(action)
            obj.setEnabled(state!='loading')

    def start(self):
        self.update_state('loading')
        env=QProcessEnvironment.systemEnvironment()
        env.insert('SUIXIE_GUI_PID',str(os.getpid()))
        self.proc.setProcessEnvironment(env)
        self.proc.start(str(Path(sys.executable).with_name('python.exe')),
                        ['-X','utf8','-u',str(ROOT/'desktop_predict.py'),'--gui'])

    def read_status(self):
        while self.proc.canReadLine():
            s=bytes(self.proc.readLine()).decode('utf8','replace')
            if s.startswith('学习提示：'):
                self.saved.setText(s.strip())
                self.tray.showMessage('随写',s.strip(),QSystemTrayIcon.Information,1800)
            if '模型已就绪' in s or '已恢复' in s: self.update_state('ready')
            if '已暂停' in s: self.update_state('paused')
            if '个人模型加载失败' in s: self.saved.setText('个人模型加载失败，已恢复基础模型')
            if '运行失败' in s: self.saved.setText(s.strip()[:44])

    def switch(self):
        if self.state in ('off','error'): self.start()
        else: self.proc.write(b'toggle\n')

    def restore(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def nativeEvent(self,eventType,message):
        if eventType==b'windows_generic_MSG':
            msg=ctypes.wintypes.MSG.from_address(int(message))
            if msg.message==0x042A:
                QTimer.singleShot(0,self.restore)
                return True,0
        return super().nativeEvent(eventType,message)

    def hide_tray(self):
        if QSystemTrayIcon.isSystemTrayAvailable(): self.hide()
        else: self.showMinimized()

    def closeEvent(self,event):
        event.ignore()
        self.hide_tray()

    def finished(self,code,*_):
        if self.closing: app.quit()
        elif code==0:
            self.state='off'
            self.status.setText('未运行')
            self.trayToggle.setText('启动桌面浮窗')
            self.toggle.setText('启动浮窗')
        else:
            self.update_state('error')
            self.restore()

    def quit_app(self):
        self.closing=True
        if self.saveTimer.isActive(): self.persist()
        if self.proc.state()==QProcess.NotRunning: app.quit()
        else:
            self.proc.write(b'quit\n')
            QTimer.singleShot(5000,self.proc.kill)

app=QApplication(sys.argv)
app.setStyle('Fusion')
app.setQuitOnLastWindowClosed(False)
app.setWindowIcon(icon())
app.setStyleSheet(STYLE)
demo='--preview' in sys.argv
lock=QLockFile(str(ROOT/'suixie.lock'))
if not demo and not lock.tryLock(0):
    import ctypes
    u=ctypes.windll.user32
    h=u.FindWindowW(None,'随写拼音 · 设置中心')
    if h:
        u.PostMessageW(h,0x042A,0,0)
    else: QMessageBox.information(None,'随写','随写正在启动，请稍候。')
    sys.exit()
window=Window(demo)
if '--tray' not in sys.argv: window.show()
if demo:
    def previews():
        for i in range(4):
            window.navigate(i)
            app.processEvents()
            window.grab().save(str(ROOT/('settings-preview.png' if not i else f'settings-{i}.png')))
        app.quit()
    QTimer.singleShot(180,previews)
sys.exit(app.exec())

