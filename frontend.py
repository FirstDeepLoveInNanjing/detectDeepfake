import sys
import os
import re
import subprocess
import shutil
from pathlib import Path
from typing import Optional, Tuple, List, Dict

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QProgressBar, QGroupBox,
    QFrame, QTextEdit, QMessageBox, QSizePolicy, QSpacerItem,
    QScrollArea, QSplitter
)
from PySide6.QtCore import (
    Qt, QThread, Signal, QUrl, QSize, QTimer, QPropertyAnimation,
    QEasingCurve, QPoint, QMimeData
)
from PySide6.QtGui import (
    QFont, QColor, QPalette, QDragEnterEvent, QDropEvent, QPainter,
    QLinearGradient, QPen, QBrush, QDesktopServices, QPixmap, QImage
)


# ============================================================================
# 全局配置
# ============================================================================

# 窗口配置
WINDOW_TITLE = "人脸伪造检测系统"
WINDOW_WIDTH = 1100
WINDOW_HEIGHT = 800

# 颜色配置（深色科技风格）
COLOR_BACKGROUND = "#1E1E2E"
COLOR_CARD_BG = "#2A2A3E"
COLOR_CARD_BORDER = "#3A3A5E"
COLOR_PRIMARY = "#00D2FF"
COLOR_SECONDARY = "#7B68EE"
COLOR_SUCCESS = "#00FF88"
COLOR_WARNING = "#FFD700"
COLOR_ERROR = "#FF4757"
COLOR_TEXT_PRIMARY = "#FFFFFF"
COLOR_TEXT_SECONDARY = "#AAAAAA"

# 支持的视频格式
SUPPORTED_FORMATS = "*.mp4 *.avi *.mov *.mkv *.gif *.webm *.flv *.wmv *.mpg *.mpeg"

# 最大文件大小 (500 MB)
MAX_FILE_SIZE = 500 * 1024 * 1024

# 结果图缓存目录
RESULT_CACHE_DIR = Path(__file__).resolve().parent / "cache" / "result_images"


# ============================================================================
# 工作线程
# ============================================================================

class DetectWorker(QThread):
    """检测工作线程"""
    
    # 信号定义
    output_received = Signal(str)  # 接收到输出行
    progress_updated = Signal(str)  # 进度更新
    finished_signal = Signal(str)  # 检测完成（完整输出）
    error_occurred = Signal(str)   # 发生错误
    
    def __init__(self, video_path: str, script_dir: str):
        super().__init__()
        self.video_path = video_path
        self.script_dir = script_dir
        self._cancelled = False
        self._process = None
    
    def run(self):
        """执行检测"""
        try:
            # 构建命令
            # run_detect_path = os.path.join(self.script_dir, "run_detect.py")
            # cmd = [sys.executable, run_detect_path, self.video_path]
            cmd = [sys.executable, __file__, "--worker", self.video_path]
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"

            self.progress_updated.emit("正在启动检测进程...")

            # 启动子进程 - 使用字节模式自行处理编码，避免乱码
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,  # 行缓冲
                cwd=self.script_dir,
                env=env
            )

            # 读取输出 - 尝试多种编码
            full_output = []

            while True:
                if self._cancelled:
                    self._process.terminate()
                    self.error_occurred.emit("检测已取消")
                    return

                line_bytes = self._process.stdout.readline()
                if not line_bytes and self._process.poll() is not None:
                    break

                if line_bytes:
                    # 尝试多种编码
                    line = None
                    for encoding in ['utf-8', 'gbk', 'gb2312', 'gb18030', 'latin-1']:
                        try:
                            line = line_bytes.decode(encoding)
                            break
                        except (UnicodeDecodeError, AttributeError):
                            continue

                    if line is None:
                        line = line_bytes.decode('utf-8', errors='replace')

                    line = line.rstrip()
                    full_output.append(line)
                    self.output_received.emit(line)

                    # 解析进度
                    if "提取帧" in line or "检测人脸" in line or "推理身份" in line:
                        self.progress_updated.emit(line)
                    elif "加载" in line:
                        self.progress_updated.emit(line)
            
            # 等待进程结束
            return_code = self._process.wait()
            output_text = "\n".join(full_output)
            
            if return_code == 0:
                self.finished_signal.emit(output_text)
            else:
                self.error_occurred.emit(f"检测进程异常退出 (代码: {return_code})\n{output_text}")
                
        except Exception as e:
            self.error_occurred.emit(f"检测执行错误: {str(e)}")
    
    def cancel(self):
        """取消检测"""
        self._cancelled = True
        if self._process:
            self._process.terminate()


class CleanupWorker(QThread):
    """临时文件清理线程"""
    
    def run(self):
        """清理临时目录"""
        temp_dirs = ["./tmp_frames/", "./tmp_faces_raw/", "./tmp_faces/"]
        for d in temp_dirs:
            try:
                if os.path.exists(d):
                    shutil.rmtree(d)
            except Exception:
                pass


# ============================================================================
# 自定义控件
# ============================================================================

class DropArea(QFrame):
    """支持拖拽的文件选择区域"""
    
    file_selected = Signal(str)  # 文件选择信号
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setFixedHeight(150)
        self._setup_ui()
        self._apply_style()
    
    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # 图标和文字
        self.icon_label = QLabel("📁")
        self.icon_label.setAlignment(Qt.AlignCenter)
        self.icon_label.setStyleSheet("font-size: 48px;")
        
        self.text_label = QLabel("点击选择视频文件\n或拖拽视频文件至此区域")
        self.text_label.setAlignment(Qt.AlignCenter)
        self.text_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 14px;")
        
        self.format_label = QLabel("支持格式: MP4, AVI, MOV, MKV, GIF, WEBM 等 (最大 500MB)")
        self.format_label.setAlignment(Qt.AlignCenter)
        self.format_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 11px;")
        
        layout.addStretch()
        layout.addWidget(self.icon_label)
        layout.addWidget(self.text_label)
        layout.addWidget(self.format_label)
        layout.addStretch()
    
    def _apply_style(self):
        """应用样式"""
        self.setStyleSheet(f"""
            DropArea {{
                background-color: {COLOR_CARD_BG};
                border: 2px dashed {COLOR_CARD_BORDER};
                border-radius: 15px;
            }}
            DropArea:hover {{
                border-color: {COLOR_PRIMARY};
                background-color: #2F2F45;
            }}
        """)
        self.setCursor(Qt.PointingHandCursor)
    
    def mousePressEvent(self, event):
        """鼠标点击事件 - 打开文件选择对话框"""
        if event.button() == Qt.LeftButton:
            self._open_file_dialog()
    
    def _open_file_dialog(self):
        """打开文件选择对话框"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频文件",
            "",
            f"视频文件 ({SUPPORTED_FORMATS});;所有文件 (*.*)"
        )
        if file_path:
            self.file_selected.emit(file_path)
    
    def dragEnterEvent(self, event: QDragEnterEvent):
        """拖拽进入事件"""
        if event.mimeData().hasUrls():
            # 检查文件类型
            urls = event.mimeData().urls()
            if urls:
                file_path = urls[0].toLocalFile()
                ext = os.path.splitext(file_path)[1].lower()
                supported_exts = ['.mp4', '.avi', '.mov', '.mkv', '.gif', '.webm', '.flv', '.wmv', '.mpg', '.mpeg']
                if ext in supported_exts:
                    event.acceptProposedAction()
                    self.setStyleSheet(f"""
                        DropArea {{
                            background-color: #3F3F55;
                            border: 2px dashed {COLOR_PRIMARY};
                            border-radius: 15px;
                        }}
                    """)
                else:
                    event.ignore()
            else:
                event.ignore()
        else:
            event.ignore()
    
    def dragLeaveEvent(self, event):
        """拖拽离开事件"""
        self._apply_style()
    
    def dropEvent(self, event: QDropEvent):
        """拖拽放下事件"""
        self._apply_style()
        urls = event.mimeData().urls()
        if urls:
            file_path = urls[0].toLocalFile()
            self.file_selected.emit(file_path)


class FileInfoCard(QFrame):
    """文件信息卡片"""
    
    clear_clicked = Signal()  # 清除按钮点击信号
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
        self._apply_style()
        self.hide()
    
    def _setup_ui(self):
        """设置UI"""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(15, 10, 15, 10)
        
        # 文件图标
        self.icon_label = QLabel("🎬")
        self.icon_label.setStyleSheet("font-size: 32px;")
        
        # 文件信息
        info_layout = QVBoxLayout()
        self.name_label = QLabel()
        self.name_label.setStyleSheet(f"color: {COLOR_TEXT_PRIMARY}; font-size: 14px; font-weight: bold;")
        self.name_label.setWordWrap(True)
        
        self.size_label = QLabel()
        self.size_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 12px;")
        
        info_layout.addWidget(self.name_label)
        info_layout.addWidget(self.size_label)
        
        # 清除按钮
        self.clear_button = QPushButton("✕")
        self.clear_button.setFixedSize(30, 30)
        self.clear_button.clicked.connect(self.clear_clicked)
        self.clear_button.setStyleSheet(f"""
            QPushButton {{
                background-color: transparent;
                color: {COLOR_TEXT_SECONDARY};
                border: none;
                font-size: 16px;
                border-radius: 15px;
            }}
            QPushButton:hover {{
                background-color: {COLOR_ERROR};
                color: white;
            }}
        """)
        
        layout.addWidget(self.icon_label)
        layout.addLayout(info_layout, 1)
        layout.addWidget(self.clear_button)
    
    def _apply_style(self):
        """应用样式"""
        self.setStyleSheet(f"""
            FileInfoCard {{
                background-color: {COLOR_CARD_BG};
                border: 1px solid {COLOR_CARD_BORDER};
                border-radius: 10px;
            }}
        """)
    
    def set_file_info(self, name: str, size_mb: float):
        """设置文件信息"""
        self.name_label.setText(f"📄 {name}")
        self.size_label.setText(f"大小: {size_mb:.2f} MB")
        self.show()
    
    def clear(self):
        """清除信息"""
        self.hide()


class ResultCard(QFrame):
    """检测结果卡片"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
        self._apply_style()

    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 15, 20, 15)
        layout.setSpacing(10)

        # 标题
        self.title_label = QLabel("📊 检测结果")
        self.title_label.setStyleSheet(f"color: {COLOR_PRIMARY}; font-size: 16px; font-weight: bold;")

        # 统计信息
        self.stats_label = QLabel()
        self.stats_label.setStyleSheet(f"color: {COLOR_TEXT_PRIMARY}; font-size: 14px;")

        # 结论
        self.conclusion_label = QLabel()
        self.conclusion_label.setStyleSheet("font-size: 18px; font-weight: bold; padding: 10px; border-radius: 8px;")
        self.conclusion_label.setWordWrap(True)
        self.conclusion_label.setAlignment(Qt.AlignCenter)

        # 身份详情区域
        self.identity_frame = QFrame()
        self.identity_layout = QVBoxLayout(self.identity_frame)
        self.identity_layout.setContentsMargins(0, 0, 0, 0)
        self.identity_layout.setSpacing(5)

        # 初始占位符 - 无结果时显示
        self.placeholder_label = QLabel("等待检测...\n请先选择视频文件进行分析")
        self.placeholder_label.setAlignment(Qt.AlignCenter)
        self.placeholder_label.setStyleSheet(f"""
            color: {COLOR_TEXT_SECONDARY};
            font-size: 14px;
            padding: 20px;
            border: 2px dashed {COLOR_CARD_BORDER};
            border-radius: 8px;
        """)

        layout.addWidget(self.title_label)
        layout.addWidget(self.stats_label)
        layout.addWidget(self.conclusion_label)
        layout.addWidget(self.identity_frame)
        layout.addWidget(self.placeholder_label)

        # 初始状态隐藏结果内容，显示占位符
        self.stats_label.hide()
        self.conclusion_label.hide()
        self.identity_frame.hide()

    def _apply_style(self):
        """应用样式"""
        self.setStyleSheet(f"""
            ResultCard {{
                background-color: {COLOR_CARD_BG};
                border: 1px solid {COLOR_CARD_BORDER};
                border-radius: 12px;
            }}
        """)

    def set_result(self, total_ids: int, real_ids: int, fake_ids: int,
                   conclusion: str, identities: List[Dict], is_warning: bool = False):
        """设置检测结果"""
        # 显示结果内容，隐藏占位符
        self.stats_label.show()
        self.conclusion_label.show()
        self.identity_frame.show()
        self.placeholder_label.hide()

        # 统计信息
        self.stats_label.setText(f"检测到身份数: {total_ids}  |  真实: {real_ids}  |  伪造: {fake_ids}")

        # 结论样式
        if "伪造" in conclusion and "未发现" not in conclusion and "不明显" not in conclusion:
            bg_color = f"background-color: rgba(255, 71, 87, 0.2); color: {COLOR_ERROR};"
        elif "未发现" in conclusion or "均为真实" in conclusion:
            bg_color = f"background-color: rgba(0, 255, 136, 0.2); color: {COLOR_SUCCESS};"
        else:
            bg_color = f"background-color: rgba(255, 215, 0, 0.2); color: {COLOR_WARNING};"

        self.conclusion_label.setStyleSheet(f"font-size: 18px; font-weight: bold; padding: 10px; border-radius: 8px; {bg_color}")
        self.conclusion_label.setText(f"{'⚠️ ' if is_warning else ''}{conclusion}")

        # 身份详情
        # 清除旧的
        while self.identity_layout.count():
            item = self.identity_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        for identity in identities:
            id_label = QLabel()
            status = "🔴 伪造" if identity['is_fake'] else "🟢 真实"
            color = COLOR_ERROR if identity['is_fake'] else COLOR_SUCCESS
            id_label.setText(f"身份 {identity['id']:03d}: {status}  (伪造概率: {identity['probability']:.2%})")
            id_label.setStyleSheet(f"color: {color}; font-size: 13px; padding: 5px;")
            self.identity_layout.addWidget(id_label)

    def clear(self):
        """清除结果"""
        self.stats_label.hide()
        self.conclusion_label.hide()
        self.identity_frame.hide()
        self.placeholder_label.show()


class ImagePreviewCard(QFrame):
    """图片预览卡片"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image_path = None
        self._setup_ui()
        self._apply_style()

    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(10)

        # 标题和按钮
        header_layout = QHBoxLayout()
        self.title_label = QLabel("🖼️ 检测结果图")
        self.title_label.setStyleSheet(f"color: {COLOR_PRIMARY}; font-size: 14px; font-weight: bold;")

        self.open_button = QPushButton("打开原图")
        self.open_button.setFixedHeight(28)
        self.open_button.clicked.connect(self._open_image)
        self.open_button.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLOR_SECONDARY};
                color: white;
                border: none;
                border-radius: 5px;
                padding: 0 15px;
                font-size: 12px;
            }}
            QPushButton:hover {{
                background-color: {COLOR_PRIMARY};
            }}
        """)

        header_layout.addWidget(self.title_label)
        header_layout.addStretch()
        header_layout.addWidget(self.open_button)

        # 图片预览容器
        self.image_container = QFrame()
        self.image_container.setMinimumHeight(150)
        self.image_container.setMaximumHeight(400)
        self.image_container.setStyleSheet(f"""
            background-color: #1A1A2E;
            border-radius: 8px;
            border: 1px solid {COLOR_CARD_BORDER};
        """)

        container_layout = QVBoxLayout(self.image_container)
        container_layout.setContentsMargins(10, 10, 10, 10)

        # 图片标签
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setScaledContents(False)

        # 占位符
        self.placeholder_label = QLabel("暂无检测结果图")
        self.placeholder_label.setAlignment(Qt.AlignCenter)
        self.placeholder_label.setStyleSheet(f"""
            color: {COLOR_TEXT_SECONDARY};
            font-size: 13px;
        """)

        container_layout.addWidget(self.image_label)
        container_layout.addWidget(self.placeholder_label)

        layout.addLayout(header_layout)
        layout.addWidget(self.image_container, 1)  # stretch factor 1

        # 初始状态
        self.image_label.hide()
        self.placeholder_label.show()

    def _apply_style(self):
        """应用样式"""
        self.setStyleSheet(f"""
            ImagePreviewCard {{
                background-color: {COLOR_CARD_BG};
                border: 1px solid {COLOR_CARD_BORDER};
                border-radius: 12px;
            }}
        """)

    def set_image(self, image_path: str):
        """设置图片"""
        self._image_path = image_path
        if os.path.exists(image_path):
            pixmap = QPixmap(image_path)
            if not pixmap.isNull():
                # 获取容器尺寸
                container_width = self.image_container.width() - 20
                container_height = self.image_container.height() - 20

                # 计算缩放比例，让图片自适应容器
                pixmap_width = pixmap.width()
                pixmap_height = pixmap.height()

                # 计算宽高比
                if pixmap_width > 0 and pixmap_height > 0:
                    ratio = min(container_width / pixmap_width, container_height / pixmap_height)
                    new_width = int(pixmap_width * ratio)
                    new_height = int(pixmap_height * ratio)

                    scaled_pixmap = pixmap.scaled(
                        new_width,
                        new_height,
                        Qt.KeepAspectRatio,
                        Qt.SmoothTransformation
                    )
                    self.image_label.setPixmap(scaled_pixmap)
                    self.image_label.show()
                    self.placeholder_label.hide()

    def _open_image(self):
        """打开原图"""
        if self._image_path and os.path.exists(self._image_path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._image_path))
        else:
            QMessageBox.information(self, "图片不存在", "结果图片已被清理或不存在，请重新运行检测。")

    def clear(self):
        """清除图片"""
        self._image_path = None
        self.image_label.clear()
        self.image_label.hide()
        self.placeholder_label.show()

    def resizeEvent(self, event):
        """窗口大小改变时重新加载图片"""
        super().resizeEvent(event)
        if self._image_path and os.path.exists(self._image_path):
            self.set_image(self._image_path)


# ============================================================================
# 主窗口
# ============================================================================

class MainWindow(QMainWindow):
    """主窗口"""
    
    def __init__(self):
        super().__init__()
        self._video_path = None
        self._worker = None
        self._output_buffer = []
        self._result_image_path = None
        
        self._setup_window()
        self._setup_ui()
        self._start_cleanup()
    
    def _setup_window(self):
        """设置窗口"""
        self.setWindowTitle(WINDOW_TITLE)
        self.setMinimumSize(WINDOW_WIDTH, WINDOW_HEIGHT)
        self.resize(WINDOW_WIDTH, WINDOW_HEIGHT)
        
        # 设置深色主题
        self.setStyleSheet(f"""
            QMainWindow {{
                background-color: {COLOR_BACKGROUND};
            }}
            QLabel {{
                color: {COLOR_TEXT_PRIMARY};
            }}
            QGroupBox {{
                color: {COLOR_PRIMARY};
                border: 1px solid {COLOR_CARD_BORDER};
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }}
        """)
    
    def _setup_ui(self):
        """设置UI"""
        # 中央控件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(30, 20, 30, 20)
        main_layout.setSpacing(15)
        
        # 标题
        title_label = QLabel("🔍 人脸伪造检测系统")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet(f"""
            font-size: 28px;
            font-weight: bold;
            color: {COLOR_PRIMARY};
            padding: 10px;
        """)
        
        # 文件选择区域
        self.drop_area = DropArea()
        self.drop_area.file_selected.connect(self._on_file_selected)
        
        # 文件信息卡片
        self.file_info_card = FileInfoCard()
        self.file_info_card.clear_clicked.connect(self._clear_file)
        
        # 检测按钮
        self.detect_button = QPushButton("🚀 开始检测")
        self.detect_button.setFixedHeight(50)
        self.detect_button.setEnabled(False)
        self.detect_button.clicked.connect(self._start_detection)
        self.detect_button.setStyleSheet(f"""
            QPushButton {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {COLOR_PRIMARY}, stop:1 {COLOR_SECONDARY});
                color: white;
                border: none;
                border-radius: 10px;
                font-size: 16px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:1 {COLOR_PRIMARY}, stop:0 {COLOR_SECONDARY});
            }}
            QPushButton:disabled {{
                background: #555555;
                color: #888888;
            }}
        """)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setRange(0, 0)  # 繁忙模式
        self.progress_bar.hide()
        self.progress_bar.setStyleSheet(f"""
            QProgressBar {{
                border: none;
                border-radius: 4px;
                background-color: {COLOR_CARD_BG};
            }}
            QProgressBar::chunk {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {COLOR_PRIMARY}, stop:1 {COLOR_SECONDARY});
                border-radius: 4px;
            }}
        """)
        
        # 状态标签
        self.status_label = QLabel("就绪 - 请选择视频文件")
        self.status_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 12px;")
        
        # 结果区域（使用滚动区域）
        results_scroll = QScrollArea()
        results_scroll.setWidgetResizable(True)
        results_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        results_scroll.setStyleSheet(f"""
            QScrollArea {{
                border: none;
                background-color: transparent;
            }}
            QScrollBar:vertical {{
                background-color: {COLOR_CARD_BG};
                width: 8px;
                border-radius: 4px;
            }}
            QScrollBar::handle:vertical {{
                background-color: {COLOR_CARD_BORDER};
                border-radius: 4px;
            }}
        """)
        
        results_widget = QWidget()
        results_widget.setStyleSheet(f"background-color: {COLOR_BACKGROUND};")
        results_layout = QVBoxLayout(results_widget)
        results_layout.setContentsMargins(0, 10, 0, 10)
        results_layout.setSpacing(15)

        # 检测结果卡片
        self.result_card = ResultCard()

        # 图片预览卡片
        self.image_card = ImagePreviewCard()

        results_layout.addWidget(self.result_card)
        results_layout.addWidget(self.image_card)
        results_layout.addStretch()

        results_scroll.setWidget(results_widget)
        results_scroll.setMinimumHeight(200)
        results_scroll.setMaximumHeight(600)
        
        # 日志区域
        log_group = QGroupBox("📋 检测日志")
        log_layout = QVBoxLayout(log_group)
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(150)
        self.log_text.setStyleSheet(f"""
            QTextEdit {{
                background-color: #1A1A2E;
                border: 1px solid {COLOR_CARD_BORDER};
                border-radius: 8px;
                color: {COLOR_TEXT_SECONDARY};
                font-family: Consolas, Monaco, monospace;
                font-size: 11px;
                padding: 8px;
            }}
        """)
        
        log_layout.addWidget(self.log_text)
        
        # 免责声明
        disclaimer_label = QLabel("⚠️ AI 检测结果仅供参考，可能存在误判，重要判断请结合人工复核。")
        disclaimer_label.setAlignment(Qt.AlignCenter)
        disclaimer_label.setStyleSheet(f"""
            color: {COLOR_TEXT_SECONDARY};
            font-size: 11px;
            padding: 10px;
        """)
        
        # 组装布局
        main_layout.addWidget(title_label)
        main_layout.addWidget(self.drop_area)
        main_layout.addWidget(self.file_info_card)
        main_layout.addWidget(self.detect_button)
        main_layout.addWidget(self.progress_bar)
        main_layout.addWidget(self.status_label)
        main_layout.addWidget(results_scroll, 1)
        main_layout.addWidget(log_group)
        main_layout.addWidget(disclaimer_label)
    
    def _on_file_selected(self, file_path: str):
        """文件选择回调"""
        # 检查文件是否存在
        if not os.path.exists(file_path):
            QMessageBox.warning(self, "文件错误", "所选文件不存在")
            return
        
        # 检查文件大小
        file_size = os.path.getsize(file_path)
        if file_size > MAX_FILE_SIZE:
            size_mb = file_size / (1024 * 1024)
            QMessageBox.warning(
                self, 
                "文件过大", 
                f"文件大小 ({size_mb:.2f} MB) 超过限制 (500 MB)"
            )
            return
        
        # 保存文件路径
        self._video_path = file_path
        size_mb = file_size / (1024 * 1024)
        file_name = os.path.basename(file_path)
        
        # 更新UI
        self.file_info_card.set_file_info(file_name, size_mb)
        self.drop_area.hide()
        self.detect_button.setEnabled(True)
        self.status_label.setText(f"已选择: {file_name}")
        
        # 清除之前的结果
        self.result_card.clear()
        self.image_card.clear()
        self.log_text.clear()
    
    def _clear_file(self):
        """清除选择的文件"""
        self._video_path = None
        self._result_image_path = None
        self.file_info_card.clear()
        self.drop_area.show()
        self.detect_button.setEnabled(False)
        self.status_label.setText("就绪 - 请选择视频文件")
        self.result_card.clear()
        self.image_card.clear()
        self.log_text.clear()
    
    def _start_detection(self):
        """开始检测"""
        if not self._video_path:
            return
        
        # 更新UI状态
        self.detect_button.setEnabled(False)
        self.detect_button.setText("⏳ 检测中...")
        self.progress_bar.show()
        self.status_label.setText("正在检测...")
        self.log_text.clear()
        self.result_card.clear()
        self.image_card.clear()
        self._output_buffer = []
        
        # 创建工作线程
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self._worker = DetectWorker(self._video_path, script_dir)
        self._worker.output_received.connect(self._on_output_received)
        self._worker.progress_updated.connect(self._on_progress_updated)
        self._worker.finished_signal.connect(self._on_detection_finished)
        self._worker.error_occurred.connect(self._on_detection_error)
        self._worker.start()
    
    def _on_output_received(self, line: str):
        """接收到输出"""
        self._output_buffer.append(line)
        self.log_text.append(line)
        # 滚动到底部
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
    
    def _on_progress_updated(self, message: str):
        """进度更新"""
        self.status_label.setText(message)
    
    def _on_detection_finished(self, output: str):
        """检测完成"""
        self.progress_bar.hide()
        self.detect_button.setEnabled(True)
        self.detect_button.setText("🚀 开始检测")
        self.status_label.setText("检测完成")
        
        # 解析结果
        self._parse_and_display_results(output)
    
    def _parse_and_display_results(self, output: str):
        """解析并显示结果"""
        lines = output.split('\n')
        
        # 解析身份统计
        total_ids = real_ids = fake_ids = 0
        identities = []
        conclusion = "检测完成，但无法解析结果"
        is_warning = False
        
        # 正则表达式模式
        stats_pattern = re.compile(r'检测到身份数:\s*(\d+)\s+真实:\s*(\d+)\s+伪造:\s*(\d+)')
        identity_pattern = re.compile(r'身份\s*(\d+):\s*(FAKE|REAL)\s*\(概率:\s*([0-9.]+)\)')
        conclusion_pattern = re.compile(r'检测结论:\s*(.+)')
        
        for line in lines:
            # 解析统计信息
            stats_match = stats_pattern.search(line)
            if stats_match:
                total_ids = int(stats_match.group(1))
                real_ids = int(stats_match.group(2))
                fake_ids = int(stats_match.group(3))
            
            # 解析身份详情
            identity_match = identity_pattern.search(line)
            if identity_match:
                identities.append({
                    'id': int(identity_match.group(1)),
                    'is_fake': identity_match.group(2) == 'FAKE',
                    'probability': float(identity_match.group(3))
                })
            
            # 解析结论
            conclusion_match = conclusion_pattern.search(line)
            if conclusion_match:
                conclusion = conclusion_match.group(1).strip()
            
            # 检测警告模式
            if "低阈值" in line or "低置信度" in line or "⚠️" in line:
                is_warning = True
        
        # 检测无人脸情况
        if "无明显可伪造主体" in output or "No detectable face" in output:
            conclusion = "未检测到任何人脸，无法进行伪造分析"
            is_warning = True
        
        # 显示结果
        if total_ids > 0 or "未检测到" in conclusion:
            self.result_card.set_result(total_ids, real_ids, fake_ids, conclusion, identities, is_warning)
        
        # 查找结果图片
        self._find_and_display_result_image()
    
    def _find_and_display_result_image(self):
        """查找并显示结果图片"""
        if not self._video_path:
            return
        
        # 获取视频名（不含扩展名）
        video_name = os.path.splitext(os.path.basename(self._video_path))[0]

        possible_paths = [
            RESULT_CACHE_DIR / f"detection_result_{video_name}.jpg",
            RESULT_CACHE_DIR / f"detection_result_{video_name}_no_face.jpg",
            Path(__file__).resolve().parent / f"detection_result_{video_name}.jpg",
            Path(__file__).resolve().parent / f"detection_result_{video_name}_no_face.jpg",
        ]

        for path in possible_paths:
            if path.exists():
                full_path = str(path.resolve())
                self._result_image_path = full_path
                self.image_card.set_image(full_path)
                return
    
    def _on_detection_error(self, error: str):
        """检测错误"""
        self.progress_bar.hide()
        self.detect_button.setEnabled(True)
        self.detect_button.setText("🚀 开始检测")
        self.status_label.setText("检测失败")
        
        QMessageBox.critical(self, "检测错误", error)
    
    def _start_cleanup(self):
        """启动临时文件清理"""
        self._cleanup_worker = CleanupWorker()
        self._cleanup_worker.start()
    
    def closeEvent(self, event):
        """窗口关闭事件"""
        # 取消正在进行的检测
        if self._worker and self._worker.isRunning():
            reply = QMessageBox.question(
                self,
                "确认退出",
                "检测正在进行中，确定要退出吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
            
            self._worker.cancel()
            self._worker.wait(3000)
        
        # 清理临时文件
        self._start_cleanup()
        
        event.accept()


# ============================================================================
# 程序入口
# ============================================================================

def main():
    """主函数"""

    import sys
    import argparse

    # 解析命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', help='以工作模式运行，执行视频检测')
    args, unknown = parser.parse_known_args()

    if args.worker:
        # 工作模式：执行检测，不启动 GUI
        video_path = args.worker
        # 导入检测模块（假设检测逻辑在 detect.py 中）
        try:
            # 确保能够导入同目录下的 detect.py
            import detect
            # 调用检测函数（需要 detect.py 中封装一个 run_detection 函数）
            # 如果你的 detect.py 是直接运行的脚本，可以用 subprocess 但避免递归
            # 更好的方式：将检测逻辑封装成函数
            detect.run_detection(video_path,"latest_checkpoint.pth", "xception.pth")
        except Exception as e:
            print(f"检测失败: {e}")
            sys.exit(1)
        sys.exit(0)
    # 创建应用程序
    app = QApplication(sys.argv)
    
    # 设置应用程序字体
    font = QFont()
    if sys.platform == "win32":
        font.setFamily("Microsoft YaHei")
    elif sys.platform == "darwin":
        font.setFamily("PingFang SC")
    else:
        font.setFamily("Noto Sans CJK SC")
    font.setPointSize(10)
    app.setFont(font)
    
    # 创建并显示主窗口
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
