#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import traceback
import csv

from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QObject
from PyQt5.QtGui import QFont, QPixmap, QKeyEvent, QColor
from PyQt5.QtWidgets import (
    QApplication, QWidget, QHBoxLayout, QVBoxLayout, QLineEdit, QPushButton,
    QLabel, QListWidget, QListWidgetItem, QSplitter, QFrame, QScrollArea,
    QSizePolicy, QGraphicsDropShadowEffect, QTextEdit, QMessageBox, QFileDialog
)

# 本地模块（名称需与 ChatResponse.py 导出的名称一致）
from ChatResponse import (
    OpenAIStreamWorker,
    fetch_vector_block,
    vectors_to_params,
    build_final_prompt,
    HAS_OPENAI_CLIENT,
)
# TandemNetwork 模块
import TandemNetwork
HAS_TandemNetwork = hasattr(TandemNetwork, "generate_and_export")

# 3D 查看器模块
from Show3D import MatplotlibSTLViewer

# ----------------------------
# 加载头像图片并缩放至指定大小，若路径无效则返回 None
# ----------------------------
def load_avatar(path: str, size: int = 36):
    if not path or not os.path.exists(path):
        return None
    pix = QPixmap(path)
    if pix.isNull():
        return None
    return pix.scaled(size, size, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)

# ----------------------------
# 将嵌套字典和列表扁平化为单层字典，键由点号连接
# ----------------------------
def flatten_dict(data, parent_key="", sep="."):
    items = []
    if isinstance(data, dict):
        for k, v in data.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
            items.extend(flatten_dict(v, new_key, sep=sep).items())
    elif isinstance(data, (list, tuple)):
        for i, v in enumerate(data):
            new_key = f"{parent_key}{sep}{i}" if parent_key else str(i)
            items.extend(flatten_dict(v, new_key, sep=sep).items())
    else:
        items.append((parent_key, data))
    return dict(items)


class AvatarLabel(QLabel):
    # ----------------------------
    # 初始化圆形头像标签，可显示图片或纯色背景
    # ----------------------------
    def __init__(self, pixmap: QPixmap = None, size: int = 36, color: str = "#88c0ff", parent=None):
        super().__init__(parent)
        self.size = size
        self.setFixedSize(size, size)
        if pixmap:
            self.setPixmap(pixmap.scaled(self.size, self.size, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation))
            self.setStyleSheet("border-radius: %dpx;" % (self.size // 2))
        else:
            self.setStyleSheet(f"background-color: {color}; border-radius: {self.size//2}px;")


class MessageBubble(QWidget):
    # ----------------------------
    # 初始化消息气泡，显示用户或机器人消息，包含头像和气泡样式
    # ----------------------------
    def __init__(self, text: str, is_user: bool = False, avatar_pix: QPixmap = None, parent=None):
        super().__init__(parent)
        self.is_user = is_user
        self.avatar_pix = avatar_pix
        self._init_ui(text)

    # ----------------------------
    # 构建气泡的内部 UI 布局
    # ----------------------------
    def _init_ui(self, initial_text: str):
        layout = QHBoxLayout()
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(8)
        self.avatar = AvatarLabel(self.avatar_pix, size=36, color=("#7bd389" if self.is_user else "#8fb3ff"))

        self.content = QFrame()
        self.content_layout = QVBoxLayout()
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content.setLayout(self.content_layout)

        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setFont(QFont("Helvetica", 11))
        self.label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.label.setContentsMargins(10, 6, 10, 6)
        self.label.setText(initial_text)
        self.content_layout.addWidget(self.label)

        if self.is_user:
            bg = "#69d06f"
            text_color = "#ffffff"
            bubble_style = f"background-color: {bg}; color: {text_color}; padding:6px; border-radius:14px;"
        else:
            bg = "#ffffff"
            text_color = "#222222"
            bubble_style = f"background-color: {bg}; color: {text_color}; padding:6px; border-radius:12px; border: 1px solid #e0e0e0;"
        self.content.setStyleSheet(bubble_style)

        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(10)
        shadow.setOffset(0, 2)
        shadow.setColor(QColor(0, 0, 0, 30))
        self.content.setGraphicsEffect(shadow)

        if self.is_user:
            layout.addStretch()
            layout.addWidget(self.content)
            layout.addWidget(self.avatar)
        else:
            layout.addWidget(self.avatar)
            layout.addWidget(self.content)
            layout.addStretch()

        self.setLayout(layout)
        self.setMaximumWidth(1000)

    # ----------------------------
    # 向气泡文本追加新内容
    # ----------------------------
    def append_text(self, more: str):
        if not more:
            return
        current = self.label.text()
        new = current + more
        self.label.setText(new)

    # ----------------------------
    # 设置气泡的完整文本
    # ----------------------------
    def set_text(self, text: str):
        self.label.setText(text)


class ChatArea(QWidget):
    # ----------------------------
    # 初始化聊天区域，设置头像和整体布局
    # ----------------------------
    def __init__(self, bot_avatar: QPixmap = None, user_avatar: QPixmap = None, parent=None):
        super().__init__(parent)
        self.bot_avatar = bot_avatar
        self.user_avatar = user_avatar
        self._init_ui()

    # ----------------------------
    # 构建聊天区域的滚动视图和输入控件
    # ----------------------------
    def _init_ui(self):
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(8)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet("background-color: #eeeeee; border: none;")
        self.scroll_widget = QWidget()
        self.scroll_layout = QVBoxLayout()
        self.scroll_layout.setAlignment(Qt.AlignTop)
        self.scroll_widget.setLayout(self.scroll_layout)
        self.scroll.setWidget(self.scroll_widget)

        input_frame = QFrame()
        input_layout = QHBoxLayout()
        input_layout.setContentsMargins(6, 6, 6, 6)
        input_layout.setSpacing(8)

        self.input_edit = QTextEdit()
        self.input_edit.setPlaceholderText("输入消息，按 Enter 发送，Shift+Enter 换行")
        self.input_edit.setMaximumHeight(90)
        self.input_edit.setFont(QFont("Helvetica", 11))
        self.input_edit.setStyleSheet(
            "QTextEdit { background: white; border: 1px solid #ddd; border-radius: 10px; padding:8px; }"
            "QTextEdit:focus { border: 1px solid #a6d4ff; }"
        )

        self.send_btn = QPushButton("发送")
        self.send_btn.setFixedHeight(40)
        self.send_btn.setStyleSheet(
            "QPushButton { background-color: #4caf50; color: white; border-radius: 8px; padding:8px 14px; }"
            "QPushButton:hover { background-color: #45b049; }"
        )

        input_layout.addWidget(self.input_edit)
        input_layout.addWidget(self.send_btn)
        input_frame.setLayout(input_layout)

        main_layout.addWidget(self.scroll)
        main_layout.addWidget(input_frame)
        self.setLayout(main_layout)

    # ----------------------------
    # 将消息部件添加到滚动区域并自动滚动到底部
    # ----------------------------
    def add_message_widget(self, widget: QWidget):
        self.scroll_layout.addWidget(widget)
        QTimer.singleShot(0, lambda: self.scroll.verticalScrollBar().setValue(self.scroll.verticalScrollBar().maximum()))

    # ----------------------------
    # 创建消息气泡并添加到区域，返回气泡对象
    # ----------------------------
    def add_message(self, text: str, is_user: bool):
        avatar = self.user_avatar if is_user else self.bot_avatar
        bubble = MessageBubble(text, is_user=is_user, avatar_pix=avatar)
        self.add_message_widget(bubble)
        return bubble

    # ----------------------------
    # 移除所有消息部件
    # ----------------------------
    def clear_messages(self):
        while self.scroll_layout.count():
            item = self.scroll_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()


# 后台工作线程：获取向量并运行生成器
class GenWorker(QObject):
    finished = pyqtSignal(object)   # 发出 dict 结果
    error = pyqtSignal(str)

    # ----------------------------
    # 初始化生成工作线程，保存用户文本和 API 配置
    # ----------------------------
    def __init__(self, user_text, api_key, base_url, overrides=None, parent=None):
        super().__init__(parent)
        self.user_text = user_text
        self.api_key = api_key
        self.base_url = base_url
        self.overrides = overrides or {}

    # ----------------------------
    # 后台执行向量获取、参数转换、生成器调用并构建最终提示，完成后发射 finished 信号
    # ----------------------------
    def run(self):
        try:
            # 1) 获取向量块（调用 chatResponse.fetch_vector_block 的阻塞调用）
            vectors, cleaned, raw = fetch_vector_block(self.user_text, api_key=self.api_key, base_url=self.base_url)
            # 将第一个模型的原始回复和提取的向量打印到终端
            print("=== 第一个模型原始回复 ===")
            print(raw)
            print("=== 提取的向量 (1..7) ===")
            print(vectors)

            if vectors is None:
                self.error.emit("未能从模型回复中提取向量块 (&...%)。原始回复: " + (raw or ""))
                return

            # 2) 向量 -> 参数
            try:
                params = vectors_to_params(vectors, overrides=self.overrides)
                # 打印转换后的参数
                print("=== 转换后的参数 ===")
                print(params)
            except Exception as e:
                # vectors_to_params 在我们的修改中应不会因 T/Q/eta 缺失而抛出异常，
                # 但仍保留兜底捕获以防意外
                tb = traceback.format_exc()
                self.error.emit(f"向量解析失败: {e}\n{tb}")
                return

            # 3) 如果可用，调用 TandemNetwork.generate_and_export
            gen_result = None
            if HAS_TandemNetwork:
                try:
                    gen_result = TandemNetwork.generate_and_export(
                        T=params['T'],
                        Q=params['Q'],
                        eta=params['eta'],
                        D=params.get('D'),
                        n=params.get('n'),
                        hub_height=params.get('hub'),           # 如果可用，传入数值型 hub
                        skew_factor=params.get('camber', 0.25), # 数值型弯度
                        models_dir='./models',
                        geom_models_dir='./models',
                        out_dir='generated_stl',
                        plot_out_dir='plots'
                    )
                except Exception as e:
                    gen_result = {'error': str(e)}
            else:
                gen_result = {'error': 'TandemNetwork.generate_and_export 不可用（模块无法导入）。'}

            # 将生成结果和最佳候选打印到终端
            print("=== 生成结果 ===")
            print(gen_result)
            if isinstance(gen_result, dict) and 'best_X' in gen_result:
                print("=== 最佳候选 (best_X) ===")
                print(gen_result.get('best_X'))

            # 4) 构建最终提示
            best_X = gen_result.get('best_X') if isinstance(gen_result, dict) and 'best_X' in gen_result else {
                'B': None, 'D': params.get('D'), 'P': None, 'N': params.get('n'), 'Solidity': None, 'Ib': None
            }
            predicted_Y = gen_result.get('predicted_Y') if isinstance(gen_result, dict) else {'T': params['T'], 'Q': params['Q'], 'eta': params['eta']}
            final_prompt = build_final_prompt(best_X=best_X, predicted_Y=predicted_Y,
                                              extra_notes="这是由生成器选择的最佳参数。")

            result = {
                'vectors': vectors,
                'params': params,
                'gen_result': gen_result,
                'final_prompt': final_prompt,
                'cleaned_first_reply': cleaned
            }
            self.finished.emit(result)
        except Exception as e:
            tb = traceback.format_exc()
            self.error.emit(f"内部错误: {e}\n{tb}")


class MainWindow(QWidget):
    # ----------------------------
    # 初始化主窗口，设置标题、布局、头像和聊天区，创建初始会话
    # ----------------------------
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PropellerGenerator")
        self.resize(1560, 720)
        self.histories = []
        self.current_index = None

        bot_avatar_path = r"/avatar_bot.png"
        bot_avatar = load_avatar(bot_avatar_path, size=36)
        user_avatar = load_avatar(r"/avatar_user.png", size=36)
        self.chat_area = ChatArea(bot_avatar=bot_avatar, user_avatar=user_avatar)

        # OpenAI 配置，优先从环境变量读取
        self.openai_api_key = os.environ.get("OPENAI_API_KEY", "")
        self.openai_base_url = os.environ.get("OPENAI_BASE_URL", "https://api.siliconflow.cn/v1")

        self._gen_thread = None
        self._gen_worker = None
        self._openai_thread = None
        self._openai_worker = None

        self._last_gen_result = None

        self._init_ui()

    # ----------------------------
    # 构建主窗口布局，包含左侧历史、中间聊天区、右侧 STL 查看器，并连接信号
    # ----------------------------
    def _init_ui(self):
        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(8, 8, 8, 8)

        splitter = QSplitter(Qt.Horizontal)

        # 左侧：搜索框 + 历史记录
        left_frame = QFrame()
        left_layout = QVBoxLayout()
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(10)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索历史会话...")
        self.search_edit.setFixedHeight(44)
        self.search_edit.setFont(QFont("Helvetica", 12))
        self.search_edit.setStyleSheet(
            "QLineEdit { padding: 10px; border-radius: 12px; border: 1px solid #ddd; background: white; }"
            "QLineEdit:focus { border: 1px solid #a6d4ff; }"
        )

        self.history_list = QListWidget()
        self.history_list.setFont(QFont("Helvetica", 11))
        self.history_list.setStyleSheet(
            "QListWidget { background: #ffffff; border: 1px solid #e6e6e6; border-radius: 8px; padding:6px; }"
            "QListWidget::item { padding: 10px 8px; }"
            "QListWidget::item:selected { background: #f0f8ff; }"
        )
        self.history_list.setMinimumWidth(280)
        self.history_list.setMinimumHeight(200)

        new_btn = QPushButton("新建会话")
        new_btn.setStyleSheet("QPushButton { padding:8px; border-radius:8px; background:#f5f5f5; }")
        new_btn.setFixedHeight(36)

        left_layout.addWidget(self.search_edit)
        left_layout.addWidget(self.history_list)
        left_layout.addWidget(new_btn)
        left_frame.setLayout(left_layout)
        left_frame.setMinimumWidth(300)

        # 右侧：STL 查看器
        right_frame = QFrame()
        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(8, 8, 8, 8)
        right_layout.setSpacing(6)

        self.stl_viewer = MatplotlibSTLViewer()
        right_layout.addWidget(self.stl_viewer, stretch=1)
        right_frame.setLayout(right_layout)
        right_frame.setMinimumWidth(360)

        splitter.addWidget(left_frame)
        splitter.addWidget(self.chat_area)
        splitter.addWidget(right_frame)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([320, 880, 360])

        main_layout.addWidget(splitter)
        self.setLayout(main_layout)

        # 信号连接
        self.search_edit.textChanged.connect(self.filter_history)
        self.history_list.itemClicked.connect(self.on_history_clicked)
        self.chat_area.send_btn.clicked.connect(self.on_send_clicked)
        self.chat_area.input_edit.installEventFilter(self)
        new_btn.clicked.connect(self.create_new_history)

        self.stl_viewer.export_csv_btn.clicked.connect(self.on_export_csv_clicked)

        self.create_new_history(initial=True)

    # ----------------------------
    # 事件过滤器，处理输入框按键，Enter 发送，Shift+Enter 换行
    # ----------------------------
    def eventFilter(self, source, event):
        if source is self.chat_area.input_edit and isinstance(event, QKeyEvent):
            if event.type() == event.KeyPress:
                if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                    if event.modifiers() & Qt.ShiftModifier:
                        return False
                    else:
                        self.on_send_clicked()
                        return True
        return super().eventFilter(source, event)

    # ----------------------------
    # 创建新会话记录，并在历史列表中添加条目
    # ----------------------------
    def create_new_history(self, initial=False):
        title = f"会话 {len(self.histories) + 1}"
        new_hist = {"title": title, "messages": [], "created": time.time()}
        self.histories.append(new_hist)
        item = QListWidgetItem(title)
        self.history_list.addItem(item)
        if initial:
            self.history_list.setCurrentItem(item)
            self.current_index = len(self.histories) - 1
            self.load_history(self.current_index)

    # ----------------------------
    # 根据搜索框文本过滤历史列表项的可见性
    # ----------------------------
    def filter_history(self, text: str):
        for i in range(self.history_list.count()):
            item = self.history_list.item(i)
            item.setHidden(text.strip() != "" and text.strip().lower() not in item.text().lower())

    # ----------------------------
    # 响应用户点击历史列表项，加载对应会话
    # ----------------------------
    def on_history_clicked(self, item: QListWidgetItem):
        idx = self.history_list.row(item)
        self.current_index = idx
        self.load_history(idx)

    # ----------------------------
    # 将指定索引的会话消息渲染到聊天区域
    # ----------------------------
    def load_history(self, idx: int):
        if idx is None or idx < 0 or idx >= len(self.histories):
            return
        self.chat_area.clear_messages()
        for msg in self.histories[idx]["messages"]:
            is_user = (msg["sender"] == "user")
            self.chat_area.add_message(msg["text"], is_user)

    # ----------------------------
    # 处理用户发送消息，可能触发 STL 加载或生成流程
    # ----------------------------
    def on_send_clicked(self):
        text = self.chat_area.input_edit.toPlainText().strip()
        if not text:
            return
        if self.current_index is None:
            self.create_new_history()
            self.current_index = len(self.histories) - 1

        user_msg = {"sender": "user", "text": text}
        self.histories[self.current_index]["messages"].append(user_msg)
        self.chat_area.add_message(text, True)
        self.chat_area.input_edit.clear()

        preview = text if len(text) <= 20 else text[:20] + "..."
        new_title = f"{preview} · 会话 {self.current_index + 1}"
        self.histories[self.current_index]["title"] = new_title
        self.history_list.item(self.current_index).setText(new_title)

        if text.lower().startswith("stl:"):
            path = text[4:].strip()
            if os.path.exists(path):
                self.stl_viewer.load_stl(path)
                bot_reply = f"已加载 STL：{os.path.basename(path)}"
                bot_msg = {"sender": "bot", "text": bot_reply}
                self.histories[self.current_index]["messages"].append(bot_msg)
                self.chat_area.add_message(bot_reply, False)
            else:
                bot_reply = "指定的 STL 文件不存在。"
                bot_msg = {"sender": "bot", "text": bot_reply}
                self.histories[self.current_index]["messages"].append(bot_msg)
                self.chat_area.add_message(bot_reply, False)
            return

        api_key = self.openai_api_key or os.environ.get("OPENAI_API_KEY", "")
        base_url = self.openai_base_url or os.environ.get("OPENAI_BASE_URL", "https://api.siliconflow.cn/v1")

        self.chat_area.send_btn.setDisabled(True)

        # 启动 GenWorker 以执行第一轮和生成
        self._gen_thread = QThread()
        self._gen_worker = GenWorker(user_text=text, api_key=api_key, base_url=base_url, overrides={})
        self._gen_worker.moveToThread(self._gen_thread)

        self._gen_worker.finished.connect(self._on_gen_finished)
        self._gen_worker.error.connect(self._on_gen_error)
        self._gen_thread.started.connect(self._gen_worker.run)
        self._gen_thread.start()

    # ----------------------------
    # 处理生成工作线程的错误，显示错误消息并恢复发送按钮
    # ----------------------------
    def _on_gen_error(self, err_msg):
        bot_bubble = self.chat_area.add_message(f"[错误] {err_msg}", False)
        self.histories[self.current_index]["messages"].append({"sender": "bot", "text": bot_bubble.label.text()})
        self.chat_area.send_btn.setDisabled(False)
        QTimer.singleShot(50, self._cleanup_gen_thread)

    # ----------------------------
    # 生成完成后的回调，启动流式 OpenAI 回复并加载 STL（若有）
    # ----------------------------
    def _on_gen_finished(self, result):
        QTimer.singleShot(50, self._cleanup_gen_thread)

        self._last_gen_result = result.get("gen_result")

        final_prompt = result.get('final_prompt', '')
        gen_result = result.get('gen_result', {})
        # 打印即将作为第二个提示发送的内容
        print("=== 发送给第二个模型的提示 ===")
        print(final_prompt)

        bot_bubble = self.chat_area.add_message("", False)

        stl_path_to_load = None
        if isinstance(gen_result, dict):
            stl_path_to_load = gen_result.get('stl_path') or gen_result.get('stl') or None

        api_key = self.openai_api_key or os.environ.get("OPENAI_API_KEY", "")
        base_url = self.openai_base_url or os.environ.get("OPENAI_BASE_URL", "https://api.siliconflow.cn/v1")

        # 启动流式 OpenAI 工作线程
        self._openai_thread = QThread()
        # OpenAIStreamWorker(prompt, api_key, base_url)
        self._openai_worker = OpenAIStreamWorker(final_prompt, api_key, base_url)
        self._openai_worker.moveToThread(self._openai_thread)

        # 将块流式添加到气泡中
        self._openai_worker.chunk.connect(lambda s: bot_bubble.append_text(s))

        def on_stream_finished(full_text):
            try:
                # 将第二个模型的完整回复打印到终端
                print("=== 第二个模型完整回复 ===")
                print(full_text)

                bot_msg = {"sender": "bot", "text": full_text}
                self.histories[self.current_index]["messages"].append(bot_msg)
                if stl_path_to_load and os.path.exists(stl_path_to_load):
                    self.stl_viewer.load_stl(stl_path_to_load)
                    bot_bubble.append_text(f"\n（已加载生成的 STL：{os.path.basename(stl_path_to_load)}）")
            finally:
                self.chat_area.send_btn.setDisabled(False)
                QTimer.singleShot(50, self._cleanup_openai_thread)

        def on_stream_error(err):
            bot_bubble.append_text("\n[错误] " + str(err))
            self.chat_area.send_btn.setDisabled(False)
            QTimer.singleShot(50, self._cleanup_openai_thread)

        self._openai_worker.finished.connect(on_stream_finished)
        self._openai_worker.error.connect(on_stream_error)

        self._openai_thread.started.connect(self._openai_worker.run)
        self._openai_thread.start()

    # ----------------------------
    # 导出最后生成结果为 CSV 文件
    # ----------------------------
    def on_export_csv_clicked(self):
        if not isinstance(self._last_gen_result, dict):
            QMessageBox.information(self, "提示", "当前没有可导出的生成结果。")
            return
        out_path, _ = QFileDialog.getSaveFileName(self, "导出 CSV", "gen_result.csv", "CSV Files (*.csv);;All Files (*)")
        if not out_path:
            return
        try:
            flat = flatten_dict(self._last_gen_result)
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(flat.keys()))
                writer.writeheader()
                writer.writerow(flat)
            QMessageBox.information(self, "导出成功", f"已导出：\n{out_path}")
        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(self, "导出失败", f"导出 CSV 时出错：\n{e}")

    # ----------------------------
    # 安全退出生成器线程并释放资源
    # ----------------------------
    def _cleanup_gen_thread(self):
        try:
            if self._gen_thread:
                self._gen_thread.quit()
                self._gen_thread.wait(200)
        finally:
            self._gen_worker = None
            self._gen_thread = None

    # ----------------------------
    # 安全退出 OpenAI 流工作线程并释放资源
    # ----------------------------
    def _cleanup_openai_thread(self):
        try:
            if self._openai_worker:
                self._openai_worker.stop()
            if self._openai_thread:
                self._openai_thread.quit()
                self._openai_thread.wait(200)
        finally:
            self._openai_worker = None
            self._openai_thread = None

    # ----------------------------
    # 清理生成器和 OpenAI 线程（可能已废弃，保留备用）
    # ----------------------------
    def _cleanup_gen_and_openai(self):
        self._cleanup_gen_thread()
        self._cleanup_openai_thread()

    # ----------------------------
    # 模拟机器人回复，用于演示或测试
    # ----------------------------
    def simulate_reply(self, user_text: str):
        if user_text.lower().startswith("img:"):
            reply = "img:placeholder_image.png"
        else:
            reply = f"你好，我收到了：{user_text}"
        bot_msg = {"sender": "bot", "text": reply}
        if self.current_index is None:
            self.create_new_history()
            self.current_index = len(self.histories) - 1
        self.histories[self.current_index]["messages"].append(bot_msg)
        self.chat_area.add_message(reply, False)


# ----------------------------
# 应用程序入口，创建 QApplication 和主窗口并运行
# ----------------------------
def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Helvetica", 10))
    w = MainWindow()
    w.show()

    if not HAS_TandemNetwork:
        QMessageBox.information(w, "提示", "未检测到 TandemNetwork.generate_and_export；生成器步骤将被跳过或返回错误。")

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()