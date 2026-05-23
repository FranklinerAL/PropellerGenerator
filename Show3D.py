#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ----------------------------
# 模块：Show3D.py
# 提供基于 trimesh + matplotlib 的轻量级 STL 文件嵌入式查看器，
# 可与 PyQt5 GUI 集成使用。
# ----------------------------

import os
import traceback

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFileDialog, QMessageBox
)

# 嵌入 matplotlib 图形
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# 使用 trimesh 加载 STL 文件
try:
    import trimesh

    HAS_TRIMESH = True
except Exception:
    trimesh = None
    HAS_TRIMESH = False


# ----------------------------
# 类：MatplotlibSTLViewer
# 简易 STL 查看器，嵌入 matplotlib 3D 坐标轴，支持加载、重置视角和导出 STL。
# ----------------------------
class MatplotlibSTLViewer(QWidget):

    # ----------------------------
    # 构造方法：初始化界面和成员变量
    # ----------------------------
    def __init__(self, parent=None):
        super().__init__(parent)
        self.mesh = None  # 存储加载的 trimesh 对象
        self.mesh_path = None  # 存储 STL 文件路径
        self._init_ui()  # 构建用户界面

    # ----------------------------
    # 私有方法：构建 UI 布局、添加控件并连接信号槽
    # ----------------------------
    def _init_ui(self):
        # 主布局
        layout = QVBoxLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # 创建 matplotlib 图形和画布
        self.fig = Figure(figsize=(4, 4))
        self.canvas = FigureCanvas(self.fig)
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_facecolor((0.95, 0.95, 0.95))
        self.fig.tight_layout()

        # 底部控制栏布局
        ctrl_layout = QHBoxLayout()
        self.load_btn = QPushButton("加载 STL")
        self.reset_btn = QPushButton("重置视角")
        self.export_stl_btn = QPushButton("导出 STL")
        self.export_csv_btn = QPushButton("导出 CSV")  # 预留导出 CSV 功能
        self.info_label = QLabel("")
        self.info_label.setStyleSheet("color: #666;")
        ctrl_layout.addWidget(self.load_btn)
        ctrl_layout.addWidget(self.reset_btn)
        ctrl_layout.addWidget(self.export_stl_btn)
        ctrl_layout.addWidget(self.export_csv_btn)
        ctrl_layout.addWidget(self.info_label, stretch=1)

        # 将画布和控制栏加入主布局
        layout.addWidget(self.canvas, stretch=1)
        layout.addLayout(ctrl_layout)
        self.setLayout(layout)

        # 连接按钮信号
        self.load_btn.clicked.connect(self.on_load_clicked)
        self.reset_btn.clicked.connect(self.reset_view)
        self.export_stl_btn.clicked.connect(self.on_export_stl_clicked)

    # ----------------------------
    # 槽函数：点击“加载 STL”按钮时打开文件对话框并加载
    # ----------------------------
    def on_load_clicked(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择 STL 文件", "", "STL Files (*.stl);;All Files (*)")
        if not path:
            return
        self.info_label.setText(os.path.basename(path))
        self.load_stl(path)

    # ----------------------------
    # 公共方法：从指定路径加载 STL 文件并刷新显示
    # ----------------------------
    def load_stl(self, path: str):
        # 检查 trimesh 依赖
        if not HAS_TRIMESH:
            QMessageBox.warning(self, "缺少依赖", "请先安装 trimesh：\n    pip install trimesh\n")
            return
        try:
            m = trimesh.load(path, force='mesh')
            if m.is_empty:
                QMessageBox.warning(self, "加载失败", "读取到空网格或文件无法解析。")
                return
            self.mesh = m
            self.mesh_path = path
            self._draw_mesh()  # 重绘网格
        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(self, "错误", f"加载 STL 时出错：\n{e}")

    # ----------------------------
    # 槽函数：点击“导出 STL”按钮，将当前网格导出为 STL 文件
    # ----------------------------
    def on_export_stl_clicked(self):
        if self.mesh is None:
            QMessageBox.information(self, "提示", "当前没有可导出的 STL。")
            return
        # 设置默认文件名
        default_name = "exported.stl"
        if self.mesh_path:
            base = os.path.basename(self.mesh_path)
            default_name = f"exported_{base}"
        out_path, _ = QFileDialog.getSaveFileName(self, "导出 STL", default_name, "STL Files (*.stl);;All Files (*)")
        if not out_path:
            return
        try:
            self.mesh.export(out_path)
            QMessageBox.information(self, "导出成功", f"已导出：\n{out_path}")
        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(self, "导出失败", f"导出 STL 时出错：\n{e}")

    # ----------------------------
    # 私有方法：将 self.mesh 绘制到 matplotlib 3D 坐标轴上
    # ----------------------------
    def _draw_mesh(self):
        # 清除当前坐标轴内容
        self.ax.cla()
        self.ax.set_axis_off()

        # 若没有有效网格，直接刷新画布
        if self.mesh is None:
            self.canvas.draw()
            return

        # 获取顶点和面数据，构建 Poly3DCollection
        verts = self.mesh.vertices
        faces = self.mesh.faces
        poly_verts = verts[faces]
        collection = Poly3DCollection(poly_verts, linewidths=0.05, alpha=1.0)
        collection.set_edgecolor((0.6, 0.6, 0.6))
        collection.set_facecolor((0.8, 0.85, 0.9))
        self.ax.add_collection3d(collection)

        # 自动调整坐标轴范围
        scale = verts.flatten()
        if scale.size:
            min_val = scale.min()
            max_val = scale.max()
            self.ax.auto_scale_xyz([min_val, max_val], [min_val, max_val], [min_val, max_val])

        # 设置初始视角（仰角30°，方位角-60°）
        self.ax.view_init(elev=30, azim=-60)
        self.canvas.draw()

    # ----------------------------
    # 公共方法：重置视角到初始状态
    # ----------------------------
    def reset_view(self):
        if self.mesh is None:
            return
        self.ax.view_init(elev=30, azim=-60)
        self.canvas.draw()