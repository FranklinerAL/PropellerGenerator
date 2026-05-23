#!/usr/bin/env python3
"""
TandemNetworkModule.py
说明：调用生成网络生成并用预测网络选择最佳候选用到的所有函数，将结果通过几何随机森林模型预测 c/R 和 beta 曲线的函数，将所选候选几何体导出为 STL 的函数（使用 ParaToSTL.py）。
"""
import os
import re
import argparse
import joblib
import itertools
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from datetime import datetime
import pandas as pd

# 绘图
import matplotlib
import matplotlib.pyplot as plt
DEVICE = 'cpu'


# ----------------------------
# 生成器模型
# ----------------------------
class Generator(nn.Module):
    """标准 MLP 生成器"""
    def __init__(self, in_dim, hidden_dims, out_dim, dropout=0.05):
        super().__init__()
        self.input_dim = int(in_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        layers = []
        cur = self.input_dim
        for h in self.hidden_dims:
            layers.append(nn.Linear(cur, h))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            cur = h
        layers.append(nn.Linear(cur, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ----------------------------
# 多保真度组件（与训练阶段一致）
# ----------------------------
class LowFidelityNet(nn.Module):
    """低保真网络 NNL：训练中使用的标准 MLP"""
    def __init__(self, in_dim, hidden_dims=(128, 128), out_dim=3, dropout=0.05):
        super().__init__()
        layers = []
        cur = int(in_dim)
        for h in hidden_dims:
            layers.append(nn.Linear(cur, int(h)))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            cur = int(h)
        layers.append(nn.Linear(cur, int(out_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class HighFidelityLinear(nn.Module):
    """高保真线性分支 NNH1（无激活函数）"""
    def __init__(self, in_dim, hidden_dims=(64,), out_dim=3):
        super().__init__()
        layers = []
        cur = int(in_dim)
        for h in hidden_dims:
            layers.append(nn.Linear(cur, int(h)))
            # 刻意不使用激活函数
            cur = int(h)
        layers.append(nn.Linear(cur, int(out_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class HighFidelityNonLinear(nn.Module):
    """高保真非线性分支 NNH2（含 ReLU）"""
    def __init__(self, in_dim, hidden_dims=(128, 128), out_dim=3, dropout=0.05):
        super().__init__()
        layers = []
        cur = int(in_dim)
        for h in hidden_dims:
            layers.append(nn.Linear(cur, int(h)))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            cur = int(h)
        layers.append(nn.Linear(cur, int(out_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ----------------------------
# 多保真度组装器（与训练阶段一致）
# ----------------------------
class SurrogateMF(nn.Module):
    """
    训练中使用的多保真度代理：
    y_L = NNL(x_H)
    y_H = alpha * NNH1(concat(x_H, y_L)) + (1-alpha) * NNH2(concat(x_H, y_L))
    """
    def __init__(self, nnl, nnh1, nnh2, alpha=0.5, train_alpha=False):
        super().__init__()
        self.nnl = nnl
        self.nnh1 = nnh1
        self.nnh2 = nnh2
        if train_alpha:
            # alpha 以 logit 形式存储，sigmoid(logit) = alpha
            init_logit = float(np.log(alpha / (1.0 - alpha + 1e-12)))
            self.alpha_param = nn.Parameter(torch.tensor([init_logit], dtype=torch.float32))
            self.train_alpha = True
        else:
            self.register_buffer('alpha_fixed', torch.tensor([float(alpha)], dtype=torch.float32))
            self.alpha_param = None
            self.train_alpha = False

    def forward(self, x):
        y_l = self.nnl(x)
        inp = torch.cat([x, y_l], dim=1)
        out1 = self.nnh1(inp)
        out2 = self.nnh2(inp)
        if self.train_alpha and self.alpha_param is not None:
            alpha = torch.sigmoid(self.alpha_param)
        else:
            alpha = self.alpha_fixed
        return alpha * out1 + (1.0 - alpha) * out2

    def get_alpha(self):
        """返回当前 alpha 值（标量）"""
        if self.train_alpha and self.alpha_param is not None:
            return float(torch.sigmoid(self.alpha_param).item())
        else:
            return float(self.alpha_fixed.item())


# ----------------------------
# 从状态字典推断模型架构
# ----------------------------
def infer_arch_from_state(state_dict, prefix='net'):
    """通过检查权重键推断线性层的输入/隐藏/输出维度"""
    pat = re.compile(rf'^{re.escape(prefix)}\.(\d+)\.weight$')
    entries = []
    for k in state_dict.keys():
        m = pat.match(k)
        if m:
            entries.append((int(m.group(1)), k))
    # 假设至少存在一层线性层
    entries.sort(key=lambda x: x[0])
    shapes = [state_dict[k].shape for (_, k) in entries]
    in_dim = shapes[0][1]
    out_dim = shapes[-1][0]
    hidden = [s[0] for s in shapes[:-1]]
    return int(in_dim), hidden, int(out_dim)


# ----------------------------
# 加载单个模型状态并设置 eval 模式
# ----------------------------
def load_model_state(model_cls, state_path, device='cpu', meta=None):
    """从文件加载模型，自动推断或使用 meta 指定结构，返回模型"""
    sd = torch.load(state_path, map_location='cpu')
    # 统一处理不同的保存格式
    if isinstance(sd, dict) and any(k.startswith('net') or k.endswith('.weight') for k in sd.keys()):
        state_dict = sd
    elif isinstance(sd, dict) and 'model_state' in sd:
        state_dict = sd['model_state']
    else:
        state_dict = sd

    if meta and 'hidden_dims' in meta:
        in_dim, _, out_dim = infer_arch_from_state(state_dict, prefix='net')
        hidden = meta['hidden_dims']
        model = model_cls(in_dim=in_dim, hidden_dims=hidden, out_dim=out_dim)
    else:
        in_dim, hidden, out_dim = infer_arch_from_state(state_dict, prefix='net')
        model = model_cls(in_dim=in_dim, hidden_dims=hidden, out_dim=out_dim)

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


# ----------------------------
# 将逗号分隔的字符串解析为 numpy 数组
# ----------------------------
def parse_seq_str(s):
    """解析逗号、空格或竖线分隔的数字字符串，返回浮点数数组"""
    s = s.strip()
    if not s:
        return None
    parts = re.split(r'[,|\s]+', s)
    vals = [float(p) for p in parts if p != '']
    return np.array(vals, dtype=float)


# ----------------------------
# 根据取整后的解扩展候选网格
# ----------------------------
def expand_candidates_from_rounded(rounded, fixed_D=None, fixed_N=None):
    """
    将取整后的解扩展为候选网格。
    若指定 fixed_D，则 D 固定为该值；若指定 fixed_N，则 N 固定。
    当 D 或 N 被固定时，P、实度、Ib 候选范围与默认不同。
    """
    B_r, D_r, P_r, N_r, S_r, Ib_r = rounded

    # 桨叶数量候选（保持原值）
    B_candidates = [B_r]

    # 直径候选
    if fixed_D is not None:
        D_candidates = [float(fixed_D)]
    else:
        D_candidates = [D_r - 0.5, D_r, D_r + 0.5]

    # 螺距候选
    if (fixed_D is not None) or (fixed_N is not None):
        P_candidates = [P_r - 1.0, P_r, P_r + 1.0]
    else:
        P_candidates = [P_r - 1.0, P_r - 0.5, P_r, P_r + 0.5,P_r + 1.0]

    # 转速候选
    if fixed_N is not None:
        N_candidates = [float(fixed_N)]
    else:
        N_int = int(round(N_r))
        base = (N_int // 1000) * 1000
        up = base + 1000
        N_candidates = [float(base), float(N_int), float(up)]

    def uniq(seq):
        """去重且保持顺序"""
        seen = set()
        out = []
        for x in seq:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    D_candidates = uniq(D_candidates)
    P_candidates = uniq(P_candidates)
    N_candidates = uniq(N_candidates)

    # 实度与 Ib 候选
    if (fixed_D is not None) or (fixed_N is not None):
        S_candidates = [0.8 * S_r,0.9 * S_r, float(S_r), 1.1 * S_r,1.2 * S_r]
        Ib_candidates = [0.8 * Ib_r, 0.9 * Ib_r,float(Ib_r),1.1 * Ib_r, 1.2 * Ib_r]
    else:
        S_candidates = [0.9 * S_r, float(S_r), 1.1 * S_r]
        Ib_candidates = [0.0, 0.9 * Ib_r, float(Ib_r), 1.1 * Ib_r]

    S_candidates = uniq(S_candidates)
    Ib_candidates = uniq(Ib_candidates)

    # 生成所有组合
    all_candidates = []
    for D_val, P_val, N_val, S_val, Ib_val in itertools.product(
            D_candidates, P_candidates, N_candidates, S_candidates, Ib_candidates):
        x = [float(B_r), float(D_val), float(P_val), float(N_val), float(S_val), float(Ib_val)]
        all_candidates.append(np.array(x, dtype=float))
    return all_candidates


# ----------------------------
# 通过代理模型寻找最佳候选
# ----------------------------
def find_best_candidate_by_surrogate(candidates_raw, x_scaler, y_scaler, surrogate, y_norm):
    """
    在候选列表中寻找代理预测与目标 y_norm 距离最近的解。
    返回原始最佳候选、其归一化输入、归一化预测及距离。
    """
    best_dist = float('inf')
    best_idx = 0
    best_y_hat_norm = None
    best_x_norm = None

    for i, x_raw in enumerate(candidates_raw):
        x_norm = x_scaler.transform(x_raw.reshape(1, -1))
        x_t = torch.tensor(x_norm, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            y_hat_t = surrogate(x_t)
        y_hat_norm = y_hat_t.cpu().numpy()
        dist = np.linalg.norm((y_hat_norm - y_norm).ravel(), ord=2)
        if dist < best_dist:
            best_dist = dist
            best_idx = i
            best_y_hat_norm = y_hat_norm
            best_x_norm = x_norm
    # 假设候选列表非空，因此 best_idx 一定有效
    return candidates_raw[best_idx], best_x_norm, best_y_hat_norm, best_dist


# ----------------------------
# 加载几何随机森林模型
# ----------------------------
def load_geom_models(geom_models_dir):
    """
    加载 scaler、cR 模型、beta 模型和 r_grid。
    返回 (scaler, cR_model, beta_model, r_grid)
    """
    scaler = joblib.load(os.path.join(geom_models_dir, 'scaler.joblib'))
    cR_model = joblib.load(os.path.join(geom_models_dir, 'cR_model.joblib'))
    beta_model = joblib.load(os.path.join(geom_models_dir, 'beta_model.joblib'))
    meta = joblib.load(os.path.join(geom_models_dir, 'geom_grid.joblib'))
    r_grid = np.array(meta.get('r_grid') or meta.get(b'r_grid'), dtype=float)
    return scaler, cR_model, beta_model, r_grid


# ----------------------------
# 根据特征预测 c/R 和 beta 曲线
# ----------------------------
def predict_geom_curves_from_features(D, solidity, Ib, geom_scaler, cR_model, beta_model):
    """输入 D、实度、Ib，返回预测的 c/R 和 beta 数组"""
    X = np.array([[float(D), float(solidity), float(Ib)]], dtype=float)
    Xs = geom_scaler.transform(X)
    c_pred = cR_model.predict(Xs)[0]
    b_pred = beta_model.predict(Xs)[0]
    return c_pred, b_pred


# ----------------------------
# 绘制并保存几何曲线对比图
# ----------------------------
def plot_curves_and_save(blade_name, r_grid, c_pred, b_pred, true_r=None, true_c=None, true_b=None, out_dir='plots'):
    """
    生成包含 c/R 和 beta 两个子图的图像，可叠加真实数据点。
    保存到 out_dir 并以时间戳命名，返回保存路径。
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    safe_name = re.sub(r'[^0-9A-Za-z_.-]+', '_', str(blade_name))[:60]
    out_path = Path(out_dir) / f"{safe_name}_geom_compare_{ts}.png"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    ax1.plot(r_grid, c_pred, '-o', color='C1', label='预测 c/R')
    if true_r is not None and true_c is not None:
        ax1.plot(true_r, true_c, 'kx', label='真实 c/R')
    ax1.set_ylabel('c/R')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(r_grid, b_pred, '-o', color='C2', label='预测 beta')
    if true_r is not None and true_b is not None:
        ax2.plot(true_r, true_b, 'kx', label='真实 beta')
    ax2.set_xlabel('r/R')
    ax2.set_ylabel('beta')
    ax2.legend()
    ax2.grid(True)

    fig.suptitle(f"桨叶: {blade_name}")
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return str(out_path)