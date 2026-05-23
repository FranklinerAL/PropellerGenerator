"""
TrainWholeGenerator.py (多保真度代理 + 确定性生成器；代理在CPU上训练)
说明：
- 从下方指定的CSV文件中读取高保真与低保真数据（字段必须与原始CSVDataLoader输出一致）。
- 训练多保真度代理：NNL（低保真）→ NNH1（线性）+ NNH2（非线性），Y_H = alpha * NNH1 + (1-alpha) * NNH2。
- 保存所有组件和训练日志，并在生成器训练时将代理包装器移至DEVICE使用。
- 保留CSV日志、绘图以及可选的RF评估功能。
- 低保真和多保真训练均使用训练/验证集划分（80/20），并绘制训练/验证曲线。
- 逐epoch跟踪consistency_loss = mean((out1 - out2)^2) 并绘图。
- 生成器的训练/验证损失单独成图。
- 全局网格样式与可调节字体大小。
"""
import os
import time
import csv
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd
import matplotlib.pyplot as plt

# 高保真与低保真CSV文件路径（按需修改）
# 这些CSV必须输入列 ['B','D','P','N','Solidity','Ib'] 和目标列 ['T','Q','eta']
HIGH_FIDELITY_CSV = 'CFDresults.csv'
LOW_FIDELITY_CSV = 'LF.csv'

DEVICE = 'cpu'
MODEL_DIR = './models'
os.makedirs(MODEL_DIR, exist_ok=True)
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ----------------------------
# 全局绘图样式（字体 + 网格）
# ----------------------------
PLOT_STYLE = {
    'font.size': 12,
    'axes.titlesize': 15,
    'axes.labelsize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.titlesize': 16,
}

GRID_STYLE = {
    'which': 'both',
    'linestyle': '--',
    'alpha': 0.4,
}

# ----------------------------
# 生成网络定义
# ----------------------------
class Generator(nn.Module):
    """生成器：将归一化的(T,Q,eta)映射到归一化的(B,D,P,N,Solidity,Ib)"""
    def __init__(self, in_dim=3, hidden_dims=(256, 256), out_dim=6, dropout=0.05):
        super(Generator, self).__init__()
        self.input_dim = int(in_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        layers = []
        cur = self.input_dim
        for h in self.hidden_dims:
            layers.append(nn.Linear(cur, h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            cur = h
        layers.append(nn.Linear(cur, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, tqe):
        # tqe: (batch, in_dim)
        return self.net(tqe)

# ----------------------------
# 多保真度组件
# ----------------------------
class LowFidelityNet(nn.Module):
    """NNL: 标准MLP，用于低保真建模 (x_L -> y_L)"""
    def __init__(self, in_dim, hidden_dims=(128, 128), out_dim=3, dropout=0.05):
        super(LowFidelityNet, self).__init__()
        layers = []
        cur = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(cur, h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            cur = h
        layers.append(nn.Linear(cur, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class HighFidelityLinear(nn.Module):
    """NNH1: 纯线性层（无激活），输入为 concat(x_H, y_L)"""
    def __init__(self, in_dim, hidden_dims=(64,), out_dim=3):
        super(HighFidelityLinear, self).__init__()
        layers = []
        cur = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(cur, h))  # 无激活
            cur = h
        layers.append(nn.Linear(cur, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class HighFidelityNonLinear(nn.Module):
    """NNH2: 带非线性激活的网络，输入 concat(x_H, y_L)"""
    def __init__(self, in_dim, hidden_dims=(128, 128), out_dim=3, dropout=0.05):
        super(HighFidelityNonLinear, self).__init__()
        layers = []
        cur = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(cur, h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            cur = h
        layers.append(nn.Linear(cur, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SurrogateMF(nn.Module):
    """多保真度代理包装器：y_L = NNL(x_H), y_H = alpha * NNH1(concat) + (1-alpha) * NNH2(concat)"""
    def __init__(self, nnl: nn.Module, nnh1: nn.Module, nnh2: nn.Module, alpha=0.5, train_alpha=False):
        super(SurrogateMF, self).__init__()
        self.nnl = nnl
        self.nnh1 = nnh1
        self.nnh2 = nnh2
        if train_alpha:
            # alpha存储为无约束参数，forward时通过sigmoid确保在(0,1)内
            self.alpha_param = nn.Parameter(torch.tensor([np.log(alpha / (1.0 - alpha + 1e-8) + 1e-12)], dtype=torch.float32))
            self.train_alpha = True
        else:
            self.register_buffer('alpha_fixed', torch.tensor([float(alpha)], dtype=torch.float32))
            self.alpha_param = None
            self.train_alpha = False

    def forward(self, x):
        # x 已归一化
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
        if self.train_alpha and self.alpha_param is not None:
            return float(torch.sigmoid(self.alpha_param).item())
        else:
            return float(self.alpha_fixed.item())


# ----------------------------
# 日志辅助
# ----------------------------
def open_history_csv(path):
    """打开CSV文件用于写入训练历史，返回 (file_obj, writer_fn)"""
    f = open(path, 'w', newline='', encoding='utf-8')
    writer = csv.writer(f)
    header = ['phase', 'epoch', 'train_loss', 'val_loss', 'lr', 'timestamp']
    writer.writerow(header)
    f.flush()

    def writer_fn(phase, epoch, train_loss, val_loss, lr):
        writer.writerow([phase, int(epoch), f"{train_loss:.8f}", f"{val_loss:.8f}", f"{lr:.8e}", int(time.time())])
        f.flush()
    return f, writer_fn


# ----------------------------
# 数据准备
# ----------------------------
def prepare_data_from_csvs(high_csv=HIGH_FIDELITY_CSV, low_csv=LOW_FIDELITY_CSV):
    """读取高保真和低保真CSV，返回原始数组以及列名"""
    required_inputs = ['B', 'D', 'P', 'N', 'Solidity', 'Ib']
    required_targets = ['T', 'Q', 'eta']

    df_high = pd.read_csv(high_csv)
    df_high = df_high[required_inputs + required_targets].dropna()
    X_high = df_high[required_inputs].values.astype(float)
    Y_high = df_high[required_targets].values.astype(float)

    df_low = pd.read_csv(low_csv)
    df_low = df_low[required_inputs + required_targets].dropna()
    X_low = df_low[required_inputs].values.astype(float)
    Y_low = df_low[required_targets].values.astype(float)

    return X_high, Y_high, X_low, Y_low, required_inputs, required_targets


def fit_and_save_scalers(X_high, Y_high, X_low, Y_low):
    """合并高低保真数据拟合StandardScaler，保存并返回归一化后的数组"""
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_comb = np.vstack([X_high, X_low])
    Y_comb = np.vstack([Y_high, Y_low])
    x_scaler.fit(X_comb)
    y_scaler.fit(Y_comb)

    X_high_s = x_scaler.transform(X_high)
    Y_high_s = y_scaler.transform(Y_high)
    X_low_s = x_scaler.transform(X_low)
    Y_low_s = y_scaler.transform(Y_low)

    joblib.dump(x_scaler, os.path.join(MODEL_DIR, 'x_scaler.joblib'))
    joblib.dump(y_scaler, os.path.join(MODEL_DIR, 'y_scaler.joblib'))
    return x_scaler, y_scaler, X_high_s, Y_high_s, X_low_s, Y_low_s


# ----------------------------
# 多保真代理训练
# ----------------------------
def train_surrogate_mf(
    X_high_raw, Y_high_raw,
    X_low_raw, Y_low_raw,
    cpu_device='cpu',
    low_hidden=(256, 256),
    high_lin_hidden=(64,),
    high_nl_hidden=(128, 128),
    low_epochs=200,
    high_epochs=400,
    batch_size=64,
    low_lr=1e-3,
    high_lr=5e-4,
    alpha=0.5,
    train_alpha=False,
    allow_finetune_lowf=True,
    history_writer=None,
    verbose=True
):
    """
    训练多保真代理：先训NNL（低保真），再联合训练NNH1, NNH2（高保真线性/非线性分支）。
    返回训练后的组件及训练历史。
    """
    # 加载已保存的scaler
    x_scaler = joblib.load(os.path.join(MODEL_DIR, 'x_scaler.joblib'))
    y_scaler = joblib.load(os.path.join(MODEL_DIR, 'y_scaler.joblib'))

    # 归一化
    X_low = x_scaler.transform(X_low_raw)
    Y_low = y_scaler.transform(Y_low_raw)
    X_high = x_scaler.transform(X_high_raw)
    Y_high = y_scaler.transform(Y_high_raw)

    # 训练/验证集划分
    X_low_tr, X_low_val, Y_low_tr, Y_low_val = train_test_split(
        X_low, Y_low, test_size=0.2, random_state=RANDOM_SEED
    )
    X_high_tr, X_high_val, Y_high_tr, Y_high_val = train_test_split(
        X_high, Y_high, test_size=0.2, random_state=RANDOM_SEED
    )

    # 转为张量（CPU）
    X_low_tr_t = torch.tensor(X_low_tr, dtype=torch.float32, device=cpu_device)
    Y_low_tr_t = torch.tensor(Y_low_tr, dtype=torch.float32, device=cpu_device)
    X_low_val_t = torch.tensor(X_low_val, dtype=torch.float32, device=cpu_device)
    Y_low_val_t = torch.tensor(Y_low_val, dtype=torch.float32, device=cpu_device)
    X_high_tr_t = torch.tensor(X_high_tr, dtype=torch.float32, device=cpu_device)
    Y_high_tr_t = torch.tensor(Y_high_tr, dtype=torch.float32, device=cpu_device)
    X_high_val_t = torch.tensor(X_high_val, dtype=torch.float32, device=cpu_device)
    Y_high_val_t = torch.tensor(Y_high_val, dtype=torch.float32, device=cpu_device)

    n_x = X_low.shape[1]
    n_y = Y_low.shape[1]

    # 初始化网络
    nnl = LowFidelityNet(in_dim=n_x, hidden_dims=low_hidden, out_dim=n_y, dropout=0.05).to(cpu_device)
    nnh1 = HighFidelityLinear(in_dim=n_x + n_y, hidden_dims=high_lin_hidden, out_dim=n_y).to(cpu_device)
    nnh2 = HighFidelityNonLinear(in_dim=n_x + n_y, hidden_dims=high_nl_hidden, out_dim=n_y, dropout=0.05).to(cpu_device)

    if train_alpha:
        alpha_param = nn.Parameter(torch.tensor([np.log(alpha / (1.0 - alpha + 1e-8) + 1e-12)], dtype=torch.float32, device=cpu_device))
    else:
        alpha_param = None

    # 优化器
    opt_nnl = torch.optim.Adam(nnl.parameters(), lr=low_lr, weight_decay=1e-5)
    params_high = list(nnh1.parameters()) + list(nnh2.parameters())
    if train_alpha and alpha_param is not None:
        params_high.append(alpha_param)
    opt_high = torch.optim.Adam(params_high, lr=high_lr, weight_decay=1e-6)

    mse = nn.MSELoss()

    # 历史记录容器
    low_train_losses = []
    low_val_losses = []
    mf_train_losses = []
    mf_val_losses = []
    consistency_losses = []

    # --- 训练低保真网络 NNL ---
    dataset_low = TensorDataset(X_low_tr_t, Y_low_tr_t)
    loader_low = DataLoader(dataset_low, batch_size=batch_size, shuffle=True)
    best_low_val = float('inf')
    best_nnl_path = os.path.join(MODEL_DIR, 'nnl_best.pt')

    for ep in range(1, low_epochs + 1):
        nnl.train()
        running = 0.0
        for xb, yb in loader_low:
            pred = nnl(xb)
            loss = mse(pred, yb)
            opt_nnl.zero_grad()
            loss.backward()
            opt_nnl.step()
            running += loss.item() * xb.size(0)
        train_loss = running / len(dataset_low)

        nnl.eval()
        with torch.no_grad():
            val_pred = nnl(X_low_val_t)
            val_loss = mse(val_pred, Y_low_val_t).item()

        low_train_losses.append(train_loss)
        low_val_losses.append(val_loss)

        history_writer('lowf', ep, train_loss, val_loss, float(opt_nnl.param_groups[0]['lr']))

        if verbose and (ep == 1 or ep % max(1, low_epochs // 10) == 0 or ep == low_epochs):
            print(f"[LowFidelity NNL][CPU] Epoch {ep}/{low_epochs} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_low_val:
            best_low_val = val_loss
            torch.save(nnl.state_dict(), best_nnl_path)

    # 加载最优NNL权重
    nnl.load_state_dict(torch.load(best_nnl_path, map_location=cpu_device))

    if not allow_finetune_lowf:
        for p in nnl.parameters():
            p.requires_grad = False

    # --- 联合训练高保真分支 NNH1, NNH2 ---
    dataset_high = TensorDataset(X_high_tr_t, Y_high_tr_t)
    loader_high = DataLoader(dataset_high, batch_size=batch_size, shuffle=True)
    best_high_val = float('inf')
    best_nnh1_path = os.path.join(MODEL_DIR, 'nnh1_best.pt')
    best_nnh2_path = os.path.join(MODEL_DIR, 'nnh2_best.pt')
    best_alpha = alpha

    for ep in range(1, high_epochs + 1):
        nnh1.train(); nnh2.train()
        running = 0.0
        consistency_running = 0.0
        count = 0

        for xb, yb in loader_high:
            # 计算 y_L = nnl(x_H)
            with torch.set_grad_enabled(allow_finetune_lowf):
                y_l_pred = nnl(xb)
            inp = torch.cat([xb, y_l_pred], dim=1)
            out1 = nnh1(inp)
            out2 = nnh2(inp)
            if train_alpha and alpha_param is not None:
                alpha_eff = torch.sigmoid(alpha_param)
            else:
                alpha_eff = torch.tensor([alpha], dtype=torch.float32, device=cpu_device)
            y_hat = alpha_eff * out1 + (1.0 - alpha_eff) * out2
            loss = mse(y_hat, yb)

            # 分支间一致性损失
            consistency = torch.mean((out1 - out2) ** 2)

            opt_high.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_high, max_norm=5.0)
            opt_high.step()

            running += loss.item() * xb.size(0)
            consistency_running += consistency.item() * xb.size(0)
            count += xb.size(0)

        train_loss = running / len(dataset_high)
        consistency_loss = consistency_running / count

        # 验证
        nnh1.eval(); nnh2.eval(); nnl.eval()
        with torch.no_grad():
            y_l_val = nnl(X_high_val_t)
            inp_val = torch.cat([X_high_val_t, y_l_val], dim=1)
            out1_val = nnh1(inp_val)
            out2_val = nnh2(inp_val)
            if train_alpha and alpha_param is not None:
                alpha_eff = torch.sigmoid(alpha_param)
            else:
                alpha_eff = torch.tensor([alpha], dtype=torch.float32, device=cpu_device)
            y_hat_val = alpha_eff * out1_val + (1.0 - alpha_eff) * out2_val
            val_loss = mse(y_hat_val, Y_high_val_t).item()

        lr = float(opt_high.param_groups[0]['lr'])
        mf_train_losses.append(train_loss)
        mf_val_losses.append(val_loss)
        consistency_losses.append(consistency_loss)

        history_writer('surrogate_mf', ep, train_loss, val_loss, lr)

        if verbose and (ep == 1 or ep % max(1, high_epochs // 10) == 0 or ep == high_epochs):
            alpha_display = float(torch.sigmoid(alpha_param).item()) if (train_alpha and alpha_param is not None) else alpha
            print(f"[Surrogate MF][CPU] Epoch {ep}/{high_epochs} train_loss={train_loss:.6f} val_loss={val_loss:.6f} consistency={consistency_loss:.6f} alpha={alpha_display:.3f} lr={lr:.2e}")

        if val_loss < best_high_val:
            best_high_val = val_loss
            torch.save(nnh1.state_dict(), best_nnh1_path)
            torch.save(nnh2.state_dict(), best_nnh2_path)
            if train_alpha and alpha_param is not None:
                best_alpha = float(torch.sigmoid(alpha_param).item())

    # 加载最优高保真权重
    nnh1.load_state_dict(torch.load(best_nnh1_path, map_location=cpu_device))
    nnh2.load_state_dict(torch.load(best_nnh2_path, map_location=cpu_device))

    # 保存最终组件
    torch.save(nnl.state_dict(), os.path.join(MODEL_DIR, 'nnl.pt'))
    torch.save(nnh1.state_dict(), os.path.join(MODEL_DIR, 'nnh1.pt'))
    torch.save(nnh2.state_dict(), os.path.join(MODEL_DIR, 'nnh2.pt'))
    joblib.dump({'alpha': best_alpha, 'train_alpha': bool(train_alpha)}, os.path.join(MODEL_DIR, 'surrogate_mf_meta.joblib'))
    print(f"已保存多保真代理组件至 {MODEL_DIR} (nnl.pt, nnh1.pt, nnh2.pt)")

    history = {
        'low_train': low_train_losses,
        'low_val': low_val_losses,
        'mf_train': mf_train_losses,
        'mf_val': mf_val_losses,
        'consistency': consistency_losses
    }
    return nnl, nnh1, nnh2, best_alpha, history


# ----------------------------
# 主训练流程（含日志与绘图）
# ----------------------------
def train_all(
    low_hidden=(256, 256),
    high_lin_hidden=(64,),
    high_nl_hidden=(128, 128),
    surrogate_low_epochs=200,
    surrogate_high_epochs=400,
    gen_hidden=(256, 256),
    gen_epochs=400,
    batch_size=64,
    surrogate_low_lr=1e-3,
    surrogate_high_lr=5e-4,
    gen_lr=5e-4,
    mf_alpha=0.5,
    mf_train_alpha=False,
):
    """完整训练流程：数据读取 → 代理训练 → 生成器训练 → 日志与绘图 → RF评估"""
    # 加载数据
    X_high_raw, Y_high_raw, X_low_raw, Y_low_raw, input_keys, target_keys = prepare_data_from_csvs(
        high_csv=HIGH_FIDELITY_CSV, low_csv=LOW_FIDELITY_CSV
    )
    n_samples = X_high_raw.shape[0]
    print(f"数据准备完毕：高保真样本 {n_samples}，输入维度 {X_high_raw.shape[1]}，目标维度 {Y_high_raw.shape[1]}")
    print(f"低保真数据样本数：{X_low_raw.shape[0]}")

    # 拟合并保存归一化器
    x_scaler, y_scaler, X_high_s, Y_high_s, X_low_s, Y_low_s = fit_and_save_scalers(X_high_raw, Y_high_raw, X_low_raw, Y_low_raw)

    # 准备训练历史CSV
    history_csv_path = os.path.join(MODEL_DIR, 'training_log.csv')
    csv_f, history_writer = open_history_csv(history_csv_path)
    print(f"训练日志将写入：{history_csv_path}")

    # 在CPU上训练多保真代理
    print("开始在CPU上训练多保真代理 (NNL -> NNH1 + NNH2) ...")
    nnl_cpu, nnh1_cpu, nnh2_cpu, best_alpha, sur_hist = train_surrogate_mf(
        X_high_raw, Y_high_raw,
        X_low_raw=X_low_raw, Y_low_raw=Y_low_raw,
        cpu_device='cpu',
        low_hidden=low_hidden,
        high_lin_hidden=high_lin_hidden,
        high_nl_hidden=high_nl_hidden,
        low_epochs=surrogate_low_epochs,
        high_epochs=surrogate_high_epochs,
        batch_size=batch_size,
        low_lr=surrogate_low_lr,
        high_lr=surrogate_high_lr,
        alpha=mf_alpha,
        train_alpha=mf_train_alpha,
        history_writer=history_writer,
        verbose=True
    )

    # 构建代理包装器并加载已保存的最优权重
    surrogate_mf = SurrogateMF(nnl_cpu, nnh1_cpu, nnh2_cpu, alpha=best_alpha, train_alpha=mf_train_alpha)
    surrogate_mf.nnl.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'nnl.pt'), map_location='cpu'))
    surrogate_mf.nnh1.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'nnh1.pt'), map_location='cpu'))
    surrogate_mf.nnh2.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'nnh2.pt'), map_location='cpu'))

    joblib.dump({'alpha': best_alpha, 'train_alpha': bool(mf_train_alpha)}, os.path.join(MODEL_DIR, 'surrogate_mf_wrapper_meta.joblib'))

    # 生成器准备，将代理移至DEVICE并冻结
    gen = Generator(in_dim=Y_high_s.shape[1], hidden_dims=gen_hidden, out_dim=X_high_s.shape[1], dropout=0.05).to(DEVICE)
    surrogate_mf.to(DEVICE)
    surrogate_mf.eval()
    for p in surrogate_mf.parameters():
        p.requires_grad = False

    opt_gen = torch.optim.Adam(gen.parameters(), lr=gen_lr, weight_decay=1e-6)
    mse = nn.MSELoss()

    # 生成器训练/验证划分（使用归一化后的高保真目标）
    Y_train_gen, Y_val_gen = train_test_split(Y_high_s, test_size=0.2, random_state=RANDOM_SEED)
    Y_train_gen_t = torch.tensor(Y_train_gen, dtype=torch.float32)
    Y_val_gen_t = torch.tensor(Y_val_gen, dtype=torch.float32)
    num_train_gen = Y_train_gen_t.shape[0]

    gen_train_losses = []
    gen_val_losses = []

    print("训练生成器，使其生成的输入经过代理后能匹配给定目标...")
    best_val = float('inf')
    best_epoch = 0
    best_state_path = os.path.join(MODEL_DIR, 'generator_best.pt')
    for ep in range(1, gen_epochs + 1):
        t0 = time.time()
        perm = np.random.permutation(num_train_gen)
        epoch_loss = 0.0
        gen.train()
        for i in range(0, num_train_gen, batch_size):
            idx = perm[i:i + batch_size]
            y_batch = Y_train_gen_t[idx].to(DEVICE)
            gen_out = gen(y_batch)          # 确定性生成归一化X
            pred_y_hat = surrogate_mf(gen_out.to(DEVICE))
            loss = mse(pred_y_hat, y_batch.to(DEVICE))
            opt_gen.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=5.0)
            opt_gen.step()
            epoch_loss += loss.item() * y_batch.size(0)
        epoch_loss /= num_train_gen

        # 验证
        gen.eval()
        with torch.no_grad():
            pred_val = surrogate_mf(gen(Y_val_gen_t.to(DEVICE)))
            val_loss = mse(pred_val, Y_val_gen_t.to(DEVICE)).item()

        lr = float(opt_gen.param_groups[0]['lr'])
        history_writer('generator', ep, epoch_loss, val_loss, lr)

        gen_train_losses.append(epoch_loss)
        gen_val_losses.append(val_loss)

        if ep == 1 or ep % max(1, gen_epochs // 10) == 0 or ep == gen_epochs:
            print(f"[Generator] Epoch {ep}/{gen_epochs} train_loss={epoch_loss:.6f} val_loss={val_loss:.6f} lr={lr:.2e} time={time.time()-t0:.1f}s")

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = ep
            torch.save(gen.state_dict(), best_state_path)

    # 加载最优生成器
    gen.load_state_dict(torch.load(best_state_path, map_location=DEVICE))

    # 保存最终生成器和元信息
    torch.save(gen.state_dict(), os.path.join(MODEL_DIR, 'generator.pt'))
    joblib.dump({'hidden_dims': gen_hidden}, os.path.join(MODEL_DIR, 'generator_meta.joblib'))
    print(f"已保存生成器至 {os.path.join(MODEL_DIR, 'generator.pt')}")

    csv_f.close()

    # ----------------------------
    # 绘图
    # ----------------------------
    plt.rcParams.update(PLOT_STYLE)

    # 1) 代理损失曲线（低保真 + 多保真）
    plt.figure(figsize=(10, 6))
    plt.plot(sur_hist['low_train'], label='低保真训练', color='tab:blue')
    plt.plot(sur_hist['low_val'], label='低保真验证', color='tab:blue', linestyle='--')
    plt.plot(sur_hist['mf_train'], label='多保真训练', color='tab:orange')
    plt.plot(sur_hist['mf_val'], label='多保真验证', color='tab:orange', linestyle='--')
    plt.yscale('log')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.title('代理训练/验证损失')
    plt.grid(True, **GRID_STYLE)
    plt.minorticks_on()
    plt.grid(True, which='minor', linestyle=':', alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(MODEL_DIR, 'surrogate_losses.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"已保存代理损失曲线：{plot_path}")

    # 2) 一致性损失
    plt.figure(figsize=(8, 5))
    plt.plot(sur_hist['consistency'], color='purple', label='consistency_loss')
    plt.yscale('log')
    plt.xlabel('epoch')
    plt.ylabel('mean((out1 - out2)^2)')
    plt.title('高保真分支一致性损失')
    plt.grid(True, **GRID_STYLE)
    plt.minorticks_on()
    plt.grid(True, which='minor', linestyle=':', alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(MODEL_DIR, 'high_branch_consistency.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"已保存一致性损失曲线：{plot_path}")

    # 3) 生成器损失
    plt.figure(figsize=(8, 5))
    plt.plot(gen_train_losses, label='生成器训练', color='tab:green')
    plt.plot(gen_val_losses, label='生成器验证', color='tab:orange', linestyle='--')
    plt.yscale('log')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.title('生成器训练/验证损失')
    plt.grid(True, **GRID_STYLE)
    plt.minorticks_on()
    plt.grid(True, which='minor', linestyle=':', alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(MODEL_DIR, 'generator_losses.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"已保存生成器损失曲线：{plot_path}")

# ----------------------------
# 程序入口
# ----------------------------
if __name__ == "__main__":
    train_all(
        low_hidden=(32, 32, 32),#低精度隐藏层层数
        high_lin_hidden=(16, 32, 16),#高精度线性分支
        high_nl_hidden=(16, 32, 16),#高精度非线性分支
        surrogate_low_epochs=6000,#低精度训练次数
        surrogate_high_epochs=6000,#高精度分支训练次数
        gen_hidden=(32, 64, 32),#生成器隐藏层
        gen_epochs=10000,#生成器训练次数
        batch_size=16,
        surrogate_low_lr=3e-5,#低精度学习率
        surrogate_high_lr=3e-5,#高精度部分学习率
        gen_lr=2e-5,#生成模型学习率
        mf_alpha=0.92,
        mf_train_alpha=True,
    )