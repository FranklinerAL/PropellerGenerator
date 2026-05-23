#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TandemNetwork.py
封装生成流程：根据目标推力 T (N) 和扭矩 Q (N·m)，
在允许范围内采样效率 eta，用生成器产生桨叶参数，
经过候选扩展和代理模型评估选出最优方案，并导出 STL 与几何曲线图。
"""
import os
from pathlib import Path
import joblib
import numpy as np
import torch
from datetime import datetime

# 生成器与代理模型模块
import TandemNetworkModule as genmod
# STL 构建函数
from ParaToSTL import build_blade_mesh, assemble_propeller, create_hub, combine_prop_and_hub

DEVICE = 'cpu'

# 可调参数
ETA_MIN = 0.2
ETA_MAX = 0.6
SCORE_TOL = 0.1
MAX_ETA_TRIES = 10

# ----------------------------
# 生成与评估流程 (含日志与绘图)
# ----------------------------
def generate_and_export(T, Q, eta, D, n, hub_height=None, skew_factor=0.25,
                        models_dir='./models', geom_models_dir='./models',
                        out_dir='generated_stl', plot_out_dir='plots'):
    """
    主入口：给定目标性能 T, Q，自动采样效率并迭代生成桨叶几何参数，
    通过代理模型评分选出最优候选，最后生成几何曲线图与 STL 文件。

    参数:
        T, Q : 目标推力(N) 与 扭矩(N·m)
        eta : 忽略，内部会在 [ETA_MIN, ETA_MAX] 内随机采样
        D : 直径(inch)，可选固定值
        n : 转速(rpm)，可选固定值
        hub_height : 桨毂高度(m)，None 则自动计算
        skew_factor : 偏斜因子
        models_dir : 存放 scaler 和模型文件的目录
        geom_models_dir : 几何代理模型目录
        out_dir : STL 输出目录
        plot_out_dir : 曲线图输出目录

    返回:
        dict: {
            'best_X': {B, D, P, N, Solidity, Ib},
            'predicted_Y': {T, Q, eta},
            'plot_path': 曲线图路径 (或 None),
            'stl_path': STL 路径 (或 None),
            'stl_error': STL 生成错误信息 (或 None),
            'surrogate_info': 代理模型信息,
            'details': 诊断信息 (得分、尝试次数等)
        }
    """
    models_dir = os.path.abspath(models_dir)

    # 加载归一化器
    x_scaler = joblib.load(os.path.join(models_dir, 'x_scaler.joblib'))
    y_scaler = joblib.load(os.path.join(models_dir, 'y_scaler.joblib'))

    # 加载生成器模型
    gen_meta_path = os.path.join(models_dir, 'generator_meta.joblib')
    gen_meta = joblib.load(gen_meta_path) if os.path.exists(gen_meta_path) else None
    gen = genmod.load_model_state(genmod.Generator,
                                  os.path.join(models_dir, 'generator.pt'),
                                  device=DEVICE, meta=gen_meta)

    # 加载代理模型：多精度组件
    nnl_path = os.path.join(models_dir, 'nnl.pt')
    nnh1_path = os.path.join(models_dir, 'nnh1.pt')
    nnh2_path = os.path.join(models_dir, 'nnh2.pt')
    # 加载三个子网络
    nnl = genmod.load_model_state(genmod.LowFidelityNet, nnl_path, device=DEVICE)
    nnh1 = genmod.load_model_state(genmod.HighFidelityLinear, nnh1_path, device=DEVICE)
    nnh2 = genmod.load_model_state(genmod.HighFidelityNonLinear, nnh2_path, device=DEVICE)
    # 读取元数据获取 alpha 参数
    meta_path = os.path.join(models_dir, 'surrogate_mf_wrapper_meta.joblib')
    meta = joblib.load(meta_path)
    train_alpha = meta['train_alpha']  # 直接取值，假设存在
    alpha_val = meta['alpha']

    # 组装多精度代理模型
    surrogate = genmod.SurrogateMF(nnl, nnh1, nnh2, alpha=alpha_val, train_alpha=train_alpha)
    surrogate_info = {
        'type': 'multi-fidelity',
        'train_alpha': train_alpha,
        'alpha': surrogate.get_alpha()
    }

    surrogate.to(DEVICE)
    surrogate.eval()
    for p in surrogate.parameters():
        p.requires_grad = False

    # 初始化最优候选记录
    chosen_best_raw = None
    chosen_best_y_hat_raw = None
    chosen_best_y_hat_norm = None
    chosen_best_score = float('inf')
    chosen_rounded = None
    attempts_done = 0
    accepted = False
    fixed_D = float(D) if D is not None else None
    fixed_N = float(n) if n is not None else None

    # 尝试循环：每次采样新的 eta，直到得分满足容差或达到最大尝试次数
    for attempt in range(1, MAX_ETA_TRIES + 1):
        eta_sample = np.random.uniform(ETA_MIN, ETA_MAX)
        print(f"[尝试 {attempt}] 采样 eta = {eta_sample:.6f}")

        # 构造归一化目标向量
        Y = np.array([[T, Q, eta_sample]], dtype=float)
        Y_norm = y_scaler.transform(Y)
        Y_t = torch.tensor(Y_norm, dtype=torch.float32, device=DEVICE)

        # 生成器前向传播 -> 设计变量
        with torch.no_grad():
            X_out_norm = gen(Y_t).cpu().numpy()
        X_out_raw = x_scaler.inverse_transform(X_out_norm).flatten()  # [B,D,P,N,Solidity,Ib]

        # 圆整：叶片数、转速取整，直径和螺距保留 0.5 精度
        rounded = np.array([
            round(X_out_raw[0]),                   # B
            round(X_out_raw[1] * 2.0) / 2.0,       # D (inch)
            round(X_out_raw[2] * 2.0) / 2.0,       # P (inch)
            round(X_out_raw[3]),                   # N (rpm)
            X_out_raw[4],                          # Solidity
            X_out_raw[5]                           # Ib
        ])

        # 根据圆整结果扩展候选集（考虑固定 D/N 约束）
        candidates = genmod.expand_candidates_from_rounded(rounded, fixed_D=fixed_D, fixed_N=fixed_N)
        cand_list = []
        for c in candidates:
            if isinstance(c, dict):
                arr = np.array([c['B'], c['D'], c['P'], c['N'], c['Solidity'], c['Ib']])
            else:
                arr = np.asarray(c, dtype=float)
            cand_list.append(arr)
        X_c_raw = np.vstack(cand_list)

        # 过滤非数值候选
        valid_mask = np.all(np.isfinite(X_c_raw), axis=1)
        X_c_valid = X_c_raw[valid_mask]

        # 归一化候选并批量预测
        X_c_norm = x_scaler.transform(X_c_valid)
        Xc_t = torch.tensor(X_c_norm, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            Yc_hat_norm = surrogate(Xc_t).cpu().numpy()
        Yc_hat_raw = y_scaler.inverse_transform(Yc_hat_norm)

        # 计算每个候选的得分：推力与扭矩相对误差绝对值之和
        Tc = Yc_hat_raw[:, 0]
        Qc = Yc_hat_raw[:, 1]
        eps = 1e-8
        denom_T = max(abs(T), eps)
        denom_Q = max(abs(Q), eps)
        scores = np.abs((Tc - T) / denom_T) + np.abs((Qc - Q) / denom_Q)
        best_idx = np.argmin(scores)
        best_score = scores[best_idx]

        # 记录本次最优候选
        chosen_best_raw = X_c_valid[best_idx].copy()
        chosen_best_y_hat_raw = Yc_hat_raw[best_idx].copy()
        chosen_best_y_hat_norm = Yc_hat_norm[best_idx:best_idx+1].copy()
        chosen_best_score = best_score
        chosen_rounded = rounded.copy()
        attempts_done = attempt

        print(f"[尝试 {attempt}] 采样 eta = {eta_sample:.6f}, 最优得分 = {best_score:.6f}")

        if best_score <= SCORE_TOL:
            accepted = True
            break
        # 否则继续下一次尝试；若已达最大次数，自然退出循环并接受最后一次结果

    # 构造输出参数字典
    input_keys = ['B', 'D', 'P', 'N', 'Solidity', 'Ib']
    best_X = dict(zip(input_keys, chosen_best_raw.tolist()))
    predicted_Y = dict(zip(['T', 'Q', 'eta'], chosen_best_y_hat_raw.tolist()))

    # ---------- 几何曲线预测与绘图 ----------
    # 加载几何代理模型并预测径向分布
    geom_scaler, cR_model, beta_model, r_grid = genmod.load_geom_models(geom_models_dir)
    c_pred, b_pred = genmod.predict_geom_curves_from_features(
        chosen_best_raw[1], chosen_best_raw[4], chosen_best_raw[5],
        geom_scaler, cR_model, beta_model
    )
    plot_path = genmod.plot_curves_and_save(
        blade_name=str(chosen_best_raw.tolist()),
        r_grid=r_grid,
        c_pred=c_pred,
        b_pred=b_pred,
        out_dir=plot_out_dir
    )

    # ---------- STL 网格生成与导出 ----------
    D_m = chosen_best_raw[1] * 0.0254           # 直径转换为米
    R_val = D_m / 2.0
    # 将无量纲分布转为物理尺寸
    r_over_R_use = np.asarray(r_grid)
    c_over_R_use = np.asarray(c_pred)
    beta_deg_use = np.asarray(b_pred)
    r_phys = r_over_R_use * R_val
    c_phys = c_over_R_use * R_val

    hub_radius = max(0.4 * np.min(r_phys), 0.001)
    hub_height_val = hub_height if hub_height is not None else 0.08 * D_m

    # 构建叶片网格并装配螺旋桨与桨毂
    blade_mesh = build_blade_mesh(r_phys, c_phys, beta_deg_use,
                                  chord_template_points=160, thickness_ratio=0.3,
                                  hub_radius=hub_radius, blend_fraction=0.12,
                                  skew_factor=skew_factor)
    B_i = int(max(1, round(chosen_best_raw[0])))
    prop_mesh = assemble_propeller(blade_mesh, B=B_i)
    hub_mesh = create_hub(hub_radius=hub_radius, hub_height=hub_height_val, sections=128)
    final_mesh = combine_prop_and_hub(prop_mesh, hub_mesh,
                                      snap_tol=max(0.02 * np.mean(c_phys), 0.005 * D_m))

    # 保存 STL 文件
    outp = Path(out_dir)
    outp.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    safe_name = f"gen_B{B_i}_D{D_m:.4f}_N{int(chosen_best_raw[3])}_{ts}.stl"
    stl_path = str(outp / safe_name)
    final_mesh.export(stl_path)
    stl_err = None   # 假设导出无错误

    # 汇总过程信息
    details = {
        'rounded': chosen_rounded.tolist(),
        'fixed_D': fixed_D,
        'fixed_N': fixed_N,
        'score': float(chosen_best_score),
        'attempts': attempts_done,
        'accepted': accepted
    }
    result = {
        'best_X': best_X,
        'predicted_Y': predicted_Y,
        'plot_path': plot_path,
        'stl_path': stl_path,
        'stl_error': stl_err,
        'surrogate_info': surrogate_info,
        'details': details
    }
    return result


# 示例用法
if __name__ == '__main__':
    T = 1.5
    Q = 0.033
    eta = 0.328   # 将被内部采样值替代
    D = 9.5
    n = 5087
    out = generate_and_export(T, Q, eta, D, n, models_dir='./models')
    print("结果:", out)