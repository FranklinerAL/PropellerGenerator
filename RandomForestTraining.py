#!/usr/bin/env python3
"""
train_geom_curves_rf.py
训练随机森林回归器，将 (D, 实度, Ib) 映射到 (c/R 曲线) 和 (beta 曲线)。
输入 CSV 所有序列数值有效，并且 'D' 列存在。
输出训练好的模型和归一化器到指定目录。
所有运行参数通过下面的常量集中配置。
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import joblib

# ============================================================
#所有可配置参数集中在此，修改后直接运行即可
# ============================================================
GEOM_SUMMARY_PATH = 'geom_summary.csv'  # 输入 CSV 路径
OUT_DIR = 'models'                      # 模型输出目录
GRID_POINTS = None                      # 统一插值网格点数，None 则自动推断最大长度
CV = 4                                  # GridSearchCV 交叉验证折数
# ============================================================


# ----------------------------
# 将逗号分隔的数值字符串转换为 numpy 数组
# ----------------------------
def parse_seq_column(s):
    """解析逗号分隔的数值序列，返回浮点数组。"""
    if isinstance(s, (list, np.ndarray)):
        return np.asarray(s, dtype=float)
    parts = [p.strip() for p in str(s).split(',') if p.strip() != '']
    return np.array(parts, dtype=float)


# ----------------------------
# 推断统一的 r/R 网格：若所有序列相同则直接使用，否则生成线性均匀网格
# ----------------------------
def infer_common_grid(r_lists, grid_points=None):
    """在所有 r/R 序列中找出公共网格，假设至少存在一个有效序列。"""
    cleaned = [r for r in r_lists if r is not None and len(r) > 0]
    first = cleaned[0]
    if all(len(r) == len(first) and np.allclose(r, first) for r in cleaned[1:]):
        return first.copy()
    rmin = float(min(r.min() for r in cleaned))
    rmax = float(max(r.max() for r in cleaned))
    n_points = grid_points if grid_points else max(len(r) for r in cleaned)
    return np.linspace(rmin, rmax, int(n_points))


# ----------------------------
# 将原始 (x_orig, y_orig) 插值到目标网格 x_grid，边界外采用边缘值填充
# ----------------------------
def interp_to_grid(x_orig, y_orig, x_grid):
    """一维线性插值，假设 x_orig 和 y_orig 均无 NaN 且已排序。"""
    sort_idx = np.argsort(x_orig)
    x_sorted = np.asarray(x_orig)[sort_idx]
    y_sorted = np.asarray(y_orig)[sort_idx]
    return np.interp(x_grid, x_sorted, y_sorted, left=y_sorted[0], right=y_sorted[-1])


# ----------------------------
# 从几何汇总 CSV 构建特征矩阵 X 与目标矩阵 Yc, Yb，同时返回统一 r/R 网格
# ----------------------------
def build_dataset_from_geom_summary(path, grid_points=None):
    """
    读取 CSV，插值所有曲线到统一 r/R 网格，组装训练数据。
    CSV 包含列：BladeName, Solidity, Ib, r/R, c/R, beta，数据完整无缺失。
    """
    df = pd.read_csv(path)

    r_lists = [parse_seq_column(row['r/R']) for _, row in df.iterrows()]
    c_lists = [parse_seq_column(row['c/R']) for _, row in df.iterrows()]
    b_lists = [parse_seq_column(row['beta']) for _, row in df.iterrows()]

    r_grid = infer_common_grid(r_lists, grid_points)

    X_rows = []
    Yc_rows = []
    Yb_rows = []
    blade_names = []

    for i, row in df.iterrows():
        if 'D' in df.columns:
            D_val = float(row['D'])
        else:
            m = re.search(r'\d+(?:\.\d+)?', str(row['BladeName']))
            D_val = float(m.group()) if m else 0.0

        solidity = float(row['Solidity'])
        ib = float(row['Ib'])

        c_interp = interp_to_grid(r_lists[i], c_lists[i], r_grid)
        b_interp = interp_to_grid(r_lists[i], b_lists[i], r_grid)

        X_rows.append([D_val, solidity, ib])
        Yc_rows.append(c_interp)
        Yb_rows.append(b_interp)
        blade_names.append(row['BladeName'])

    X = np.vstack(X_rows).astype(float)
    Yc = np.vstack(Yc_rows).astype(float)
    Yb = np.vstack(Yb_rows).astype(float)
    return X, Yc, Yb, r_grid, blade_names


# ----------------------------
# 训练与保存模型（包含网格搜索和留出验证）
# ----------------------------
def train_and_save_models(X, Yc, Yb, r_grid, out_dir, cv=4):
    """
    用 StandardScaler 归一化特征，通过 GridSearchCV 训练两个随机森林（多输出），
    保存最优模型及元数据到 out_dir。
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    param_grid = {
        'n_estimators': [100, 200, 400, 800],
        'max_depth': [8, 12, 20, 30, None],
        'min_samples_leaf': [1, 2, 4, 8],
        'min_samples_split': [2, 5, 10],
        'max_features': ['sqrt', 'log2', 0.3, 0.5, 0.7]
    }

    # 训练 c/R 模型
    print("训练 c/R 随机森林（多输出）...")
    rf_c = RandomForestRegressor(random_state=42, n_jobs=-1)
    gs_c = GridSearchCV(rf_c, param_grid, cv=cv, scoring='neg_mean_squared_error',
                        n_jobs=1, verbose=1)
    gs_c.fit(X_scaled, Yc)
    best_c = gs_c.best_estimator_
    print("c/R 最佳参数:", gs_c.best_params_)
    _, Xte, _, Ycte = train_test_split(X_scaled, Yc, test_size=0.2, random_state=42)
    pred_c = best_c.predict(Xte)
    print("c/R 留出集 MSE:", mean_squared_error(Ycte, pred_c))

    # 训练 beta 模型
    print("训练 beta 随机森林（多输出）...")
    rf_b = RandomForestRegressor(random_state=42, n_jobs=-1)
    gs_b = GridSearchCV(rf_b, param_grid, cv=cv, scoring='neg_mean_squared_error',
                        n_jobs=1, verbose=1)
    gs_b.fit(X_scaled, Yb)
    best_b = gs_b.best_estimator_
    print("beta 最佳参数:", gs_b.best_params_)
    _, Xte_b, _, Ybte = train_test_split(X_scaled, Yb, test_size=0.2, random_state=42)
    pred_b = best_b.predict(Xte_b)
    print("beta 留出集 MSE:", mean_squared_error(Ybte, pred_b))

    # 保存模型与辅助数据
    joblib.dump(best_c, Path(out_dir) / 'cR_model.joblib')
    joblib.dump(best_b, Path(out_dir) / 'beta_model.joblib')
    joblib.dump(scaler, Path(out_dir) / 'scaler.joblib')
    joblib.dump({'r_grid': r_grid.tolist()}, Path(out_dir) / 'geom_grid.joblib')
    print("模型与元数据已保存至:", out_dir)
    return best_c, best_b


# ----------------------------
# 主流程：直接使用常量运行训练
# ----------------------------
def main():
    geom_path = Path(GEOM_SUMMARY_PATH)
    print("从汇总文件构建数据集...")
    X, Yc, Yb, r_grid, blade_names = build_dataset_from_geom_summary(
        geom_path, grid_points=GRID_POINTS)
    print(f"样本数: {X.shape[0]}，网格点数: {len(r_grid)}")

    train_and_save_models(X, Yc, Yb, r_grid, OUT_DIR, cv=CV)


if __name__ == '__main__':
    main()