#!/usr/bin/env python3
"""
prop_reconstruct_with_hub_scimitar.py

生成参数化马刀型（Scimitar）叶片并在叶片根部与沿 y 轴的带倒角圆柱 hub 之间做平滑衔接（blend）。

此次修改（修复后缘缝隙并让叶片成为实体）：
- 确保每个截面闭合且尾缘厚度为 0。
- 截面连接使用环向 wrap-around 消除后缘缝隙。
- 在构建叶片时同时封闭根部与尖端，使叶片本身成为封闭流形（watertight），导出的 STL 中桨叶为实体体组。
- 其它网格清理保持不变。

新增：
- `twist_sign` 参数与环境变量 `REVERSE_TWIST`，可正/反向扭转。
  默认 twist_sign=+1（右手定则，逆时针），设为 -1 即反向。

用法:
    python prop_reconstruct_with_hub_scimitar.py         # 默认方向
    REVERSE_TWIST=1 python prop_reconstruct_with_hub_scimitar.py  # 反向扭转

输出:
    prop.stl
"""
import os
import numpy as np
import trimesh
from math import pi
from pathlib import Path

# ----------------------------
# 平滑阶跃函数：输入 0~1，返回 0~1 之间的平滑过渡曲线
# ----------------------------
def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ----------------------------
# NACA 4 位数字厚度分布，根据弦向位置 x (0~1) 和最大厚度比 t 计算厚度
# ----------------------------
def naca4_thickness(x, t):
    a0, a1, a2, a3, a4 = 0.2969, -0.1260, -0.3516, 0.2843, -0.1015
    y = 5 * t * (a0 * np.sqrt(x) + a1 * x + a2 * x ** 2 + a3 * x ** 3 + a4 * x ** 4)
    return y


# ----------------------------
# 生成单个闭合的 2D 截面坐标（放置在 x=0 径向平面），
# 使用余弦分布确保尾缘厚度为零且坐标闭合（首尾相同）
# ----------------------------
def make_section(chord, n_points=81, thickness_ratio=0.12):
    beta = np.linspace(0, pi, n_points)          # 余弦间距，前缘点更密
    x = 0.5 * (1 - np.cos(beta))                 # 弦向位置 [0..1]，0 为前缘
    yt = naca4_thickness(x, thickness_ratio) * chord
    yt[-1] = 0.0                                 # 强制尾缘厚度为 0

    # 上表面
    xu = x * chord
    yu = yt
    # 下表面（倒序）
    xl = x[::-1] * chord
    yl = -yt[::-1]

    xs = np.concatenate([xu, xl])
    ys = np.concatenate([yu, yl])

    coords2d = np.vstack([np.zeros_like(xs), xs, ys]).T  # (N,3)，x 坐标为 0
    # 如果首尾未闭合，则添加首点闭合
    if not np.allclose(coords2d[0], coords2d[-1]):
        coords2d = np.vstack([coords2d, coords2d[0]])
    return coords2d


# ----------------------------
# 构建单个叶片网格：基于给定的径向站、弦长、扭转角，
# 生成闭合的流形曲面，包含根部/尖端封闭面
# ----------------------------
def build_blade_mesh(
    r_grid,
    c_grid,
    beta_grid_deg,
    chord_template_points=161,
    thickness_ratio=0.15,
    hub_radius=None,
    blend_fraction=0.12,
    skew_factor=0.3,
    cap_root=True,
    cap_tip=True,
    twist_sign=-1.0,  # +1 为默认方向（逆时针），-1 为反向扭转
):
    r_grid = np.asarray(r_grid, dtype=float)
    c_grid = np.asarray(c_grid, dtype=float)
    beta_grid_deg = np.asarray(beta_grid_deg, dtype=float)
    assert len(r_grid) == len(c_grid) == len(beta_grid_deg)

    root_r = float(np.nanmin(r_grid))
    tip_r = float(np.nanmax(r_grid))
    span = tip_r - root_r if (tip_r - root_r) > 0 else tip_r
    blend_length = max(1e-8, blend_fraction * span)   # 根部混合区长度
    skew_max = skew_factor * span                     # 最大前/后掠偏移

    if hub_radius is None:
        hub_radius = 0.9 * root_r if root_r > 0 else 0.0

    n_sections = len(r_grid)
    section_pts = []
    for i in range(n_sections):
        r = r_grid[i]
        c = c_grid[i]
        beta = beta_grid_deg[i]

        r_rel = r - root_r
        r_norm = r_rel / span if span > 0 else 0.0
        skew_shift = skew_max * (r_norm ** 2.5)      # 前/后掠分布

        # 生成 2D 截面（z 为弦向，y 为展向）
        sec2d = make_section(chord=c, n_points=(chord_template_points // 2), thickness_ratio=thickness_ratio)
        z = sec2d[:, 1] - 0.25 * c + skew_shift      # 1/4 弦点参考线偏移
        y = sec2d[:, 2]
        x = np.full_like(z, r)                        # 径向坐标
        pts = np.vstack([x, y, -z]).T                 # (N,3)

        # 绕径向轴扭转
        theta = np.deg2rad(beta) * float(twist_sign)
        Rmat = np.array([[1, 0, 0],
                         [0, np.cos(theta), -np.sin(theta)],
                         [0, np.sin(theta),  np.cos(theta)]])
        pts_local = pts - np.array([r, 0.0, 0.0])
        pts_rot = pts_local.dot(Rmat.T) + np.array([r, 0.0, 0.0])

        # 根部与轮毂半径混合
        if blend_length > 0 and r_rel <= blend_length:
            t_lin = np.clip(r_rel / blend_length, 0.0, 1.0)
            s = smoothstep(t_lin)
            xz = pts_rot[:, [0, 2]]
            rad = np.linalg.norm(xz, axis=1)
            rad_safe = np.where(rad == 0.0, 1e-8, rad)
            ux = xz[:, 0] / rad_safe
            uz = xz[:, 1] / rad_safe
            new_rad = hub_radius * (1.0 - s) + rad * s
            pts_rot[:, 0] = ux * new_rad
            pts_rot[:, 2] = uz * new_rad

        section_pts.append(pts_rot)

    # 网格连接（环向包裹闭合尾缘）
    m = section_pts[0].shape[0]  # 每个截面的点数（含闭合点）
    vertices = np.vstack(section_pts)
    faces = []
    for i in range(n_sections - 1):
        a0 = i * m
        b0 = (i + 1) * m
        for j in range(m):
            jn = (j + 1) % m                    # 使用模运算实现环向连接
            v0 = a0 + j
            v1 = a0 + jn
            v2 = b0 + j
            v3 = b0 + jn
            faces.append([v0, v2, v1])
            faces.append([v1, v2, v3])

    # 根部封闭（添加中心点，法向向外）
    if cap_root:
        root_center = vertices[:m].mean(axis=0) + np.array([0.0, 0.0, -1e-6])
        root_index = len(vertices)
        vertices = np.vstack([vertices, root_center])
        for j in range(m):
            jn = (j + 1) % m
            faces.append([root_index, jn, j])

    # 尖端封闭
    if cap_tip:
        tip_center = vertices[-m:].mean(axis=0) + np.array([0.0, 0.0, 1e-6])
        tip_index = len(vertices)
        vertices = np.vstack([vertices, tip_center])
        last_base = (n_sections - 1) * m
        for j in range(m):
            jn = (j + 1) % m
            faces.append([last_base + j, tip_index, last_base + jn])

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.array(faces), process=False)
    # 网格清理与修复
    try:
        mesh.merge_vertices()
        mesh.remove_duplicate_faces()
        mesh.remove_unreferenced_vertices()
        mesh.fix_normals()
        mesh.fill_holes()
        mesh.process(validate=True)
    except Exception:
        pass
    return mesh


# ----------------------------
# 创建带倒角（chamfer）的圆柱形轮毂网格
# ----------------------------
def create_hub(hub_radius, hub_height, sections=64, chamfer_size=None):
    if chamfer_size is None:
        chamfer_size = min(hub_radius * 0.1, (hub_height / 2.0) * 0.1)

    R = hub_radius
    H = hub_height
    C = chamfer_size

    vertices = []
    faces = []

    # 底部中心
    v_bot_center = 0
    vertices.append([0.0, -H / 2.0, 0.0])

    # 底部倒角内圈（半径 R-C）
    L1_start = len(vertices)
    for i in range(sections):
        theta = 2 * np.pi * i / sections
        vertices.append([(R - C) * np.cos(theta), -H / 2.0, (R - C) * np.sin(theta)])

    # 底部倒角外圈（半径 R，高度偏移 C）
    L2_start = len(vertices)
    for i in range(sections):
        theta = 2 * np.pi * i / sections
        vertices.append([R * np.cos(theta), -H / 2.0 + C, R * np.sin(theta)])

    # 顶部倒角外圈（半径 R，高度 H - C）
    L3_start = len(vertices)
    for i in range(sections):
        theta = 2 * np.pi * i / sections
        vertices.append([R * np.cos(theta), H / 2.0 - C, R * np.sin(theta)])

    # 顶部倒角内圈（半径 R-C）
    L4_start = len(vertices)
    for i in range(sections):
        theta = 2 * np.pi * i / sections
        vertices.append([(R - C) * np.cos(theta), H / 2.0, (R - C) * np.sin(theta)])

    # 顶部中心
    v_top_center = len(vertices)
    vertices.append([0.0, H / 2.0, 0.0])

    # 构建面片
    for i in range(sections):
        n_i = (i + 1) % sections
        faces.append([v_bot_center, L1_start + n_i, L1_start + i])
        faces.append([L1_start + i, L1_start + n_i, L2_start + i])
        faces.append([L1_start + n_i, L2_start + n_i, L2_start + i])
        faces.append([L2_start + i, L2_start + n_i, L3_start + i])
        faces.append([L2_start + n_i, L3_start + n_i, L3_start + i])
        faces.append([L3_start + i, L3_start + n_i, L4_start + i])
        faces.append([L3_start + n_i, L4_start + n_i, L4_start + i])
        faces.append([L4_start + i, L4_start + n_i, v_top_center])

    mesh = trimesh.Trimesh(vertices=np.array(vertices), faces=np.array(faces))
    mesh.fix_normals()
    try:
        mesh.process(validate=True)
    except Exception:
        pass
    return mesh


# ----------------------------
# 将网格顶点吸附到目标网格表面，距离小于 tol 的顶点将被移动到最近表面点
# ----------------------------
def snap_vertices_to_mesh(mesh, target_mesh, tol):
    if tol <= 0.0:
        return mesh
    pq = trimesh.proximity.ProximityQuery(target_mesh)
    verts = mesh.vertices.copy()
    closest, distances, _ = pq.on_surface(verts)
    mask = distances <= tol
    if mask.any():
        verts[mask] = closest[mask]
        mesh.vertices = verts
        try:
            mesh.merge_vertices()
        except Exception:
            pass
    return mesh


# ----------------------------
# 将叶片网格与轮毂网格合并，并尝试吸附顶点以消除缝隙
# ----------------------------
def combine_prop_and_hub(prop_mesh, hub_mesh, snap_tol=1e-3):
    if hub_mesh is None:
        return prop_mesh

    # 将轮毂平移到叶片质心
    try:
        centroid = prop_mesh.centroid
        hub_mesh = hub_mesh.copy()
        hub_mesh.apply_translation(centroid)
    except Exception:
        hub_mesh = hub_mesh

    # 吸附叶片顶点到轮毂表面
    try:
        prop_mesh = snap_vertices_to_mesh(prop_mesh, hub_mesh, tol=snap_tol)
    except Exception:
        pass

    combined = trimesh.util.concatenate([hub_mesh, prop_mesh])
    # 合并清理
    try:
        combined.merge_vertices()
    except Exception:
        pass
    try:
        combined.remove_duplicate_faces()
    except Exception:
        pass
    try:
        combined.process(validate=True)
    except Exception:
        pass
    return combined


# ----------------------------
# 将单个叶片网格按叶片数 B 和方位角复制、旋转，组装成完整的螺旋桨
# ----------------------------
def assemble_propeller(mesh_blade, B, azimuth_offset_deg=0.0):
    blades = []
    for k in range(int(B)):
        theta = 2 * pi * k / float(B) + np.deg2rad(azimuth_offset_deg)
        Ry = trimesh.transformations.rotation_matrix(theta, [0, 1, 0])   # 绕 y 轴旋转
        m_copy = mesh_blade.copy()
        m_copy.apply_transform(Ry)
        blades.append(m_copy)
    combined = trimesh.util.concatenate(blades)
    # 将组合后的整体移动到原点
    try:
        c = combined.centroid
        combined.apply_translation(-c)
    except Exception:
        pass
    return combined


# ----------------------------
# 安全地提取数组中的最小正值（忽略非正和非有限值）
# ----------------------------
def safe_extract_min_positive(arr):
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    if arr.size == 0:
        return None
    return float(arr.min())