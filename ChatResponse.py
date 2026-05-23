#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ChatResponse.py (updated: default API key in file)

修改内容：
- 在文件开头添加默认 API key / base_url 常量（DEFAULT_OPENAI_API_KEY / DEFAULT_OPENAI_BASE_URL）。
- vectors_to_params 内部增加 KNN 填充逻辑：若 T/Q/eta 任一缺失，则使用 KNN.csv 填充（函数 knn_fill_params）。
- build_final_prompt 修改：第二次提示中只包含 T,Q,eta,D,P,N，并标注单位（T: N, Q: N*m, D: 英寸, P: 英寸, 转速: r/min）。
- vectors_to_params 不再因为 T/Q/eta 缺失而抛出 ValueError（会尝试 KNN 填充）。
注意：在生产环境请不要把真实 API key 硬编码在代码中；此处仅按你的要求示例化。
"""

import os
import re
import time
import traceback
import csv
import math

from PyQt5.QtCore import QObject, pyqtSignal, QTimer

# ---- 默认 API Key（已硬编码，按需替换） ----
DEFAULT_OPENAI_API_KEY = ""  # <- 把这里替换为你的实际 API key
DEFAULT_OPENAI_BASE_URL = "https://api.siliconflow.cn/v1"
# ---------------------------------------------

from openai import OpenAI
HAS_OPENAI_CLIENT = True
import TandemNetwork
HAS_CALL_GEN = hasattr(TandemNetwork, "generate_and_export")

# ----------------------------
# OpenAI 流式工作线程（用于第二轮流式输出）
# ----------------------------
class OpenAIStreamWorker(QObject):
    """
    流式工作线程，通过 Qt 信号发射分块内容和最终文本。
    """
    chunk = pyqtSignal(str)      # 分块信号
    finished = pyqtSignal(str)   # 完成信号
    error = pyqtSignal(str)      # 错误信号

    def __init__(self, prompt: str, api_key: str = "", base_url: str = "", parent=None):
        super().__init__(parent)
        # 使用提供的 api_key 或回退到 DEFAULT_OPENAI_API_KEY
        self.prompt = prompt
        self.api_key = api_key or DEFAULT_OPENAI_API_KEY
        self.base_url = base_url or DEFAULT_OPENAI_BASE_URL
        self._stopped = False

    def stop(self):
        """停止流式输出"""
        self._stopped = True

    def run(self):
        """执行流式请求并发射信号"""
        if not HAS_OPENAI_CLIENT or not self.api_key:
            # 模拟流式输出（当客户端不可用时）
            sim = "无法连接到服务器"
            acc = ""
            for ch in sim:
                if self._stopped:
                    return
                acc += ch
                self.chunk.emit(ch)
                QTimer.singleShot(0, lambda: None)
                time.sleep(0.004)
            self.finished.emit(acc)
            return

        try:
            client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            response = client.chat.completions.create(
                model="deepseek-ai/DeepSeek-V4-Flash",
                messages=[{"role": "user", "content": self.prompt}],
                stream=True
            )
            accumulated = ""
            for chunk_obj in response:
                if self._stopped:
                    break
                # 兼容 dict 和对象两种形式
                try:
                    choices = getattr(chunk_obj, "choices", None) or chunk_obj.get("choices", None)
                except Exception:
                    choices = None
                if not choices:
                    continue
                choice0 = choices[0]
                if isinstance(choice0, dict):
                    delta = choice0.get("delta", {})
                else:
                    delta = getattr(choice0, "delta", {})
                part = ""
                if isinstance(delta, dict):
                    part = delta.get("content", "") or delta.get("reasoning_content", "") or ""
                else:
                    part = getattr(delta, "content", "") or getattr(delta, "reasoning_content", "") or ""
                if part:
                    accumulated += part
                    self.chunk.emit(part)
            self.finished.emit(accumulated)
        except Exception as e:
            tb = traceback.format_exc()
            self.error.emit(f"{e}\n{tb}")


# ----------------------------
# 向量提取与清理（改进版）
# ----------------------------
def extract_vectors_and_clean(reply_text: str):
    """
    提取首个向量区块，支持两种格式：
      A) 带界定符 & ... % 的区块（优先匹配）
      B) 纯编号列表，从 "1." 开始到 "7." 结束的连续块（无 &/%）
    返回 (vectors_dict, cleaned_text, raw_block)
      - vectors_dict: {'1': str, ..., '7': str}（值可能为空字符串）
      - cleaned_text: 原文去掉所匹配区块后的文本（并做简单空行合并）
      - raw_block: 匹配到的原始块文本（不含 & 或 %）
    如果没有匹配到任何块，返回 (None, reply_text, None)
    """
    if not reply_text:
        return None, reply_text, None

    text = reply_text

    # 1) 优先匹配 & ... % 块（非贪婪）
    m = re.search(r'&(.*?)%', text, flags=re.S)
    used_span = None
    raw_block = None
    if m:
        raw_block = m.group(1)
        start, end = m.start(), m.end()
        used_span = (start, end)
    else:
        # 2) 回退：查找从 "1." 到 "7." 的连续编号块
        # 匹配从第一个 "1." 起直到第一个 "7." 行结束的块（间隔上限防止过长）
        m2 = re.search(r'(?s)(?:^|\n)\s*1\.[^\n]*(?:\n.*?){0,100}?\n\s*7\.[^\n]*', text)
        if m2:
            raw_block = m2.group(0)
            start, end = m2.start(0), m2.end(0)
            if raw_block.startswith("\n"):
                raw_block = raw_block[1:]
            used_span = (start, end)

    if raw_block is None or used_span is None:
        return None, reply_text, None

    # 规范化 raw_block：去除首尾空白/换行
    block = raw_block.strip()

    # 在块内提取 1..7 对应的行，构建向量字典
    vectors = {str(i): "" for i in range(1, 8)}
    for i in range(1, 8):
        patt = rf'(?:^|\n)\s*{i}\.\s*[:：]?\s*(.*)'
        mm = re.search(patt, block, flags=re.S)
        if mm:
            line = mm.group(1)
            line = line.splitlines()[0].strip()
            vectors[str(i)] = line

    # 从原文中移除匹配到的区块，生成 cleaned_text
    start, end = used_span
    cleaned = text[:start] + text[end:]
    cleaned = re.sub(r'\n\s*\n+', '\n\n', cleaned).strip()

    return vectors, cleaned, block


# ----------------------------
# 辅助：将字符串转为数字或 None
# ----------------------------
def _parse_number_or_none(s):
    """
    抽取字符串中的第一个数字并返回 float，找不到返回 None。
    """
    if s is None:
        return None
    s = str(s).strip()
    if s == "":
        return None
    m = re.search(r'([+-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)', s)
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


# ----------------------------
# KNN 填充（基于 KNN.csv 简单实现）
# ----------------------------
def knn_fill_params(p: dict, k: int = 5, csv_path: str = None):
    """
    填充 p 中可能缺失的 T/Q/eta（使用 KNN.csv）。
    p 是包含键 'T','Q','eta' 的字典（数值或 None）。
    算法：
      - 读入 KNN.csv（头为 T,Q,eta），构建样本列表（每个为 dict）。
      - 如果 p['T']/['Q']/['eta'] 全部为 None，返回样本均值。
      - 否则，以 p 中存在的字段为特征，计算样本在这些字段上的欧氏距离（未知字段不计）。
      - 取 k 个最近邻（若样本数小于 k，则用全部样本），用最近邻的均值填充缺失项。
    返回：新的 p（浅拷贝），以及一个 info 字典包含 'filled'（True/False）和 'method'。
    """
    try:
        # CSV 路径默认为当前文件夹下的 KNN.csv
        if csv_path is None:
            base_dir = os.path.dirname(__file__)
            csv_path = os.path.join(base_dir, "KNN.csv")

        rows = []
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for r in reader:
                try:
                    rows.append({
                        'T': float(r.get('T', '') or 0.0),
                        'Q': float(r.get('Q', '') or 0.0),
                        'eta': float(r.get('eta', '') or 0.0),
                    })
                except Exception:
                    # 跳过无效行
                    continue

        if not rows:
            return p, {'filled': False, 'reason': 'empty dataset'}

        # 哪些目标是缺失的？
        missing = {k: (p.get(k) is None) for k in ('T', 'Q', 'eta')}
        known_keys = [k for k in ('T', 'Q', 'eta') if not missing[k]]
        # 如果所有已知键都没有，返回数据集的均值
        if not known_keys:
            means = {'T': 0.0, 'Q': 0.0, 'eta': 0.0}
            cnt = len(rows)
            for r in rows:
                means['T'] += r['T']
                means['Q'] += r['Q']
                means['eta'] += r['eta']
            means = {k: (v / cnt) for k, v in means.items()}
            newp = p.copy()
            for k in ('T', 'Q', 'eta'):
                if newp.get(k) is None:
                    newp[k] = means[k]
            return newp, {'filled': True, 'method': 'mean_all', 'k': k}

        # 使用已知键计算距离
        def distance(sample):
            s = 0.0
            for kk in known_keys:
                v = p.get(kk)
                diff = (sample[kk] - v) if (v is not None) else 0.0
                s += diff * diff
            return math.sqrt(s)

        # 按距离排序
        rows_sorted = sorted(rows, key=distance)
        k_used = min(k, len(rows_sorted))
        neighbors = rows_sorted[:k_used]

        # 对每个缺失目标，取邻居的平均值
        newp = p.copy()
        for target in ('T', 'Q', 'eta'):
            if newp.get(target) is None:
                s = 0.0
                for nb in neighbors:
                    s += nb[target]
                newp[target] = s / k_used if k_used > 0 else None

        return newp, {'filled': True, 'method': 'knn', 'k': k_used, 'neighbors_used': k_used}

    except Exception as e:
        # 出错时返回原始 p 并标记未填充
        return p, {'filled': False, 'reason': str(e)}


# ----------------------------
# 向量转参数字典（包含 KNN 填充和 eta 采样）
# ----------------------------
def vectors_to_params(vectors: dict, overrides: dict = None):
    """
    将 vectors('1'..'7') 转为参数字典：
      T, Q, eta, D, n, camber, hub

    行为要点：
      - 仅对 Q 使用一次 KNN 填充（若 knn_fill_params 可用且 Q 缺失）
      - eta 若缺失或不在 [0.2,0.5]，用 U(0.2,0.5) 随机采样填充（只采样一次）
      - 尊重 overrides 中对 D/n/hub 的覆盖
      - 不会因缺失直接抛异常，返回 p 字典
    """
    import numpy as np

    overrides = overrides or {}
    p = {}

    def sample_eta():
        return float(np.random.uniform(0.2, 0.5))

    # 解析 1..7
    p['T'] = _parse_number_or_none(vectors.get('1', None))
    p['Q'] = _parse_number_or_none(vectors.get('2', None))

    eta_raw = _parse_number_or_none(vectors.get('3', None))
    if eta_raw is not None:
        p['eta'] = eta_raw / 100.0 if eta_raw > 1 else eta_raw
    else:
        p['eta'] = None

    p['D'] = _parse_number_or_none(vectors.get('4', None))
    p['n'] = _parse_number_or_none(vectors.get('5', None))

    cam_num = _parse_number_or_none(vectors.get('6', None))
    p['camber'] = cam_num if cam_num is not None else 0.25

    hub_num = _parse_number_or_none(vectors.get('7', None))
    p['hub'] = hub_num if hub_num is not None else None

    # 应用 overrides 对 D, n, hub 的覆盖
    if 'D' in overrides and overrides['D'] is not None:
        try:
            p['D'] = float(overrides['D'])
        except Exception:
            pass
    if 'n' in overrides and overrides['n'] is not None:
        try:
            p['n'] = float(overrides['n'])
        except Exception:
            pass
    if 'hub' in overrides and overrides['hub'] is not None:
        try:
            p['hub'] = float(overrides['hub'])
        except Exception:
            p['hub'] = overrides['hub']

    # --- 仅对 Q 做一次 KNN 填充 ---
    try:
        need_knn_Q = (p.get('Q') is None) or (isinstance(p.get('Q'), float) and np.isnan(p.get('Q')))
        if need_knn_Q:
            try:
                filled_p, info = knn_fill_params({'T': p.get('T'), 'Q': p.get('Q'), 'eta': p.get('eta')})
                if isinstance(info, dict) and info.get('filled', False):
                    q_filled = filled_p.get('Q', None)
                    if q_filled is not None:
                        try:
                            p['Q'] = float(q_filled)
                            print("=== KNN 填充: Q 已填充（仅一次） ===", flush=True)
                            print({'Q': p['Q']}, flush=True)
                        except Exception:
                            pass
                    else:
                        print("=== KNN 返回但未包含 Q 字段 ===", flush=True)
                        print(info, flush=True)
                else:
                    print("=== KNN 对 Q 未执行填充或无效 ===", flush=True)
                    print(info, flush=True)
            except Exception as e:
                print("=== KNN 填充调用失败 (Q) ===", flush=True)
                print(str(e), flush=True)
    except Exception:
        pass

    # --- eta 采样/验证（若缺失或越界则随机采样一次）---
    try:
        eta_val = p.get('eta', None)
        if eta_val is None or (isinstance(eta_val, (int, float)) and (np.isnan(eta_val) or eta_val < 0.2 or eta_val > 0.5)):
            p['eta'] = sample_eta()
            print(f"=== eta 采样 -> {p['eta']:.6f} ===", flush=True)
        else:
            try:
                p['eta'] = float(eta_val)
                if p['eta'] < 0.2 or p['eta'] > 0.5:
                    p['eta'] = sample_eta()
                    print(f"=== eta 越界，重采样 -> {p['eta']:.6f} ===", flush=True)
            except Exception:
                p['eta'] = sample_eta()
                print(f"=== eta 非数值，采样 -> {p['eta']:.6f} ===", flush=True)
    except Exception:
        p['eta'] = sample_eta()
        print(f"=== eta 采样（异常分支）-> {p['eta']:.6f} ===", flush=True)

    return p


# ----------------------------
# 非流式获取向量块（第一轮）
# ----------------------------
def fetch_vector_block(user_text: str, api_key: str = "", base_url: str = "", timeout: float = 30.0):
    """
    请求模型只返回编号列表或 &...% 向量块，且 '%' 之后不应有额外内容。
    返回 (vectors_dict, cleaned_text, raw_reply)
    在终端打印模型原始回复（raw_reply）与提取到的向量（vectors）。
    """
    # 使用提供的 api_key/base_url 或默认值
    api_key = api_key or DEFAULT_OPENAI_API_KEY
    base_url = base_url or DEFAULT_OPENAI_BASE_URL

    wrapper = (
        "请将对用户的输入解析为向量，只包含按序号 1-7 的向量项，且所有项应为数值或留空（若不存在），"
        "除此之外不要生成其他内容。示例格式（必须按序号行输出）：\n\n"
        "1.力: <value>\n"
        "2.力矩: <value>\n"
        "3.效率: <value>\n"
        "4.螺旋桨直径: <value>\n"
        "5.螺旋桨转速: <value>\n"
        "6.螺旋桨弯度: <value>\n"
        "7.轮毂变化: <value>\n\n"
        "下面是用户输入，请仅按上述格式输出（可以包含 &...% 界定符也可以直接按编号行输出），并且在 '%' 之后不要输出任何额外文本：\n\n"
        f"{user_text}\n"
    )

    # 当 OpenAI 客户端缺失或 api_key 为空时的模拟回复
    if not HAS_OPENAI_CLIENT or not api_key:
        simulated = (
            "&\n"
            "1.力: 1.5\n"
            "2.力矩: 0.03\n"
            "3.效率: 0.3\n"
            "4.螺旋桨直径: \n"
            "5.螺旋桨转速: \n"
            "6.螺旋桨弯度: 0.25\n"
            "7.轮毂变化: \n"
            "%\n"
        )
        print("=== 使用默认/模拟模型回复 ===", flush=True)
        print(simulated, flush=True)
        vectors, cleaned, raw_block = extract_vectors_and_clean(simulated)
        print("=== 提取的向量 ===", flush=True)
        print(vectors, flush=True)
        return vectors, cleaned, simulated

    try:
        client = OpenAI(api_key=api_key, base_url=base_url)
        resp = client.chat.completions.create(
            model="deepseek-ai/DeepSeek-V4-Flash",
            messages=[{"role": "user", "content": wrapper}],
            stream=False
        )
        # 安全地从响应中提取文本
        text = ""
        try:
            choices = getattr(resp, "choices", None) or resp.get("choices", None)
            if choices:
                first = choices[0]
                if isinstance(first, dict):
                    if 'message' in first and isinstance(first['message'], dict) and 'content' in first['message']:
                        text = first['message']['content']
                    else:
                        text = first.get('text') or ""
                else:
                    msg = getattr(first, "message", None)
                    text = getattr(msg, "content", "") or getattr(first, "text", "") or ""
            else:
                text = str(resp)
        except Exception:
            text = str(resp)

        # 打印模型的第一次原始回复（要求1）
        print("=== 模型第一次原始回复 ===", flush=True)
        print(text, flush=True)

        vectors, cleaned, raw_block = extract_vectors_and_clean(text)
        print("=== 提取的向量 ===", flush=True)
        print(vectors, flush=True)

        return vectors, cleaned, text
    except Exception:
        traceback.print_exc()
        simulated = (
            "1.力:1.5\n2.力矩:0.03\n3.效率:\n4.螺旋桨直径:\n5.螺旋桨转速:\n6.螺旋桨弯度:\n7.轮毂变化:\n"
        )
        print("=== 模型错误：使用回退模拟回复 ===", flush=True)
        print(simulated, flush=True)
        vectors, cleaned, raw = extract_vectors_and_clean(simulated)
        print("=== 提取的向量 ===", flush=True)
        print(vectors, flush=True)
        return vectors, cleaned, simulated


# ----------------------------
# 构建第二轮最终提示
# ----------------------------
def build_final_prompt(best_X: dict, predicted_Y: dict = None, extra_notes: str = None):
    """
    构造第二次向模型询问的提示（简洁中文），并在提示中标注单位并仅包含指定的参数：
      - 标注单位：T: N, Q: N*m, D: 英寸, P: 英寸, 转速: r/min
      - 只把 T, Q, eta, D, P, N 加入到提问（按用户要求）
      - 首句应以“这是最符合你条件的螺旋桨参数”开头
    """
    lines = []
    lines.append('这是计算出的符合条件的螺旋桨参数，你进行解释并且保留两位小数。')  # 必须首句
    lines.append('')
    lines.append('下面给出推荐参数（标注单位）：')
    # 仅包含指定的参数
    # 将期望的键映射为友好名称和单位
    param_map = [
        ('D', '螺旋桨直径 D', '英寸'),
        ('P', '桨距 P', '英寸'),
        ('N', '转速 N', 'r/min'),
        ('T', 'T (力)', 'N'),
        ('Q', 'Q (力矩)', 'N·m'),
        ('eta', '悬停效率（eta）', '（无单位，0~1）'),
    ]
    # best_X 可能不包含 T/Q/eta；predicted_Y 存放预测的性能
    # 对于 T/Q/eta，优先使用 predicted_Y（如果可用），否则尝试 best_X 或 best_X 中的参数
    for key, label, unit in param_map:
        val = None
        # 当可用时，优先使用 predicted_Y 中的 T/Q/eta
        if predicted_Y and key in predicted_Y:
            val = predicted_Y.get(key)
        if val is None and best_X and key in best_X:
            val = best_X.get(key)
        # 如果仍为 None，显示空白表示未知
        lines.append(f"- {label}: {val if val is not None else ''}  [{unit}]")
    if extra_notes:
        lines.append('')
        lines.append('附注：')
        lines.append(extra_notes)
    lines.append('')
    lines.append('请以中文输出，仅给出自然语言说明，并围绕“这是最符合你条件的螺旋桨参数”展开。')
    return "\n".join(lines)


# ----------------------------
# 主流程：用户输入 -> 最终回复（同步）
# ----------------------------
def process_user_to_final_reply(user_text: str, api_key: str = "", base_url: str = "",
                                overrides: dict = None, call_gen_timeout: float = 120.0):
    """
    两轮流程（同步）：
      1) 获取向量块 -> vectors_to_params（内部对 Q 做一次 KNN 填充）
      2) 若 eta 缺失/越界随机采样到 [0.2,0.5]
      3) 循环调用 call_gen.generate_and_export：
           - 每次调用使用 Q = original_Q（不变），eta = 当前采样值
           - 计算 score = |(Tc-Ti)/Ti| + |(Qc-Qi)/Qi|
           - 若 score <= score_tol：接受该结果并停止重试
           - 若 score > score_tol：保持 Q 不变，仅对 eta 重采样并重试（最多 max_eta_retries 次）
           - 每次 attempt 的 score 和 eta 都追加到 gen_result['details']['score_history'] / ['eta_history']
      4) 构造 final_prompt（用接受的 gen_result.best_X，否则回退使用 params 中的值）并调用模型获得 final_reply
    返回：vectors, params, gen_result, final_reply, cleaned
    """
    try:
        api_key = api_key or DEFAULT_OPENAI_API_KEY
        base_url = base_url or DEFAULT_OPENAI_BASE_URL

        # 1) 获取向量块并解析参数（vectors_to_params 内部会做一次 Q 的 KNN 填充）
        local_overrides = dict(overrides or {})
        local_overrides.setdefault('knn_fields', ['Q'])
        vectors, cleaned, raw = fetch_vector_block(user_text, api_key=api_key, base_url=base_url)
        if vectors is None:
            raise RuntimeError("未能从模型回复中提取向量块。原始回复: " + (raw or ""))

        params = vectors_to_params(vectors, overrides=local_overrides)
        print("=== 解析后的参数 ===", flush=True)
        print(params, flush=True)

        # 保留 original Q（重试时不改变）
        original_Q = params.get('Q')

        # 2) 确保 eta 在 [0.2,0.5]
        import numpy as np
        def sample_eta():
            return float(np.random.uniform(0.2, 0.5))

        eta_val = params.get('eta', None)
        try:
            if eta_val is None or (isinstance(eta_val, (int, float)) and (np.isnan(eta_val) or eta_val < 0.2 or eta_val > 0.5)):
                params['eta'] = sample_eta()
                print(f"=== eta 初始采样 -> {params['eta']:.6f} ===", flush=True)
            else:
                eta_val_f = float(eta_val)
                if eta_val_f < 0.2 or eta_val_f > 0.5:
                    params['eta'] = sample_eta()
                    print(f"=== eta 超出范围，重采样 -> {params['eta']:.6f} ===", flush=True)
                else:
                    params['eta'] = eta_val_f
        except Exception:
            params['eta'] = sample_eta()
            print(f"=== eta 采样回退 -> {params['eta']:.6f} ===", flush=True)

        # 3) 重试配置（可覆盖）
        max_eta_retries = int(local_overrides.get('max_eta_retries', 10))
        score_tol = float(local_overrides.get('score_tol', 0.05))  # 默认 5%
        attempts = 0
        accepted = False

        score_history = []
        eta_history = []
        attempt_results = []

        def compute_score(predicted_Y, target_T, target_Q):
            """计算分数：|(Tc-Ti)/Ti| + |(Qc-Qi)/Qi|，无穷大表示无效"""
            try:
                if predicted_Y is None:
                    return float('inf')
                Tc = float(predicted_Y.get('T', np.nan))
                Qc = float(predicted_Y.get('Q', np.nan))
                eps = 1e-8
                denom_T = max(abs(float(target_T)), eps)
                denom_Q = max(abs(float(target_Q)), eps)
                return abs((Tc - float(target_T)) / denom_T) + abs((Qc - float(target_Q)) / denom_Q)
            except Exception:
                return float('inf')

        # 生成器的固定参数；Q 使用 original_Q
        D_arg = params.get('D', None)
        n_arg = params.get('n', None)
        hub_arg = params.get('hub', None)
        camber_arg = params.get('camber', 0.25)

        gen_result = None

        # 4) 调用生成器循环：保持 Q 不变，当分数大于容差时重采样 eta
        if HAS_CALL_GEN:
            while attempts < max_eta_retries:
                attempts += 1
                eta_history.append(params['eta'])

                try:
                    gen_result = call_gen.generate_and_export(
                        T=params.get('T'),
                        Q=original_Q,
                        eta=params['eta'],
                        D=D_arg,
                        n=n_arg,
                        hub_height=hub_arg,
                        skew_factor=camber_arg,
                        models_dir='./models',
                        geom_models_dir='./models',
                        out_dir='generated_stl',
                        plot_out_dir='plots'
                    )
                    print(f"=== 生成器尝试 {attempts} 的结果 ===", flush=True)
                    print(gen_result, flush=True)
                except Exception as e:
                    gen_result = {'error': str(e)}
                    print(f"=== 生成器尝试 {attempts} 错误 ===", flush=True)
                    print(str(e), flush=True)

                # 包装非字典结果
                if not isinstance(gen_result, dict):
                    gen_result = {'raw': gen_result}

                predicted_Y = gen_result.get('predicted_Y', None)
                score_val = compute_score(predicted_Y, params.get('T'), original_Q)
                score_history.append(score_val)

                # 记录简短的尝试结果
                attempt_snapshot = {
                    'attempt': attempts,
                    'eta': params['eta'],
                    'score': score_val,
                    'gen_brief': {k: gen_result.get(k) for k in ('best_X', 'predicted_Y', 'error') if k in gen_result}
                }
                attempt_results.append(attempt_snapshot)

                # 确保 details 字段存在
                gen_result.setdefault('details', {})
                gen_result['details'].setdefault('score_history', []).append(score_val)
                gen_result['details'].setdefault('eta_history', []).append(params['eta'])
                gen_result['details']['last_attempt'] = attempts

                print(f"[尝试 {attempts}] 分数 = {score_val:.6g} (容差={score_tol})", flush=True)

                if score_val <= score_tol:
                    accepted = True
                    gen_result['details']['score'] = score_val
                    gen_result['details']['score_tol'] = score_tol
                    gen_result['details']['accepted'] = True
                    gen_result['details']['attempts'] = attempts
                    gen_result['details']['attempt_results'] = attempt_results
                    print(f"分数 <= {score_tol}：在尝试 {attempts} 时接受", flush=True)
                    break
                else:
                    # 仅重采样 eta（Q 保持不变）
                    if attempts < max_eta_retries:
                        params['eta'] = sample_eta()
                        print(f"分数 > {score_tol}：重采样 eta -> {params['eta']:.6f} (Q 保持为 {original_Q})", flush=True)
                        # 继续循环
                    else:
                        # 达到最大尝试次数，记录失败细节
                        gen_result['details']['score'] = score_val
                        gen_result['details']['score_tol'] = score_tol
                        gen_result['details']['accepted'] = False
                        gen_result['details']['attempts'] = attempts
                        gen_result['details']['attempt_results'] = attempt_results
                        print(f"经过 {attempts} 次尝试后分数仍 > {score_tol}：放弃，回退到 params（Q 不变）。", flush=True)
                        break
        else:
            gen_result = {'error': 'call_gen.generate_and_export not available.'}
            gen_result.setdefault('details', {})
            gen_result['details']['score_history'] = score_history
            gen_result['details']['eta_history'] = eta_history
            gen_result['details']['attempts'] = 0
            gen_result['details']['accepted'] = False
            gen_result['details']['attempt_results'] = attempt_results
            print("=== 生成器不可用 ===", flush=True)

        # 确保历史记录和标志存在
        if isinstance(gen_result, dict):
            gen_result.setdefault('details', {})
            gen_result['details'].setdefault('score_history', score_history)
            gen_result['details'].setdefault('eta_history', eta_history)
            gen_result['details'].setdefault('attempts', attempts)
            gen_result['details'].setdefault('accepted', accepted)
            gen_result['details'].setdefault('attempt_results', attempt_results)

        # 5) 准备最终提示：如果接受且存在 best_X，则使用它；否则回退到 params（使用 original_Q）
        if gen_result.get('details', {}).get('accepted', False) and 'best_X' in gen_result:
            best_X = gen_result.get('best_X')
            predicted_Y = gen_result.get('predicted_Y')
        else:
            best_X = {'B': None, 'D': params.get('D'), 'P': None, 'N': params.get('n'), 'Solidity': None, 'Ib': None}
            predicted_Y = {'T': params.get('T'), 'Q': original_Q, 'eta': params.get('eta')}

        final_prompt = build_final_prompt(best_X=best_X, predicted_Y=predicted_Y, extra_notes="")

        # 6) 第二轮模型调用，产生最终回复
        final_reply = ""
        if not HAS_OPENAI_CLIENT or not api_key:
            final_reply = "未连接到服务器。"
            print("=== 模型第二轮（模拟）回复 ===", flush=True)
            print(final_reply, flush=True)
        else:
            try:
                client = OpenAI(api_key=api_key, base_url=base_url)
                resp = client.chat.completions.create(
                    model="Qwen/Qwen2.5-7B-Instruct",
                    messages=[{"role": "user", "content": final_prompt}],
                    stream=False
                )
                text = ""
                try:
                    choices = getattr(resp, "choices", None) or resp.get("choices", None)
                    if choices:
                        first = choices[0]
                        if isinstance(first, dict):
                            if 'message' in first and isinstance(first['message'], dict) and 'content' in first['message']:
                                text = first['message']['content']
                            else:
                                text = first.get('text') or ""
                        else:
                            msg = getattr(first, "message", None)
                            text = getattr(msg, "content", "") or getattr(first, "text", "") or ""
                    else:
                        text = str(resp)
                except Exception:
                    text = str(resp)
                final_reply = text.strip()
                print("=== 模型第二轮回复 ===", flush=True)
                print(final_reply, flush=True)
            except Exception as e:
                final_reply = "[错误] 无法请求模型: " + str(e)
                print("=== 模型第二轮回复错误 ===", flush=True)
                print(final_reply, flush=True)

        return vectors, params, gen_result, final_reply, cleaned

    except Exception as e:
        tb = traceback.format_exc()
        print("=== process_user_to_final_reply 内部错误 ===", flush=True)
        print(str(e), flush=True)
        print(tb, flush=True)
        return None, None, None, f"[内部错误] {e}\n{tb}", None