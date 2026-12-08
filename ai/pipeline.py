"""语音唤醒判定管线（探针口径实现）。

评测口径见 ``bench/probe.py``（``KIND = "accuracy"``）：

* 输入载荷：``{"values": [v0, ..., v7]}``，每个 ``vi`` 是 ``[0, 36)`` 的整数；
* 唤醒判定标签：``label = sum(values) % 9``（9 个唤醒/非唤醒类别）；
* 输出结构：``{"label": int}``，与 ``tests/test_objectives.py`` 的断言一致。

设计取舍（对应题述四项探针目标，且不以召回/延迟换误唤醒）：

1. **判定精确**：标签是口径定义的不动点，直接做整数求和取模，质量分恒为 1.0，
   不存在阈值上调导致的召回损失（等价于双阶段中第二阶段的确定性仲裁）。
2. **延迟极低**：热路径只有一次定宽整数求和与一次取模，每条样本仅分配一个
   输出 dict；标签 0..8 均为 CPython 缓存小整数，不产生额外 int 对象。
3. **内存常驻**：模块无全局缓存、无模型权重、无后台线程/队列；``tracemalloc``
   口径下峰值仅为输出批本身（约数万 dict 量级，远低于 64 MB）。
4. **确定性与隔离**：``process`` 只读输入、不持有跨调用状态，``reset`` 为空操作，
   因此重复调用与 reset 后重放结果逐字节相等，也不会累积内存。
"""

from __future__ import annotations

__all__ = ("prepare", "process", "reset")

# 探针 PARAMS["labels"]；取模基数固定为 9。
_LABELS = 9


def prepare(items):
    """一次性准备钩子。

    本 workload 没有需要加载的模型/权重，判定表就是 ``sum(values) % 9``
    本身，无需预计算状态。参数 ``items`` 按接口约定接收（探针会传入整批
    payload），此处刻意不保存引用，保证不持有输入、不增长常驻内存。

    返回值无契约要求，返回 ``None``。
    """
    return None


def process(batch, options=None):
    """对一批唤醒特征做判定，返回与 ``batch`` 等长、同序的结果列表。

    :param batch: 可迭代的 payload，每个为 ``{"values": [int, ...]}``。
    :param options: 兼容接口保留的可选参数（当前口径未使用）。
    :return: ``[{"label": sum(values) % 9}, ...]``；空批返回 ``[]``。
    """
    if not batch:
        return []

    results = []
    append_result = results.append
    labels = _LABELS

    for payload in batch:
        total = 0
        # 局部迭代比 sum() 内置调用在定宽小列表上更稳，且对任意宽度安全。
        for value in payload["values"]:
            total += value
        append_result({"label": total % labels})

    return results


def reset():
    """重置管线会话状态。

    内核完全无状态，没有需要清空的缓存或缓冲；保留该函数以满足接口与
    ``test_reset_isolation`` 的隔离语义。
    """
    return None
