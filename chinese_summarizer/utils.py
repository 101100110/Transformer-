"""
工具函数模块
"""

import re
import time
from typing import Tuple

def clean_text(text: str) -> str:
    """
    文本清洗函数

    Args:
        text (str): 原始文本

    Returns:
        str: 清洗后的文本
    """
    if not text:
        return ""

    # 去除 @xxx
    text = re.sub(r'@\w+', '', text)
    # 去除 #话题#
    text = re.sub(r'#\w+#', '', text)
    # 去除 URL
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    # 去除多余空格和换行
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def calculate_compression_ratio(original_text: str, summary: str) -> float:
    """
    计算压缩比

    Args:
        original_text (str): 原文
        summary (str): 摘要

    Returns:
        float: 压缩比（百分比）
    """
    if not original_text:
        return 0.0

    original_length = len(original_text)
    summary_length = len(summary)

    return (summary_length / original_length) * 100

def time_function(func):
    """
    函数执行时间装饰器

    Args:
        func: 被装饰的函数

    Returns:
        包装后的函数
    """
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        return result, execution_time
    return wrapper

def validate_input(text: str, max_length: int = 10000) -> Tuple[bool, str]:
    """
    验证输入文本

    Args:
        text (str): 输入文本
        max_length (int): 最大长度限制

    Returns:
        Tuple[bool, str]: (是否有效, 错误信息)
    """
    if not text or not isinstance(text, str):
        return False, "输入文本不能为空且必须是字符串"

    if len(text.strip()) == 0:
        return False, "输入文本不能为空白字符"

    if len(text) > max_length:
        return False, f"输入文本过长，最大支持{max_length}字符"

    return True, ""

def format_summary_result(summary: str, stats: dict = None) -> dict:
    """
    格式化摘要结果

    Args:
        summary (str): 摘要文本
        stats (dict, optional): 统计信息

    Returns:
        dict: 格式化的结果
    """
    result = {
        "summary": summary,
        "success": True
    }

    if stats:
        result["stats"] = stats

    return result