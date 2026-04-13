"""
Chinese Text Summarizer
中文文本摘要生成器

基于 BART 模型的中文文本摘要工具包
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"

def _import_components():
    """动态导入组件"""
    try:
        from .model import ChineseSummarizer
        from .config import Config
        return ChineseSummarizer, Config
    except ImportError as e:
        raise ImportError(f"Failed to import package components: {e}")

# 导入组件
ChineseSummarizer, Config = _import_components()

def create_summarizer(model_path=None, device="auto"):
    """
    创建中文摘要生成器

    Args:
        model_path (str, optional): 模型路径，如果为None则使用内置模型
        device (str): 设备选择，"auto", "cpu", 或 "cuda"

    Returns:
        ChineseSummarizer: 摘要生成器实例
    """
    return ChineseSummarizer(model_path=model_path, device=device)

def summarize(text, model_path=None, **kwargs):
    """
    快速摘要生成函数

    Args:
        text (str): 输入文本
        model_path (str, optional): 模型路径
        **kwargs: 其他参数

    Returns:
        str: 生成的摘要
    """
    summarizer = create_summarizer(model_path)
    result = summarizer.summarize(text, **kwargs)
    return result.get('summary', '') if isinstance(result, dict) else result