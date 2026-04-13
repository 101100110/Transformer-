"""
配置模块
"""

import os

class Config:
    """配置类"""

    # 模型配置
    MODEL_NAME = "fnlp/bart-base-chinese"
    MAX_INPUT_LENGTH = 512
    MAX_TARGET_LENGTH = 150
    MIN_TARGET_LENGTH = 30

    # 生成配置
    GENERATION_CONFIG = {
        "max_length": MAX_TARGET_LENGTH,
        "min_length": MIN_TARGET_LENGTH,
        "num_beams": 4,
        "no_repeat_ngram_size": 2,
        "repetition_penalty": 1.2,
        "length_penalty": 1.2,
        "early_stopping": True,
        "do_sample": False,
    }

    # 设备配置
    DEVICE = "auto"  # "auto", "cpu", "cuda"

    @classmethod
    def get_model_path(cls, custom_path=None):
        """获取模型路径"""
        if custom_path:
            return custom_path

        # 默认模型权重文件路径
        package_dir = os.path.dirname(os.path.abspath(__file__))
        default_weight_path = os.path.join(package_dir, "models", "epoch_3_valid_rouge_29.9919_model_weights.bin")

        if os.path.exists(default_weight_path):
            return default_weight_path
        else:
            # 如果没有权重文件，返回None（使用预训练模型）
            return None

    @classmethod
    def get_device(cls, device=None):
        """获取设备"""
        if device == "auto" or device is None:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device