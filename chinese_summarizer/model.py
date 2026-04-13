"""
中文文本摘要模型推理模块
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from .config import Config
from .utils import clean_text, calculate_compression_ratio, validate_input, format_summary_result

class ChineseSummarizer:
    """
    中文文本摘要生成器

    基于 BART 模型的中文文本摘要工具
    """

    def __init__(self, model_path=None, device="auto"):
        """
        初始化摘要生成器

        Args:
            model_path (str, optional): 模型路径，如果为None则使用默认模型
            device (str): 设备选择，"auto", "cpu", 或 "cuda"
        """
        self.config = Config()
        self.device = self.config.get_device(device)
        self.model_path = self.config.get_model_path(model_path)

        print(f"初始化中文摘要生成器...")
        print(f"设备: {self.device}")
        print(f"模型路径: {self.model_path}")

        # 加载模型和tokenizer
        self._load_model()

        print("✓ 模型加载完成")

    def _load_model(self):
        """加载模型和tokenizer"""
        try:
            # 使用预训练的BART模型作为基础
            model_name = "fnlp/bart-base-chinese"

            # 加载tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)

            # 加载基础模型架构
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

            # 如果有训练好的权重文件，加载权重
            if self.model_path and os.path.exists(self.model_path):
                print(f"加载训练好的模型权重: {self.model_path}")
                state_dict = torch.load(self.model_path, map_location='cpu')
                self.model.load_state_dict(state_dict)
                print("✓ 模型权重加载完成")
            else:
                print("⚠️ 未找到训练好的权重文件，使用预训练模型")

            self.model.to(self.device)
            self.model.eval()

        except Exception as e:
            raise RuntimeError(f"模型加载失败: {e}")

    def summarize(self, text: str, **kwargs) -> dict:
        """
        生成文本摘要

        Args:
            text (str): 输入文本
            **kwargs: 生成参数
                - max_length (int): 最大摘要长度，默认150
                - min_length (int): 最小摘要长度，默认30
                - num_beams (int): beam search数量，默认4
                - return_stats (bool): 是否返回统计信息，默认True

        Returns:
            dict: 摘要结果，包含：
                - summary (str): 摘要文本
                - success (bool): 是否成功
                - stats (dict, optional): 统计信息
        """
        # 验证输入
        is_valid, error_msg = validate_input(text)
        if not is_valid:
            return format_summary_result("", {"error": error_msg})

        # 清理文本
        cleaned_text = clean_text(text)

        # 获取生成配置
        generation_config = self.config.GENERATION_CONFIG.copy()
        generation_config.update(kwargs)

        # 移除非生成参数
        return_stats = generation_config.pop('return_stats', True)
        max_length = generation_config.get('max_length', self.config.MAX_TARGET_LENGTH)

        try:
            # Tokenize 输入
            inputs = self.tokenizer(
                cleaned_text,
                max_length=self.config.MAX_INPUT_LENGTH,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)

            # 生成摘要
            with torch.no_grad():
                summary_ids = self.model.generate(
                    inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    **generation_config
                )

            # 解码摘要
            summary = self.tokenizer.batch_decode(
                summary_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0].strip()

            # 准备结果
            result = format_summary_result(summary)

            if return_stats:
                compression_ratio = calculate_compression_ratio(text, summary)
                result["stats"] = {
                    "input_length": len(text),
                    "summary_length": len(summary),
                    "compression_ratio": f"{compression_ratio:.1f}%",
                    "max_length": max_length,
                    "device": self.device
                }

            return result

        except Exception as e:
            return format_summary_result("", {"error": f"摘要生成失败: {str(e)}"})

    def batch_summarize(self, texts: list, **kwargs) -> list:
        """
        批量生成摘要

        Args:
            texts (list): 输入文本列表
            **kwargs: 生成参数

        Returns:
            list: 摘要结果列表
        """
        return [self.summarize(text, **kwargs) for text in texts]

    def get_model_info(self) -> dict:
        """
        获取模型信息

        Returns:
            dict: 模型信息
        """
        return {
            "model_path": self.model_path,
            "device": self.device,
            "model_type": type(self.model).__name__,
            "vocab_size": len(self.tokenizer),
            "max_input_length": self.config.MAX_INPUT_LENGTH,
            "max_target_length": self.config.MAX_TARGET_LENGTH,
        }

    def __str__(self):
        """字符串表示"""
        return f"ChineseSummarizer(model_path='{self.model_path}', device='{self.device}')"

    def __repr__(self):
        """详细字符串表示"""
        return self.__str__()