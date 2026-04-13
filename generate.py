import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from model_loader import load_model

# 生成配置
GENERATION_CONFIG = {
    "max_length": 150,
    "min_length": 30,
    "num_beams": 4,
    "no_repeat_ngram_size": 2,
    "repetition_penalty": 1.2,
    "length_penalty": 1.2,
    "early_stopping": True,
    "do_sample": False,
}

class TextGenerator:
    def __init__(self, model_name: str = "fnlp/bart-base-chinese", device: str = "auto"):
        self.tokenizer, self.model = load_model(model_name)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)
        self.model.eval()
        self.device = device
        print(f"TextGenerator initialized on device: {self.device}")

    def generate_summary(self, text: str, config: dict = None) -> tuple:
        """
        生成文本摘要（transformers 5.5.3 兼容版）
        
        Args:
            text (str): 输入文本
            config (dict): 生成配置，覆盖默认配置

        Returns:
            tuple: (摘要文本, 生成时间)
        """
        import time
        
        if config is None:
            config = GENERATION_CONFIG.copy()
        else:
            config = {**GENERATION_CONFIG, **config}

        # 清理输入文本
        text = self._clean_input(text)

        # Tokenize 输入
        inputs = self.tokenizer(
            text,
            max_length=512,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)

        # 生成摘要
        start_time = time.time()
        with torch.no_grad():
            summary_ids = self.model.generate(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                **config
            )
        generation_time = time.time() - start_time

        # 解码摘要
        summary = self.tokenizer.batch_decode(
            summary_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )[0]

        return summary.strip(), generation_time

    def _clean_input(self, text: str) -> str:
        """简单清理输入文本"""
        import re
        text = re.sub(r'[^\w\s.,!?，。！？]', '', text)
        return re.sub(r'\s+', ' ', text).strip()


# 便捷函数
def generate_summary(text: str, model_name: str = "fnlp/bart-base-chinese", config: dict = None) -> str:
    generator = TextGenerator(model_name)
    summary, _ = generator.generate_summary(text, config)
    return summary