from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def load_model(model_name: str):
    """
    统一的模型加载函数，支持多种中文 BART 模型。

    Args:
        model_name (str): 模型名称，可选值：
            - "fnlp/bart-base-chinese"
            - "Langboat/mengzi-bart-base"
            - "CKIP-Joint/bart-base-chinese"

    Returns:
        tuple: (tokenizer, model)
    """
    supported_models = [
        "fnlp/bart-base-chinese",
        "Langboat/mengzi-bart-base",
        "CKIP-Joint/bart-base-chinese"
    ]

    if model_name not in supported_models:
        raise ValueError(f"不支持的模型: {model_name}。支持的模型: {supported_models}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    return tokenizer, model