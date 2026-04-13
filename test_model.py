import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from rouge import Rouge
import numpy as np
import json
from train_utils import LCSTS, collote_fn

# 配置参数
max_target_length = 32
beam_size = 4
no_repeat_ngram_size = 2
test_batch_size = 8

# 设置设备
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'使用设备: {device}')

# 加载测试数据集
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, 'data', 'lcsts_tsv')
test_data = LCSTS(os.path.join(data_dir, 'data3.tsv'))
test_dataloader = DataLoader(test_data, batch_size=test_batch_size, shuffle=False, collate_fn=lambda batch: collote_fn(batch, tokenizer, model))

# 加载模型和分词器
model_checkpoint = "fnlp/bart-base-chinese"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
model = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint).to(device)

# 定义模型权重文件列表
model_weights_paths = [
    os.path.join(script_dir, 'models', "epoch_1_valid_rouge_29.1140_model_weights.bin"),
    os.path.join(script_dir, 'models', "epoch_2_valid_rouge_29.7433_model_weights.bin"),
    os.path.join(script_dir, 'models', "epoch_3_valid_rouge_29.9919_model_weights.bin")
]

# 测试模型
def test_model(dataloader, model):
    rouge = Rouge()
    predictions, references = [], []
    model.eval()
    for batch_data in tqdm(dataloader):
        batch_data = {k: v.to(device) for k, v in batch_data.items()}
        with torch.no_grad():
            generated_tokens = model.generate(
                input_ids=batch_data["input_ids"],
                attention_mask=batch_data["attention_mask"],
                max_length=max_target_length,
                num_beams=beam_size,
                no_repeat_ngram_size=no_repeat_ngram_size,
            ).cpu().numpy()
        label_tokens = batch_data["labels"].cpu().numpy()
        decoded_preds = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        label_tokens = np.where(label_tokens != -100, label_tokens, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(label_tokens, skip_special_tokens=True)
        predictions.extend(decoded_preds)
        references.extend(decoded_labels)
    scores = rouge.get_scores(predictions, references, avg=True)
    result = {
        'rouge-1': scores['rouge-1']['f'] * 100,
        'rouge-2': scores['rouge-2']['f'] * 100,
        'rouge-l': scores['rouge-l']['f'] * 100,
        'avg': (scores['rouge-1']['f'] + scores['rouge-2']['f'] + scores['rouge-l']['f']) / 3 * 100
    }
    print(f"测试集ROUGE得分: Rouge1: {result['rouge-1']:.2f}, Rouge2: {result['rouge-2']:.2f}, RougeL: {result['rouge-l']:.2f}")
    return result

# 测试每个模型权重
for model_weights_path in model_weights_paths:
    if not os.path.exists(model_weights_path):
        print(f"模型权重文件未找到: {model_weights_path}")
        continue

    print(f"加载模型权重: {model_weights_path}")
    model.load_state_dict(torch.load(model_weights_path, map_location=device))

    # 测试模型
    rouge_scores = test_model(test_dataloader, model)
    print(f"模型 {model_weights_path} 的测试集ROUGE得分: {rouge_scores}")
