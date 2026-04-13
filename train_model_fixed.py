import os
import numpy as np
import torch
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_scheduler
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from rouge import Rouge
import random
from train_utils import LCSTS, collote_fn, load_datasets

# 配置参数
max_dataset_size = 200000
max_input_length = 512
max_target_length = 32
train_batch_size = 8
test_batch_size = 8
learning_rate = 2e-5
epoch_num = 3
beam_size = 4
no_repeat_ngram_size = 2

# 设置随机种子
seed = 5
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'使用设备: {device}')

# 数据批处理函数
def collote_fn(batch_samples):
    batch_inputs, batch_targets = [], []
    for sample in batch_samples:
        batch_inputs.append(sample['content'])
        batch_targets.append(sample['title'])
    
    batch_data = tokenizer(
        batch_inputs, 
        padding=True, 
        max_length=max_input_length,
        truncation=True, 
        return_tensors="pt"
    )
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            batch_targets, 
            padding=True, 
            max_length=max_target_length,
            truncation=True, 
            return_tensors="pt"
        )["input_ids"]
        batch_data['decoder_input_ids'] = model.prepare_decoder_input_ids_from_labels(labels)
        end_token_index = torch.where(labels == tokenizer.eos_token_id)[1]
        for idx, end_idx in enumerate(end_token_index):
            if end_idx.item() < labels.size(1) - 1:
                labels[idx][end_idx+1:] = -100
        batch_data['labels'] = labels
    
    # 移除 token_type_ids 参数
    if 'token_type_ids' in batch_data:
        del batch_data['token_type_ids']
    
    return batch_data

# 加载数据集
script_dir = os.path.dirname(os.path.abspath(__file__))
train_data, valid_data, test_data = load_datasets(script_dir)

# 加载预训练模型
model_checkpoint = "fnlp/bart-base-chinese"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
model = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint).to(device)

# 创建数据加载器
train_dataloader = DataLoader(train_data, batch_size=train_batch_size, shuffle=True, collate_fn=lambda batch: collote_fn(batch, tokenizer, model))
valid_dataloader = DataLoader(valid_data, batch_size=test_batch_size, shuffle=False, collate_fn=lambda batch: collote_fn(batch, tokenizer, model))

# 训练循环
def train_loop(dataloader, model, optimizer, lr_scheduler, epoch, total_loss):
    progress_bar = tqdm(range(len(dataloader)))
    progress_bar.set_description(f'loss: {0:>7f}')
    model.train()
    for batch, batch_data in enumerate(dataloader, start=1):
        # 移除 token_type_ids 参数
        if 'token_type_ids' in batch_data:
            del batch_data['token_type_ids']
        
        batch_data = {k: v.to(device) for k, v in batch_data.items()}
        outputs = model(**batch_data)
        loss = outputs.loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()

        total_loss += loss.item()
        progress_bar.set_description(f'loss: {total_loss / batch:>7f}')
        progress_bar.update(1)
    return total_loss

# 测试循环
def test_loop(dataloader, model, mode='Test'):
    rouge = Rouge()
    predictions, references = [], []
    model.eval()
    for batch_data in tqdm(dataloader):
        # 移除 token_type_ids 参数
        if 'token_type_ids' in batch_data:
            del batch_data['token_type_ids']
        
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
    print(f"{mode} Rouge1: {result['rouge-1']:>0.2f} Rouge2: {result['rouge-2']:>0.2f} RougeL: {result['rouge-l']:>0.2f}\n")
    return result

# 设置优化器和学习率调度器
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
lr_scheduler = get_scheduler(
    "linear",
    optimizer=optimizer,
    num_warmup_steps=0,
    num_training_steps=epoch_num * len(train_dataloader),
)

# 训练模型
total_loss = 0.
best_avg_rouge = 0.
for t in range(epoch_num):
    print(f"Epoch {t+1}/{epoch_num}\n-------------------------------")
    total_loss = train_loop(train_dataloader, model, optimizer, lr_scheduler, t+1, total_loss)
    valid_rouge = test_loop(valid_dataloader, model, mode='Valid')
    rouge_avg = valid_rouge['avg']
    if rouge_avg > best_avg_rouge:
        best_avg_rouge = rouge_avg
        print('保存新的权重...\n')
        torch.save(model.state_dict(), os.path.join(script_dir, 'models', f'epoch_{t+1}_valid_rouge_{rouge_avg:0.4f}_model_weights.bin'))
print("完成!")

# 测试模型
print("计算测试数据上的ROUGE得分...")
test_dataloader = DataLoader(test_data, batch_size=test_batch_size, shuffle=False, collate_fn=collote_fn)
test_rouge = test_loop(test_dataloader, model, mode='Test')
print(f"测试集ROUGE得分: {test_rouge['avg']:.2f}")