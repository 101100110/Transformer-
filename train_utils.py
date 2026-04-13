import os
import numpy as np
import torch
import re
from transformers import AutoTokenizer
from torch.utils.data import Dataset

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
np.random.seed(seed)

# 自定义数据集类
class LCSTS(Dataset):
    def __init__(self, data_file):
        self.data = self.load_data(data_file)

    def load_data(self, data_file):
        Data = {}
        with open(data_file, 'rt', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                if idx >= max_dataset_size:
                    break
                items = line.strip().split('!=!')
                assert len(items) == 2
                Data[idx] = {
                    'title': items[0],
                    'content': items[1]
                }
        return Data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

# 数据批处理函数
def collote_fn(batch_samples, tokenizer, model):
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
def load_datasets(script_dir):
    data_dir = os.path.join(script_dir, 'data', 'lcsts_tsv')
    train_data = LCSTS(os.path.join(data_dir, 'data1.tsv'))
    valid_data = LCSTS(os.path.join(data_dir, 'data2.tsv'))
    test_data = LCSTS(os.path.join(data_dir, 'data3.tsv'))
    return train_data, valid_data, test_data