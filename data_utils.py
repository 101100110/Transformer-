import re
import torch
from torch.utils.data import Dataset
from transformers import DataCollatorForSeq2Seq

# 配置参数
MAX_DATASET_SIZE = 200000
MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 32

def clean_text(text: str) -> str:
    """
    数据清洗函数，去除微博噪声。

    Args:
        text (str): 原始文本

    Returns:
        str: 清洗后的文本
    """
    # 去除 @xxx
    text = re.sub(r'@\w+', '', text)
    # 去除 #话题#
    text = re.sub(r'#\w+#', '', text)
    # 去除 URL
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    # 去除多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    return text

class LCSTSDataset(Dataset):
    def __init__(self, data_file, tokenizer, clean_func=None, max_input_length=512, max_target_length=32):
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length
        self.data = self.load_data(data_file, clean_func)

    def load_data(self, data_file, clean_func):
        Data = []
        with open(data_file, 'rt', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                if idx >= MAX_DATASET_SIZE:
                    break
                items = line.strip().split('!=!')
                if len(items) == 2:
                    title = items[0]
                    content = items[1]
                    if clean_func:
                        title = clean_func(title)
                        content = clean_func(content)
                    Data.append({
                        'title': title,
                        'content': content
                    })
        return Data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Tokenize 输入
        inputs = self.tokenizer(
            item['content'],
            max_length=self.max_input_length,
            truncation=True,
            padding=False,
            return_tensors=None
        )

        # Tokenize 目标 - 兼容 transformers 5.5.3
        # 某些 tokenizer (如 BertTokenizer) 不支持 as_target_tokenizer()
        if hasattr(self.tokenizer, 'as_target_tokenizer'):
            with self.tokenizer.as_target_tokenizer():
                targets = self.tokenizer(
                    item['title'],
                    max_length=self.max_target_length,
                    truncation=True,
                    padding=False,
                    return_tensors=None
                )
        else:
            # 直接使用 tokenizer，不使用 as_target_tokenizer()
            targets = self.tokenizer(
                item['title'],
                max_length=self.max_target_length,
                truncation=True,
                padding=False,
                return_tensors=None
            )

        return {
            'input_ids': inputs['input_ids'],
            'attention_mask': inputs['attention_mask'],
            'labels': targets['input_ids']
        }

class DataCollatorForSeq2SeqCustom:
    def __init__(self, tokenizer, pad_to_multiple_of=None):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        batch = {}

        # 分别处理 input_ids, attention_mask, labels
        batch['input_ids'] = [f['input_ids'] for f in features]
        batch['attention_mask'] = [f['attention_mask'] for f in features]
        batch['labels'] = [f['labels'] for f in features]

        # Padding input_ids 和 attention_mask
        batch = self.tokenizer.pad(
            {
                'input_ids': batch['input_ids'],
                'attention_mask': batch['attention_mask']
            },
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt"
        )

        # 单独 padding labels
        labels_padded = self.tokenizer.pad(
            {'input_ids': batch['labels']},
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt"
        )['input_ids']

        # 将 labels 中的 pad_token_id 替换为 -100
        labels_padded[labels_padded == self.tokenizer.pad_token_id] = -100

        batch['labels'] = labels_padded

        return batch