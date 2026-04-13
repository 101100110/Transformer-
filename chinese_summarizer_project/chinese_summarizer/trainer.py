"""
训练模块 - 封装模型训练和数据加载逻辑
"""

import os
import numpy as np
import torch
import random
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    get_scheduler,
    DataLoader
)
from tqdm.auto import tqdm
from rouge import Rouge
from torch.utils.data import Dataset


class LCSTSDataset(Dataset):
    """LCSTS数据集类"""

    def __init__(self, file_path, max_samples=None):
        self.data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    content, title = parts[0], parts[1]
                    self.data.append({
                        'content': content,
                        'title': title
                    })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def collate_fn(batch_samples, tokenizer, max_input_length=512, max_target_length=32):
    """数据批处理函数"""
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

    batch_data["labels"] = labels
    return batch_data


class ChineseSummarizerTrainer:
    """中文摘要生成器训练器"""

    def __init__(self, model_name="fnlp/bart-base-chinese", device="auto"):
        self.model_name = model_name
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

        # 设置随机种子
        self._set_seed(42)

        # 初始化模型和tokenizer
        self.tokenizer = None
        self.model = None

    def _set_seed(self, seed=42):
        """设置随机种子"""
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def load_model(self):
        """加载模型和tokenizer"""
        print(f"加载模型: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.model.to(self.device)
        print(f"✓ 模型加载完成，使用设备: {self.device}")

    def load_datasets(self, train_file, val_file=None, max_samples=None):
        """加载数据集"""
        print(f"加载训练数据: {train_file}")
        self.train_dataset = LCSTSDataset(train_file, max_samples)

        if val_file:
            print(f"加载验证数据: {val_file}")
            self.val_dataset = LCSTSDataset(val_file, max_samples // 10 if max_samples else None)
        else:
            # 如果没有验证集，使用训练集的10%作为验证集
            val_size = len(self.train_dataset) // 10
            self.val_dataset = LCSTSDataset(train_file, val_size)

        print(f"训练集大小: {len(self.train_dataset)}")
        print(f"验证集大小: {len(self.val_dataset)}")

    def create_data_loaders(self, train_batch_size=8, val_batch_size=8,
                          max_input_length=512, max_target_length=32):
        """创建数据加载器"""
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=train_batch_size,
            shuffle=True,
            collate_fn=lambda batch: collate_fn(
                batch, self.tokenizer, max_input_length, max_target_length
            )
        )

        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=val_batch_size,
            shuffle=False,
            collate_fn=lambda batch: collate_fn(
                batch, self.tokenizer, max_input_length, max_target_length
            )
        )

        print(f"训练批次: {len(self.train_loader)}")
        print(f"验证批次: {len(self.val_loader)}")

    def setup_training(self, learning_rate=2e-5, num_epochs=3):
        """设置训练参数"""
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs

        # 优化器
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)

        # 学习率调度器
        num_training_steps = len(self.train_loader) * num_epochs
        self.lr_scheduler = get_scheduler(
            "linear",
            optimizer=self.optimizer,
            num_warmup_steps=0,
            num_training_steps=num_training_steps,
        )

        print(f"学习率: {learning_rate}")
        print(f"训练轮数: {num_epochs}")
        print(f"总训练步数: {num_training_steps}")

    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0

        progress_bar = tqdm(self.train_loader, desc="Training")
        for batch in progress_bar:
            batch = {k: v.to(self.device) for k, v in batch.items()}

            outputs = self.model(**batch)
            loss = outputs.loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.lr_scheduler.step()

            total_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        return total_loss / len(self.train_loader)

    def validate(self):
        """验证模型"""
        self.model.eval()
        total_loss = 0
        predictions = []
        references = []

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                outputs = self.model(**batch)
                total_loss += outputs.loss.item()

                # 生成预测
                generated_ids = self.model.generate(
                    batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    max_length=32,
                    num_beams=4,
                    no_repeat_ngram_size=2,
                    early_stopping=True
                )

                # 解码预测和参考
                preds = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
                refs = self.tokenizer.batch_decode(batch["labels"], skip_special_tokens=True)

                predictions.extend(preds)
                references.extend(refs)

        # 计算ROUGE分数
        rouge = Rouge()
        scores = rouge.get_scores(predictions, references, avg=True)

        return {
            'loss': total_loss / len(self.val_loader),
            'rouge': scores
        }

    def train(self, save_path="./models"):
        """训练模型"""
        os.makedirs(save_path, exist_ok=True)

        best_rouge = 0
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.num_epochs}")

            # 训练
            train_loss = self.train_epoch()
            print(f"训练损失: {train_loss:.4f}")

            # 验证
            val_results = self.validate()
            val_loss = val_results['loss']
            rouge_scores = val_results['rouge']

            print(f"验证损失: {val_loss:.4f}")
            print(f"ROUGE-1: {rouge_scores['rouge-1']['f']:.4f}")
            print(f"ROUGE-2: {rouge_scores['rouge-2']['f']:.4f}")
            print(f"ROUGE-L: {rouge_scores['rouge-l']['f']:.4f}")

            # 保存最佳模型
            current_rouge = rouge_scores['rouge-l']['f']
            if current_rouge > best_rouge:
                best_rouge = current_rouge
                model_save_path = os.path.join(save_path, f"epoch_{epoch+1}_valid_rouge_{current_rouge:.4f}_model_weights.bin")
                torch.save(self.model.state_dict(), model_save_path)
                print(f"✓ 保存最佳模型: {model_save_path}")

        print(f"\n训练完成！最佳ROUGE-L分数: {best_rouge:.4f}")

    def save_model(self, save_path):
        """保存完整模型"""
        os.makedirs(save_path, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        print(f"✓ 模型已保存到: {save_path}")