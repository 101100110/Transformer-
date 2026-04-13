#!/usr/bin/env python3
"""
快速测试脚本 - 验证 transformers 5.5.3 兼容性
可以用小数据集进行快速验证
"""

import os
import sys
import torch
from data_utils import LCSTSDataset, clean_text
from model_loader import load_model

print("=" * 60)
print("Transformers 5.5.3 兼容性测试")
print("=" * 60)

# 1. 测试模型加载
print("\n[1/4] 测试模型加载...")
try:
    tokenizer, model = load_model("fnlp/bart-base-chinese")
    print(f"✓ 模型加载成功")
    print(f"  - Model: {model.__class__.__name__}")
    print(f"  - Tokenizer vocab size: {len(tokenizer)}")
except Exception as e:
    print(f"✗ 模型加载失败: {e}")
    sys.exit(1)

# 2. 测试数据集
print("\n[2/4] 测试数据集...")
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_file = os.path.join(script_dir, 'data', 'lcsts_tsv', 'data1.tsv')
    if os.path.exists(data_file):
        dataset = LCSTSDataset(data_file, tokenizer, clean_text, 512, 32)
        print(f"✓ 数据集加载成功")
        print(f"  - Dataset size: {len(dataset)}")
        # 测试一个样本
        sample = dataset[0]
        print(f"  - Sample keys: {sample.keys()}")
        print(f"  - Input IDs shape: {sample['input_ids'].shape if hasattr(sample['input_ids'], 'shape') else len(sample['input_ids'])}")
    else:
        print(f"⚠ 数据文件不存在: {data_file}")
except Exception as e:
    print(f"✗ 数据集加载失败: {e}")
    sys.exit(1)

# 3. 测试生成
print("\n[3/4] 测试文本生成...")
try:
    from generate import TextGenerator
    generator = TextGenerator("fnlp/bart-base-chinese")
    test_text = "这是一个测试文本，用于验证摘要生成功能。"
    summary, gen_time = generator.generate_summary(test_text)
    print(f"✓ 文本生成成功")
    print(f"  - Input: {test_text}")
    print(f"  - Summary: {summary}")
    print(f"  - Generation time: {gen_time:.3f}s")
except Exception as e:
    print(f"✗ 文本生成失败: {e}")
    sys.exit(1)

# 4. 测试 Trainer 初始化（不训练，只检查初始化）
print("\n[4/4] 测试 Trainer 初始化...")
try:
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        DataCollatorForSeq2Seq,
    )
    
    # 最小化的训练参数
    training_args = Seq2SeqTrainingArguments(
        output_dir=os.path.join(script_dir, "models", "test_checkpoint"),
        num_train_epochs=1,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        save_strategy="no",
        eval_strategy="no",  # transformers 5.5.3: 使用 eval_strategy
        predict_with_generate=True,
        generation_max_length=32,
        generation_num_beams=4,
    )
    
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
    )
    
    # 创建 Trainer（不包括 tokenizer 参数）
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=None,  # 仅测试初始化
        eval_dataset=None,
        data_collator=data_collator,
    )
    
    print(f"✓ Trainer 初始化成功")
    print(f"  - Trainer class: {trainer.__class__.__name__}")
    print(f"  - Model device: {next(trainer.model.parameters()).device}")
    
except Exception as e:
    print(f"✗ Trainer 初始化失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("✓ 所有测试通过！代码兼容 transformers 5.5.3")
print("=" * 60)
print("\n下一步：运行 'python train.py' 开始训练")
