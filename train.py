import os
import numpy as np
import torch
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
    DataCollatorForSeq2Seq,
)
from rouge import Rouge
from data_utils import LCSTSDataset, clean_text
from model_loader import load_model

# 配置参数
MAX_DATASET_SIZE = 200000
MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 32
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
LEARNING_RATE = 2e-5
NUM_EPOCHS = 10  # 增加 epochs，因为有 early stopping
BEAM_SIZE = 4
NO_REPEAT_NGRAM_SIZE = 2
PATIENCE = 2  # early stopping patience
MODEL_NAME = "fnlp/bart-base-chinese"  # 可配置

# 全局 tokenizer 用于 metric 计算
_global_tokenizer = None


def compute_metrics(eval_pred):
    """计算 ROUGE 指标（transformers 5.5.3 兼容版本）"""
    predictions, labels = eval_pred
    rouge = Rouge()

    # 解码预测和标签
    decoded_preds = _global_tokenizer.batch_decode(
        predictions, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )
    
    # 处理 labels 中的 -100
    labels = np.where(labels != -100, labels, _global_tokenizer.pad_token_id)
    decoded_labels = _global_tokenizer.batch_decode(
        labels, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )

    # 计算 ROUGE 分数
    try:
        scores = rouge.get_scores(decoded_preds, decoded_labels, avg=True)
        return {
            "rouge1": scores["rouge-1"]["f"] * 100,
            "rouge2": scores["rouge-2"]["f"] * 100,
            "rougeL": scores["rouge-l"]["f"] * 100,
        }
    except Exception as e:
        print(f"ROUGE 计算错误: {e}")
        return {
            "rouge1": 0.0,
            "rouge2": 0.0,
            "rougeL": 0.0,
        }


def main():
    global _global_tokenizer
    
    # 加载模型和 tokenizer
    tokenizer, model = load_model(MODEL_NAME)
    _global_tokenizer = tokenizer  # 保存到全局变量供 metric 使用
    model.resize_token_embeddings(len(tokenizer))

    # 加载数据集
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "data", "lcsts_tsv")
    
    print("Loading training dataset...")
    train_dataset = LCSTSDataset(
        os.path.join(data_dir, "data1.tsv"),
        tokenizer,
        clean_text,
        MAX_INPUT_LENGTH,
        MAX_TARGET_LENGTH,
    )
    print(f"Training dataset size: {len(train_dataset)}")

    print("Loading eval dataset...")
    eval_dataset = LCSTSDataset(
        os.path.join(data_dir, "data2.tsv"),
        tokenizer,
        clean_text,
        MAX_INPUT_LENGTH,
        MAX_TARGET_LENGTH,
    )
    print(f"Eval dataset size: {len(eval_dataset)}")

    # 数据整理器 - 使用标准 DataCollatorForSeq2Seq
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
    )

    # 训练参数 - transformers 5.5.3 兼容
    training_args = Seq2SeqTrainingArguments(
        output_dir=os.path.join(script_dir, "models", "checkpoint"),
        eval_strategy="epoch",  # transformers 5.5.3: 使用 eval_strategy 而不是 evaluation_strategy
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=0.01,
        save_total_limit=3,
        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LENGTH,
        generation_num_beams=BEAM_SIZE,
        generation_config=None,
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        greater_is_better=True,
        logging_steps=100,
        logging_dir=os.path.join(script_dir, "models", "logs"),
    )

    # Early Stopping 回调 - transformers 5.5.3 兼容
    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=PATIENCE,
        early_stopping_threshold=0.0,
    )

    # Trainer - 不使用 tokenizer 参数（已在 5.5.3 中移除）
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[early_stopping],
    )

    # 训练
    print("Starting training...")
    trainer.train()

    # 保存最佳模型
    best_model_path = os.path.join(script_dir, "models", "best_model")
    print(f"Saving best model to {best_model_path}")
    trainer.save_model(best_model_path)
    
    # 同时保存 tokenizer
    tokenizer.save_pretrained(best_model_path)
    
    print("Training completed!")


if __name__ == "__main__":
    main()