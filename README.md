<<<<<<< HEAD
# 中文文本摘要系统 - 工程级优化版

基于 BART-base-chinese 的中文摘要项目，经过工程级优化。

## 🚀 主要优化

### 1. 模型升级
- 支持多种中文 BART 模型选择
- 统一模型加载接口 `load_model(model_name)`
- 兼容 Transformers Trainer

### 2. Early Stopping
- 基于验证集 ROUGE-L 分数
- 连续 2 次评估不提升则停止训练
- 自动保存最佳模型

### 3. 生成策略优化
- 新增参数: `repetition_penalty=1.2`, `length_penalty=1.2`, `early_stopping=True`
- 支持 diverse beam search (`num_beam_groups=4`)
- 参数完全可配置

### 4. 数据处理优化
- 微博噪声清洗: 去除 @xxx, #话题#, URL
- 使用 `DataCollatorForSeq2Seq` 自动处理 padding 和 labels

## 📁 项目结构

```
project/
├── models/             # 存放训练好的模型
├── static/
│   ├── css/
│   └── js/             # 前端资源
├── templates/
│   └── index.html      # 模板文件
├── data/
│   └── lcsts_tsv/      # 数据集
├── model_loader.py     # 模型加载模块
├── train.py            # 训练脚本 (使用 Trainer)
├── data_utils.py       # 数据处理模块
├── generate.py         # 推理模块
├── app.py              # Flask Web 应用
└── test_optimized.py   # 测试脚本
```

## 🛠️ 使用方法

### 训练模型
```bash
python train.py
```

### 启动 Web 服务
```bash
python app.py
```

### 测试模块
```bash
python test_optimized.py
```

## ⚙️ 配置参数

- **模型选择**: 修改 `MODEL_NAME` 变量
- **训练参数**: 在 `train.py` 中调整
- **生成参数**: 在 `generate.py` 的 `GENERATION_CONFIG` 中配置

## 📊 性能提升

- **训练效率**: 使用 Trainer + Early Stopping，减少不必要训练
- **生成质量**: 优化参数，提升摘要质量和多样性
- **数据质量**: 清洗噪声，提高训练数据质量
- **代码可维护性**: 模块化设计，易于扩展和维护

## 🔧 依赖

- transformers
- torch
- flask
- rouge
- tqdm

安装依赖:
```bash
pip install transformers torch flask rouge tqdm
```

```bash
python test_model.py
```

## 功能特性

- 基于 BART-base-Chinese 的文本摘要生成
- Web 界面，支持实时摘要生成
- 可调节摘要长度参数
- 显示统计信息（原文字数、摘要字数、压缩比、生成时间）
- 支持示例文本加载

## API 接口

### POST /summarize

生成文本摘要。

**请求参数：**
- `text`: 要摘要的文本
- `max_length`: 最大摘要长度（默认 150）
- `min_length`: 最小摘要长度（默认 30）

**响应：**
```json
{
  "success": true,
  "summary": "生成的摘要文本",
  "stats": {
    "input_length": 500,
    "summary_length": 50,
    "compression_ratio": "10.0%",
    "generation_time": "1.23秒"
  }
}
```
=======
# Transformer-
Text Summarization Generation Based on Transformer Model
>>>>>>> 41898a8270b1c5aec2e814156bf108b4e205e3ca
