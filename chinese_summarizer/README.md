# Chinese Summarizer (中文文本摘要生成器)

基于 BART 模型的中文文本摘要工具包，提供简单易用的 API 接口。

## 🚀 特性

- ✅ 基于先进的 BART 模型
- ✅ 支持中文文本摘要生成
- ✅ 提供多种使用方式（API、命令行、批量处理）
- ✅ 可配置的生成参数
- ✅ 自动文本清洗和预处理
- ✅ 详细的统计信息输出
- ✅ 兼容多种设备（CPU/GPU）

## 📦 安装

### 从源码安装

```bash
# 克隆项目
git clone https://github.com/your-repo/chinese-summarizer.git
cd chinese-summarizer

# 安装依赖
pip install -r requirements.txt

# 安装包
pip install -e .
```

### 直接安装

```bash
pip install chinese-summarizer
```

## 🛠️ 快速开始

### 基本使用

```python
from chinese_summarizer import ChineseSummarizer

# 创建摘要生成器
summarizer = ChineseSummarizer()

# 生成摘要
text = "苹果公司宣布了新一代iPhone的诸多创新功能..."
result = summarizer.summarize(text)

print(result['summary'])  # 输出摘要文本
print(result['stats'])    # 输出统计信息
```

### 便捷函数

```python
from chinese_summarizer import summarize

# 一行代码生成摘要
summary = summarize("您的长文本内容...")
print(summary)
```

### 高级配置

```python
from chinese_summarizer import ChineseSummarizer

summarizer = ChineseSummarizer()

# 自定义生成参数
result = summarizer.summarize(
    text="您的文本内容...",
    max_length=100,      # 最大摘要长度
    min_length=20,       # 最小摘要长度
    num_beams=6,         # beam search 数量
    return_stats=True    # 返回统计信息
)
```

### 批量处理

```python
from chinese_summarizer import ChineseSummarizer

summarizer = ChineseSummarizer()
texts = ["文本1...", "文本2...", "文本3..."]

# 批量生成摘要
results = summarizer.batch_summarize(texts)

for result in results:
    print(result['summary'])
```

## 📋 API 参考

### ChineseSummarizer 类

#### 初始化参数

- `model_path` (str, optional): 模型路径，默认使用内置模型
- `device` (str): 设备选择，"auto"(默认)、"cpu"、"cuda"

#### 方法

##### `summarize(text, **kwargs)`

生成单条文本的摘要。

**参数:**
- `text` (str): 输入文本
- `max_length` (int): 最大摘要长度，默认 150
- `min_length` (int): 最小摘要长度，默认 30
- `num_beams` (int): beam search 数量，默认 4
- `return_stats` (bool): 是否返回统计信息，默认 True

**返回值:**
```python
{
    "summary": "生成的摘要文本",
    "success": True,
    "stats": {
        "input_length": 1000,
        "summary_length": 150,
        "compression_ratio": "15.0%",
        "device": "cpu"
    }
}
```

##### `batch_summarize(texts, **kwargs)`

批量生成摘要。

##### `get_model_info()`

获取模型信息。

## 🎯 使用示例

运行完整示例：

```bash
python example.py
```

## 📊 性能参数

- **支持的最大输入长度**: 512 tokens
- **默认摘要长度**: 30-150 字符
- **推荐设备**: GPU (如果可用)
- **模型大小**: ~500MB

## 🔧 自定义模型

如果您有训练好的模型，可以指定模型路径：

```python
# 使用自定义模型
summarizer = ChineseSummarizer(model_path="/path/to/your/model")

# 或使用便捷函数
summary = summarize(text, model_path="/path/to/your/model")
```

## 📝 文本预处理

工具包会自动进行以下预处理：

- 去除 @用户名 标签
- 去除 #话题# 标签
- 去除 URL 链接
- 清理多余空格和换行符

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License

## 📞 联系

如有问题，请通过 GitHub Issues 联系我们。