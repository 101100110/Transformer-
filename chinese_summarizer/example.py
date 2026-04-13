#!/usr/bin/env python3
"""
中文文本摘要生成器使用示例
"""

from chinese_summarizer import ChineseSummarizer, summarize

def basic_example():
    """基本使用示例"""
    print("=" * 60)
    print("基本使用示例")
    print("=" * 60)

    # 创建摘要生成器
    summarizer = ChineseSummarizer()

    # 示例文本
    text = """
    苹果公司宣布了新一代iPhone的诸多创新功能，包括增强的AI处理能力和改进的相机系统。
    新机型采用了最新的A15仿生芯片，声称比前代产品性能提升50%，同时能耗降低30%。
    相机方面，它配备了新的传感器，可在低光环境下提供更好的成像质量，同时支持4K 120fps的视频录制。
    公司还改进了Face ID系统，即使佩戴口罩也能实现快速识别。
    同时，电池续航能力也有显著提升，支持全天候重度使用。
    此外，新iPhone还支持更快的充电速度和增强的MagSafe功能。
    价格方面，基础版的起售价为999美元，最高配置版本则达到1399美元。
    分析师普遍预测这款新产品将在市场上取得成功，有望推动苹果在智能手机市场份额进一步增长。
    """

    # 生成摘要
    result = summarizer.summarize(text)

    print(f"原文长度: {len(text)} 字符")
    print(f"摘要: {result['summary']}")
    if 'stats' in result:
        print(f"统计信息: {result['stats']}")

def advanced_example():
    """高级使用示例"""
    print("\n" + "=" * 60)
    print("高级使用示例")
    print("=" * 60)

    # 自定义参数
    summarizer = ChineseSummarizer()

    text = """
    人工智能技术正在快速发展，各大科技公司纷纷投入巨资进行AI研究。
    OpenAI发布了最新的GPT-4模型，在多个基准测试中取得了突破性进展。
    该模型能够处理复杂的自然语言任务，包括代码生成、数学推理和创意写作。
    与此同时，Google DeepMind在蛋白质折叠预测领域取得了重大突破，
    AlphaFold系统能够准确预测蛋白质的三维结构，这对于药物研发具有重要意义。
    国内方面，百度、腾讯和阿里巴巴等公司也在AI领域展开激烈竞争，
    纷纷推出自己的大语言模型和AI应用服务。
    专家预测，未来AI技术将在医疗、教育、交通等多个领域发挥越来越重要的作用。
    """

    # 自定义生成参数
    result = summarizer.summarize(
        text,
        max_length=100,
        min_length=20,
        num_beams=6
    )

    print(f"原文: {text[:100]}...")
    print(f"摘要: {result['summary']}")
    print(f"统计: {result.get('stats', {})}")

def quick_summarize_example():
    """快速摘要函数示例"""
    print("\n" + "=" * 60)
    print("快速摘要函数示例")
    print("=" * 60)

    text = "这是一个简单的测试文本，用于演示快速摘要功能。"

    # 使用便捷函数
    summary = summarize(text)
    print(f"输入: {text}")
    print(f"输出: {summary}")

def batch_example():
    """批量处理示例"""
    print("\n" + "=" * 60)
    print("批量处理示例")
    print("=" * 60)

    summarizer = ChineseSummarizer()

    texts = [
        "深度学习技术在图像识别领域取得了重大突破。",
        "自然语言处理是人工智能的重要分支。",
        "机器学习算法需要大量数据进行训练。",
    ]

    results = summarizer.batch_summarize(texts)

    for i, result in enumerate(results, 1):
        print(f"文本{i}: {texts[i-1]}")
        print(f"摘要{i}: {result['summary']}")
        print()

def model_info_example():
    """模型信息示例"""
    print("\n" + "=" * 60)
    print("模型信息示例")
    print("=" * 60)

    summarizer = ChineseSummarizer()
    info = summarizer.get_model_info()

    print("模型信息:")
    for key, value in info.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    try:
        basic_example()
        advanced_example()
        quick_summarize_example()
        batch_example()
        model_info_example()

        print("\n" + "=" * 60)
        print("✓ 所有示例运行完成！")
        print("=" * 60)

    except Exception as e:
        print(f"运行示例时出错: {e}")
        import traceback
        traceback.print_exc()