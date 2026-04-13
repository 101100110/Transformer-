#!/usr/bin/env python3
"""
测试优化后的代码模块
"""

def test_model_loader():
    from model_loader import load_model
    print("测试 model_loader...")
    try:
        tokenizer, model = load_model("fnlp/bart-base-chinese")
        print("✓ model_loader 工作正常")
    except Exception as e:
        print(f"✗ model_loader 错误: {e}")

def test_data_utils():
    from data_utils import clean_text, LCSTS
    print("测试 data_utils...")
    try:
        # 测试 clean_text
        dirty_text = "@user #topic# http://url.com hello world"
        clean = clean_text(dirty_text)
        assert "@" not in clean and "#" not in clean and "http" not in clean
        print("✓ clean_text 工作正常")

        # 测试 LCSTS (如果数据文件存在)
        import os
        data_file = os.path.join(os.path.dirname(__file__), 'data', 'lcsts_tsv', 'data1.tsv')
        if os.path.exists(data_file):
            dataset = LCSTS(data_file, clean_text)
            print(f"✓ LCSTS 数据集加载正常, 大小: {len(dataset)}")
        else:
            print("⚠ 数据文件不存在，跳过 LCSTS 测试")
    except Exception as e:
        print(f"✗ data_utils 错误: {e}")

def test_generate():
    from generate import TextGenerator
    print("测试 generate...")
    try:
        generator = TextGenerator("fnlp/bart-base-chinese")
        summary = generator.generate_summary("这是一个测试文本，用于验证摘要生成功能。")
        assert isinstance(summary, str) and len(summary) > 0
        print("✓ generate 工作正常")
    except Exception as e:
        print(f"✗ generate 错误: {e}")

if __name__ == "__main__":
    test_model_loader()
    test_data_utils()
    test_generate()
    print("测试完成")