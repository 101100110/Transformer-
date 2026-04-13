#!/usr/bin/env python3
"""
测试脚本 - 验证 Chinese Summarizer 包的功能
"""

import sys
import os

def test_import():
    """测试包导入"""
    try:
        from chinese_summarizer import ChineseSummarizer, summarize
        print("✅ 包导入成功")
        return True
    except ImportError as e:
        print(f"❌ 包导入失败: {e}")
        return False

def test_basic_functionality():
    """测试基本功能"""
    try:
        from chinese_summarizer import ChineseSummarizer

        # 创建摘要器
        summarizer = ChineseSummarizer()

        # 测试文本
        test_text = "苹果公司今天宣布了新款iPhone的发布计划。新款iPhone将配备更先进的摄像头系统和更快的处理器。发布会将于下个月举行。"

        # 生成摘要
        result = summarizer.summarize(test_text)

        if result['success'] and 'summary' in result:
            print("✅ 基本摘要功能正常")
            print(f"   输入长度: {result['stats']['input_length']}")
            print(f"   摘要长度: {result['stats']['summary_length']}")
            print(f"   压缩率: {result['stats']['compression_ratio']}")
            return True
        else:
            print("❌ 摘要生成失败")
            return False

    except Exception as e:
        print(f"❌ 基本功能测试失败: {e}")
        return False

def test_convenience_function():
    """测试便捷函数"""
    try:
        from chinese_summarizer import summarize

        test_text = "微软宣布收购OpenAI的部分股权。此次收购将加强微软在人工智能领域的地位。"
        summary = summarize(test_text)

        if summary and isinstance(summary, str):
            print("✅ 便捷函数正常")
            return True
        else:
            print("❌ 便捷函数失败")
            return False

    except Exception as e:
        print(f"❌ 便捷函数测试失败: {e}")
        return False

def test_batch_processing():
    """测试批量处理"""
    try:
        from chinese_summarizer import ChineseSummarizer

        summarizer = ChineseSummarizer()
        test_texts = [
            "腾讯公司发布了最新的财报数据。",
            "阿里巴巴宣布了新的战略布局。",
            "百度在人工智能领域取得了重大突破。"
        ]

        results = summarizer.batch_summarize(test_texts)

        if len(results) == len(test_texts):
            print("✅ 批量处理功能正常")
            return True
        else:
            print("❌ 批量处理失败")
            return False

    except Exception as e:
        print(f"❌ 批量处理测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("🚀 开始测试 Chinese Summarizer 包...")
    print("=" * 50)

    tests = [
        ("包导入", test_import),
        ("基本功能", test_basic_functionality),
        ("便捷函数", test_convenience_function),
        ("批量处理", test_batch_processing),
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        print(f"\n🔍 测试: {test_name}")
        if test_func():
            passed += 1

    print("\n" + "=" * 50)
    print(f"📊 测试结果: {passed}/{total} 通过")

    if passed == total:
        print("🎉 所有测试通过！包功能正常。")
        return 0
    else:
        print("⚠️  部分测试失败，请检查配置。")
        return 1

if __name__ == "__main__":
    sys.exit(main())