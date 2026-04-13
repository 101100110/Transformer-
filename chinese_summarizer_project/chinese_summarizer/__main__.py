#!/usr/bin/env python3
"""
Chinese Summarizer - 命令行界面
"""

import argparse
import sys
from chinese_summarizer import ChineseSummarizer


def main():
    parser = argparse.ArgumentParser(
        description="中文文本摘要生成器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python -m chinese_summarizer "输入您的长文本内容..."
  python -m chinese_summarizer --file input.txt --output summary.txt
  python -m chinese_summarizer --batch --input-dir texts/ --output-dir summaries/
        """
    )

    parser.add_argument(
        'text',
        nargs='?',
        help='要摘要的文本内容'
    )

    parser.add_argument(
        '--file', '-f',
        type=str,
        help='输入文件路径'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        help='输出文件路径'
    )

    parser.add_argument(
        '--batch', '-b',
        action='store_true',
        help='批量处理模式'
    )

    parser.add_argument(
        '--input-dir',
        type=str,
        help='批量输入目录'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        help='批量输出目录'
    )

    parser.add_argument(
        '--max-length',
        type=int,
        default=150,
        help='最大摘要长度 (默认: 150)'
    )

    parser.add_argument(
        '--min-length',
        type=int,
        default=30,
        help='最小摘要长度 (默认: 30)'
    )

    parser.add_argument(
        '--num-beams',
        type=int,
        default=4,
        help='beam search 数量 (默认: 4)'
    )

    parser.add_argument(
        '--model-path',
        type=str,
        help='自定义模型路径'
    )

    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cpu', 'cuda'],
        help='运行设备 (默认: auto)'
    )

    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='静默模式，只输出摘要'
    )

    args = parser.parse_args()

    try:
        # 初始化摘要器
        summarizer = ChineseSummarizer(
            model_path=args.model_path,
            device=args.device
        )

        # 命令行模式
        if args.text:
            result = summarizer.summarize(
                args.text,
                max_length=args.max_length,
                min_length=args.min_length,
                num_beams=args.num_beams
            )

            if args.quiet:
                print(result['summary'])
            else:
                print("原文长度:", result['stats']['input_length'])
                print("摘要长度:", result['stats']['summary_length'])
                print("压缩率:", result['stats']['compression_ratio'])
                print("摘要:", result['summary'])

        # 文件模式
        elif args.file:
            with open(args.file, 'r', encoding='utf-8') as f:
                text = f.read()

            result = summarizer.summarize(
                text,
                max_length=args.max_length,
                min_length=args.min_length,
                num_beams=args.num_beams
            )

            if args.output:
                with open(args.output, 'w', encoding='utf-8') as f:
                    f.write(result['summary'])
                if not args.quiet:
                    print(f"摘要已保存到: {args.output}")
            else:
                if args.quiet:
                    print(result['summary'])
                else:
                    print("原文长度:", result['stats']['input_length'])
                    print("摘要长度:", result['stats']['summary_length'])
                    print("压缩率:", result['stats']['compression_ratio'])
                    print("摘要:", result['summary'])

        # 批量模式
        elif args.batch and args.input_dir and args.output_dir:
            import os
            from pathlib import Path

            input_dir = Path(args.input_dir)
            output_dir = Path(args.output_dir)
            output_dir.mkdir(exist_ok=True)

            processed = 0
            for file_path in input_dir.glob('*.txt'):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read()

                    result = summarizer.summarize(
                        text,
                        max_length=args.max_length,
                        min_length=args.min_length,
                        num_beams=args.num_beams
                    )

                    output_file = output_dir / f"{file_path.stem}_summary.txt"
                    with open(output_file, 'w', encoding='utf-8') as f:
                        f.write(result['summary'])

                    processed += 1
                    if not args.quiet:
                        print(f"处理完成: {file_path.name} -> {output_file.name}")

                except Exception as e:
                    print(f"处理失败 {file_path.name}: {e}", file=sys.stderr)

            if not args.quiet:
                print(f"\n批量处理完成，共处理 {processed} 个文件")

        else:
            parser.print_help()
            return 1

    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())