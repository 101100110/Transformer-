"""
Web应用模块 - 提供Web界面进行文本摘要
"""

from flask import Flask, render_template, request, jsonify
import time
import os
from ..model import ChineseSummarizer

app = Flask(__name__)

# 配置
summarizer = None

def load_summarizer():
    """加载摘要生成器"""
    global summarizer
    if summarizer is None:
        # 尝试加载训练好的模型
        package_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(package_dir, "models", "epoch_3_valid_rouge_29.9919_model_weights.bin")

        if os.path.exists(model_path):
            summarizer = ChineseSummarizer(model_path=model_path)
        else:
            summarizer = ChineseSummarizer()

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/summarize', methods=['POST'])
def summarize():
    """摘要生成接口"""
    load_summarizer()
    data = request.get_json()
    text = data.get('text', '').strip()
    max_length = int(data.get('max_length', 150))
    min_length = int(data.get('min_length', 30))

    if not text:
        return jsonify({'success': False, 'message': '请提供输入文本'})

    try:
        start_time = time.time()
        result = summarizer.summarize(
            text,
            max_length=max_length,
            min_length=min_length
        )
        end_time = time.time()

        if result['success']:
            result['stats']['generation_time'] = f"{end_time - start_time:.2f}秒"
            return jsonify(result)
        else:
            return jsonify({
                'success': False,
                'message': result.get('stats', {}).get('error', '生成摘要失败')
            })

    except Exception as e:
        return jsonify({'success': False, 'message': f'生成摘要时出错: {str(e)}'})

@app.route('/health', methods=['GET'])
def health():
    """健康检查"""
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    load_summarizer()
    app.run(debug=True, port=5000)