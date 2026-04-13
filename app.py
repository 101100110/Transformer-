from flask import Flask, render_template, request, jsonify
import time
import os
from generate import TextGenerator

app = Flask(__name__)

# 配置
MODEL_NAME = "fnlp/bart-base-chinese"
generator = None

def load_generator():
    global generator
    if generator is None:
        model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'best_model')
        if os.path.exists(model_dir):
            # 如果有微调模型，使用微调模型
            generator = TextGenerator(model_name=model_dir)
        else:
            # 否则使用预训练模型
            generator = TextGenerator(MODEL_NAME)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/summarize', methods=['POST'])
def summarize():
    load_generator()
    data = request.get_json()
    text = data.get('text', '').strip()
    max_length = int(data.get('max_length', 150))
    min_length = int(data.get('min_length', 30))

    if not text:
        return jsonify({'success': False, 'message': '请提供输入文本'})

    try:
        config = {
            'max_length': max_length,
            'min_length': min_length,
        }
        summary, generation_time = generator.generate_summary(text, config)

        input_length = len(text)
        summary_length = len(summary)
        compression_ratio = (summary_length / input_length) * 100 if input_length > 0 else 0

        return jsonify({
            'success': True,
            'summary': summary,
            'stats': {
                'input_length': input_length,
                'summary_length': summary_length,
                'compression_ratio': f"{compression_ratio:.1f}%",
                'generation_time': f"{generation_time:.2f}秒"
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'生成摘要时出错: {str(e)}'})

if __name__ == '__main__':
    load_generator()
    app.run(debug=True, port=5000)