// 更新滑块值显示
document.getElementById('maxLength').addEventListener('input', function() {
    document.getElementById('maxLengthValue').textContent = this.value;
});

document.getElementById('minLength').addEventListener('input', function() {
    document.getElementById('minLengthValue').textContent = this.value;
});

// 示例文本
document.getElementById('exampleBtn').addEventListener('click', function() {
    document.getElementById('inputText').value = `苹果公司宣布了新一代iPhone的诸多创新功能，包括增强的AI处理能力和改进的相机系统。新机型采用了最新的A15仿生芯片，声称比前代产品性能提升50%，同时能耗降低30%。相机方面，它配备了新的传感器，可在低光环境下提供更好的成像质量，同时支持4K 120fps的视频录制。公司还改进了Face ID系统，即使佩戴口罩也能实现快速识别。同时，电池续航能力也有显著提升，支持全天候重度使用。此外，新iPhone还支持更快的充电速度和增强的MagSafe功能。价格方面，基础版的起售价为999美元，最高配置版本则达到1399美元。分析师普遍预测这款新产品将在市场上取得成功，有望推动苹果在智能手机市场份额进一步增长。`;
});

// 生成摘要
document.getElementById('summarizeBtn').addEventListener('click', function() {
    const inputText = document.getElementById('inputText').value.trim();
    if (!inputText) {
        alert('请输入文本后再生成摘要');
        return;
    }

    const maxLength = document.getElementById('maxLength').value;
    const minLength = document.getElementById('minLength').value;

    // 显示加载指示器
    document.getElementById('resultCard').style.display = 'block';
    document.getElementById('resultContent').style.display = 'none';
    document.getElementById('loadingIndicator').style.display = 'block';

    // 发送请求
    fetch('/summarize', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            text: inputText,
            max_length: maxLength,
            min_length: minLength
        }),
    })
    .then(response => response.json())
    .then(data => {
        // 隐藏加载指示器
        document.getElementById('loadingIndicator').style.display = 'none';
        document.getElementById('resultContent').style.display = 'block';

        if (data.success) {
            // 显示摘要和统计信息
            document.getElementById('summaryText').textContent = data.summary;
            document.getElementById('inputLength').textContent = data.stats.input_length;
            document.getElementById('summaryLength').textContent = data.stats.summary_length;
            document.getElementById('compressionRatio').textContent = data.stats.compression_ratio;
        } else {
            // 显示错误
            document.getElementById('summaryText').textContent = `错误: ${data.message}`;
        }
    })
    .catch(error => {
        // 隐藏加载指示器并显示错误
        document.getElementById('loadingIndicator').style.display = 'none';
        document.getElementById('resultContent').style.display = 'block';
        document.getElementById('summaryText').textContent = `发生错误: ${error.message}`;
    });
});