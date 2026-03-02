from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
import cv2
import numpy as np
from PIL import Image
import io
import base64

app = Flask(__name__)
CORS(app)

def extract_leaf_sketch(image_bytes):
    """
    从叶子图片中提取简笔画线稿
    """
    # 读取图片
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise ValueError("无法读取图片")
    
    # 转为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 高斯模糊去噪
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 边缘检测
    edges = cv2.Canny(blurred, 30, 100)
    
    # 形态学操作，连接断裂的线条
    kernel = np.ones((2, 2), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.erode(edges, kernel, iterations=1)
    
    # 找到轮廓
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 创建白色背景
    height, width = img.shape[:2]
    sketch = np.ones((height, width), dtype=np.uint8) * 255
    
    # 绘制轮廓（黑色线条）
    if contours:
        # 找到最大的轮廓（假设是叶子）
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(sketch, [largest_contour], -1, 0, 2)
    
    # 叶脉检测（使用形态学梯度）
    morphed = cv2.morphologyEx(blurred, cv2.MORPH_GRADIENT, kernel)
    _, veins = cv2.threshold(morphed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 细化叶脉
    veins = cv2.erode(veins, kernel, iterations=1)
    
    # 只保留叶子内部的叶脉
    mask = np.zeros_like(sketch)
    if contours:
        cv2.drawContours(mask, [largest_contour], -1, 255, -1)
    veins = cv2.bitwise_and(255 - veins, mask)
    
    # 合并轮廓和叶脉
    sketch = cv2.bitwise_and(sketch, 255 - veins)
    
    # 反转颜色（黑线白底）
    sketch = 255 - sketch
    
    # 二值化，确保只有黑白两色
    _, sketch = cv2.threshold(sketch, 127, 255, cv2.THRESH_BINARY)
    
    # 转为 PIL Image
    sketch_img = Image.fromarray(sketch)
    
    # 转为字节流
    img_io = io.BytesIO()
    sketch_img.save(img_io, 'PNG')
    img_io.seek(0)
    
    return img_io

def detect_vein_type(image_bytes):
    """
    简单判断叶脉类型（平行或网状）
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 边缘检测
    edges = cv2.Canny(gray, 50, 150)
    
    # 检测直线（平行叶脉特征）
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=30, maxLineGap=10)
    
    if lines is not None and len(lines) > 5:
        # 计算线条的角度分布
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            angles.append(abs(angle))
        
        # 如果大部分线条角度接近，判断为平行叶脉
        angles_std = np.std(angles)
        if angles_std < 30:
            return "平行叶脉"
    
    return "网状叶脉"

@app.route('/')
def index():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>叶脉绘画助手</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body {
                font-family: "Microsoft YaHei", sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                display: flex;
                justify-content: center;
                align-items: center;
                padding: 20px;
            }
            .container {
                background: white;
                border-radius: 20px;
                padding: 40px;
                max-width: 800px;
                width: 100%;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            }
            h1 {
                text-align: center;
                color: #333;
                margin-bottom: 10px;
                font-size: 32px;
            }
            .subtitle {
                text-align: center;
                color: #666;
                margin-bottom: 30px;
            }
            .upload-area {
                border: 3px dashed #667eea;
                border-radius: 15px;
                padding: 60px 20px;
                text-align: center;
                cursor: pointer;
                transition: all 0.3s;
                background: #f8f9ff;
            }
            .upload-area:hover {
                border-color: #764ba2;
                background: #f0f2ff;
            }
            .upload-icon { font-size: 60px; margin-bottom: 20px; }
            .upload-text { font-size: 20px; color: #333; margin-bottom: 10px; }
            .upload-hint { font-size: 14px; color: #999; }
            #fileInput { display: none; }
            .preview-area { display: none; margin-top: 30px; }
            .image-container {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 20px;
                margin-bottom: 20px;
            }
            .image-box { text-align: center; }
            .image-box h3 { margin-bottom: 10px; color: #333; font-size: 18px; }
            .image-box img {
                max-width: 100%;
                border-radius: 10px;
                border: 2px solid #ddd;
            }
            .result-info {
                background: #f8f9ff;
                border-radius: 10px;
                padding: 20px;
                text-align: center;
            }
            .vein-type {
                font-size: 28px;
                font-weight: bold;
                color: #667eea;
                margin-bottom: 10px;
            }
            .btn-group { display: flex; gap: 10px; margin-top: 20px; }
            button {
                flex: 1;
                padding: 15px;
                font-size: 16px;
                border: none;
                border-radius: 10px;
                cursor: pointer;
                transition: all 0.3s;
                font-weight: bold;
            }
            .btn-primary { background: #667eea; color: white; }
            .btn-primary:hover { background: #5568d3; }
            .btn-secondary { background: #f0f0f0; color: #333; }
            .btn-secondary:hover { background: #e0e0e0; }
            .loading {
                display: none;
                text-align: center;
                padding: 40px;
            }
            .spinner {
                border: 4px solid #f3f3f3;
                border-top: 4px solid #667eea;
                border-radius: 50%;
                width: 50px;
                height: 50px;
                animation: spin 1s linear infinite;
                margin: 0 auto 20px;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            @media (max-width: 600px) {
                .image-container { grid-template-columns: 1fr; }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🌿 叶脉绘画助手</h1>
            <p class="subtitle">拍摄叶子，生成简笔画临摹图</p>
            
            <div class="upload-area" id="uploadArea">
                <div class="upload-icon">📸</div>
                <div class="upload-text">点击或拖拽上传叶子照片</div>
                <div class="upload-hint">支持 JPG、PNG 格式</div>
            </div>
            
            <input type="file" id="fileInput" accept="image/*">
            
            <div class="loading" id="loading">
                <div class="spinner"></div>
                <div>正在生成叶脉简笔画...</div>
            </div>
            
            <div class="preview-area" id="previewArea">
                <div class="image-container">
                    <div class="image-box">
                        <h3>📷 原始照片</h3>
                        <img id="originalImage" alt="原始照片">
                    </div>
                    <div class="image-box">
                        <h3>🎨 简笔画线稿</h3>
                        <img id="sketchImage" alt="简笔画">
                    </div>
                </div>
                
                <div class="result-info">
                    <div class="vein-type" id="veinType">网状叶脉</div>
                    <p style="color: #666;">这张图可以打印出来，让孩子照着画</p>
                </div>
                
                <div class="btn-group">
                    <button class="btn-primary" onclick="downloadSketch()">💾 下载简笔画</button>
                    <button class="btn-secondary" onclick="reset()">🔄 重新上传</button>
                </div>
            </div>
        </div>
        
        <script>
            const uploadArea = document.getElementById('uploadArea');
            const fileInput = document.getElementById('fileInput');
            const loading = document.getElementById('loading');
            const previewArea = document.getElementById('previewArea');
            const originalImage = document.getElementById('originalImage');
            const sketchImage = document.getElementById('sketchImage');
            const veinType = document.getElementById('veinType');
            
            let currentSketchBlob = null;
            
            uploadArea.addEventListener('click', () => fileInput.click());
            
            uploadArea.addEventListener('dragover', (e) => {
                e.preventDefault();
                uploadArea.style.background = '#e8ebff';
            });
            
            uploadArea.addEventListener('dragleave', () => {
                uploadArea.style.background = '#f8f9ff';
            });
            
            uploadArea.addEventListener('drop', (e) => {
                e.preventDefault();
                uploadArea.style.background = '#f8f9ff';
                const file = e.dataTransfer.files[0];
                if (file && file.type.startsWith('image/')) {
                    handleImage(file);
                }
            });
            
            fileInput.addEventListener('change', (e) => {
                const file = e.target.files[0];
                if (file) handleImage(file);
            });
            
            async function handleImage(file) {
                uploadArea.style.display = 'none';
                loading.style.display = 'block';
                
                const reader = new FileReader();
                reader.onload = (e) => {
                    originalImage.src = e.target.result;
                };
                reader.readAsDataURL(file);
                
                const formData = new FormData();
                formData.append('image', file);
                
                try {
                    const response = await fetch('/process', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const data = await response.json();
                    
                    sketchImage.src = 'data:image/png;base64,' + data.sketch;
                    veinType.textContent = data.vein_type;
                    currentSketchBlob = data.sketch;
                    
                    loading.style.display = 'none';
                    previewArea.style.display = 'block';
                } catch (error) {
                    alert('处理失败，请重试');
                    reset();
                }
            }
            
            function downloadSketch() {
                const link = document.createElement('a');
                link.download = '叶脉简笔画.png';
                link.href = 'data:image/png;base64,' + currentSketchBlob;
                link.click();
            }
            
            function reset() {
                uploadArea.style.display = 'block';
                previewArea.style.display = 'none';
                loading.style.display = 'none';
                fileInput.value = '';
            }
        </script>
    </body>
    </html>
    '''

@app.route('/process', methods=['POST'])
def process():
    if 'image' not in request.files:
        return jsonify({'error': '没有上传图片'}), 400
    
    file = request.files['image']
    image_bytes = file.read()
    
    try:
        # 生成简笔画
        sketch_io = extract_leaf_sketch(image_bytes)
        sketch_base64 = base64.b64encode(sketch_io.getvalue()).decode('utf-8')
        
        # 检测叶脉类型
        vein_type = detect_vein_type(image_bytes)
        
        return jsonify({
            'sketch': sketch_base64,
            'vein_type': vein_type
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
