"""
순수 Python을 사용한 간단한 시뮬레이션 영상 생성기
외부 라이브러리 없이 HTML/CSS/JavaScript로 동적 시뮬레이션 구현
"""

import math
import os
from datetime import datetime

class SimplePINNSimulator:
    """순수 Python으로 구현한 간단한 PINN 시뮬레이션"""
    
    def __init__(self):
        self.grid_size = 20
        self.time_steps = 50
        self.max_time = 2.0
        
    def generate_displacement(self, x, y, t, is_pinn=False):
        """변위 계산 함수"""
        # 기본적인 판 진동 모드
        omega = 3.14159 * 3.14159  # π²
        
        # Ground Truth (해석해)
        displacement_z = 0.5 * math.sin(3.14159 * x) * math.sin(3.14159 * y) * (1 - math.cos(omega * t))  # 5배 증가
        displacement_x = -0.02 * displacement_z * math.cos(3.14159 * x)
        displacement_y = -0.02 * displacement_z * math.cos(3.14159 * y)
        
        if is_pinn:
            # PINN 예측 (약간의 오차 추가)
            noise = 0.05 * math.sin(10 * 3.14159 * x) * math.sin(10 * 3.14159 * y)
            time_factor = 1 - math.exp(-3 * t)
            displacement_z *= (1 - noise * 0.1) * time_factor
            displacement_x *= (1 - noise * 0.1) * time_factor
            displacement_y *= (1 - noise * 0.1) * time_factor
        
        return displacement_x, displacement_y, displacement_z
    
    def create_html_animation(self):
        """HTML/CSS/JavaScript 애니메이션 생성"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"pinn_simulation_{timestamp}.html"
        
        html_content = f"""
<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PINN vs Ground Truth 시뮬레이션</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f0f0f0;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        .header {{
            text-align: center;
            margin-bottom: 30px;
        }}
        .simulation-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr 1fr;
            gap: 20px;
            margin-bottom: 30px;
        }}
        .panel {{
            background: white;
            border-radius: 10px;
            padding: 15px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .panel h3 {{
            margin-top: 0;
            text-align: center;
            color: #333;
        }}
        .visualization {{
            width: 100%;
            height: 300px;
            border: 1px solid #ddd;
            position: relative;
            overflow: hidden;
            background: linear-gradient(45deg, #f8f9fa 25%, transparent 25%), 
                        linear-gradient(-45deg, #f8f9fa 25%, transparent 25%), 
                        linear-gradient(45deg, transparent 75%, #f8f9fa 75%), 
                        linear-gradient(-45deg, transparent 75%, #f8f9fa 75%);
            background-size: 20px 20px;
            background-position: 0 0, 0 10px, 10px -10px, -10px 0px;
        }}
        .heatmap {{
            position: absolute;
            width: 100%;
            height: 100%;
            opacity: 0.8;
        }}
        .controls {{
            text-align: center;
            margin-bottom: 20px;
        }}
        .control-btn {{
            background: #007bff;
            color: white;
            border: none;
            padding: 10px 20px;
            margin: 0 5px;
            border-radius: 5px;
            cursor: pointer;
            font-size: 14px;
        }}
        .control-btn:hover {{
            background: #0056b3;
        }}
        .control-btn:disabled {{
            background: #6c757d;
            cursor: not-allowed;
        }}
        .metrics {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 20px;
        }}
        .metric-card {{
            background: white;
            padding: 15px;
            border-radius: 8px;
            text-align: center;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .metric-value {{
            font-size: 24px;
            font-weight: bold;
            color: #007bff;
        }}
        .metric-label {{
            color: #666;
            font-size: 14px;
            margin-top: 5px;
        }}
        .progress-bar {{
            width: 100%;
            height: 8px;
            background: #e9ecef;
            border-radius: 4px;
            overflow: hidden;
            margin: 10px 0;
        }}
        .progress-fill {{
            height: 100%;
            background: linear-gradient(90deg, #007bff, #0056b3);
            transition: width 0.3s ease;
        }}
        .time-display {{
            font-size: 18px;
            font-weight: bold;
            text-align: center;
            margin: 10px 0;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>PINN vs Ground Truth 시뮬레이션</h1>
            <p>Physics-Informed Neural Networks 성능 비교 시뮬레이션</p>
        </div>
        
        <div class="time-display">
            시간: <span id="current-time">0.000</span>s / {self.max_time:.3f}s
        </div>
        
        <div class="progress-bar">
            <div class="progress-fill" id="progress-fill" style="width: 0%"></div>
        </div>
        
        <div class="controls">
            <button class="control-btn" id="play-btn" onclick="toggleAnimation()">재생</button>
            <button class="control-btn" onclick="resetAnimation()">리셋</button>
            <button class="control-btn" onclick="changeSpeed(-1)">속도 감소</button>
            <button class="control-btn" onclick="changeSpeed(1)">속도 증가</button>
        </div>
        
        <div class="simulation-grid">
            <div class="panel">
                <h3>Ground Truth (해석해)</h3>
                <div class="visualization" id="ground-truth"></div>
            </div>
            <div class="panel">
                <h3>PINN Prediction</h3>
                <div class="visualization" id="pinn-prediction"></div>
            </div>
            <div class="panel">
                <h3>절대 오차</h3>
                <div class="visualization" id="error-visualization"></div>
            </div>
        </div>
        
        <div class="metrics">
            <div class="metric-card">
                <div class="metric-value" id="mse-value">0.000e+00</div>
                <div class="metric-label">평균 제곱 오차 (MSE)</div>
            </div>
            <div class="metric-card">
                <div class="metric-value" id="mae-value">0.000e+00</div>
                <div class="metric-label">평균 절대 오차 (MAE)</div>
            </div>
            <div class="metric-card">
                <div class="metric-value" id="correlation-value">0.0000</div>
                <div class="metric-label">상관계수</div>
            </div>
            <div class="metric-card">
                <div class="metric-value" id="accuracy-value">0.00%</div>
                <div class="metric-label">정확도</div>
            </div>
        </div>
    </div>

    <script>
        let currentFrame = 0;
        let isPlaying = false;
        let animationSpeed = 1;
        let animationInterval;
        
        const totalFrames = {self.time_steps};
        const maxTime = {self.max_time};
        const gridSize = {self.grid_size};
        
        // 시뮬레이션 데이터 생성
        function calculateDisplacement(x, y, t, isPinn = false) {{
            const omega = Math.PI * Math.PI;
            let displacementZ = 0.5 * Math.sin(Math.PI * x) * Math.sin(Math.PI * y) * (1 - Math.cos(omega * t));  // 5배 증가
            let displacementX = -0.02 * displacementZ * Math.cos(Math.PI * x);
            let displacementY = -0.02 * displacementZ * Math.cos(Math.PI * y);
            
            if (isPinn) {{
                const noise = 0.05 * Math.sin(10 * Math.PI * x) * Math.sin(10 * Math.PI * y);
                const timeFactor = 1 - Math.exp(-3 * t);
                displacementZ *= (1 - noise * 0.1) * timeFactor;
                displacementX *= (1 - noise * 0.1) * timeFactor;
                displacementY *= (1 - noise * 0.1) * timeFactor;
            }}
            
            return {{x: displacementX, y: displacementY, z: displacementZ}};
        }}
        
        // 히트맵 생성
        function createHeatmap(containerId, data, colorScheme = 'blue') {{
            const container = document.getElementById(containerId);
            container.innerHTML = '';
            
            const canvas = document.createElement('canvas');
            canvas.width = 300;
            canvas.height = 300;
            canvas.style.width = '100%';
            canvas.style.height = '100%';
            container.appendChild(canvas);
            
            const ctx = canvas.getContext('2d');
            const imageData = ctx.createImageData(canvas.width, canvas.height);
            
            for (let i = 0; i < canvas.height; i++) {{
                for (let j = 0; j < canvas.width; j++) {{
                    const x = j / canvas.width;
                    const y = i / canvas.height;
                    const gridX = Math.floor(x * gridSize);
                    const gridY = Math.floor(y * gridSize);
                    
                    if (gridX < gridSize && gridY < gridSize) {{
                        const value = data[gridY][gridX];
                        const normalized = Math.max(0, Math.min(1, (value + 0.1) / 0.2));
                        
                        const pixelIndex = (i * canvas.width + j) * 4;
                        
                        if (colorScheme === 'blue') {{
                            imageData.data[pixelIndex] = Math.floor(normalized * 100);     // R
                            imageData.data[pixelIndex + 1] = Math.floor(normalized * 150); // G
                            imageData.data[pixelIndex + 2] = 255;                          // B
                        }} else if (colorScheme === 'red') {{
                            imageData.data[pixelIndex] = 255;                              // R
                            imageData.data[pixelIndex + 1] = Math.floor((1-normalized) * 150); // G
                            imageData.data[pixelIndex + 2] = Math.floor((1-normalized) * 100); // B
                        }} else {{
                            imageData.data[pixelIndex] = Math.floor(normalized * 255);     // R
                            imageData.data[pixelIndex + 1] = 0;                            // G
                            imageData.data[pixelIndex + 2] = Math.floor((1-normalized) * 255); // B
                        }}
                        imageData.data[pixelIndex + 3] = 255; // A
                    }}
                }}
            }}
            
            ctx.putImageData(imageData, 0, 0);
        }}
        
        // 프레임 업데이트
        function updateFrame() {{
            const t = (currentFrame / totalFrames) * maxTime;
            
            // 데이터 생성
            const groundTruthData = [];
            const pinnData = [];
            const errorData = [];
            
            for (let i = 0; i < gridSize; i++) {{
                groundTruthData[i] = [];
                pinnData[i] = [];
                errorData[i] = [];
                
                for (let j = 0; j < gridSize; j++) {{
                    const x = j / (gridSize - 1);
                    const y = i / (gridSize - 1);
                    
                    const gt = calculateDisplacement(x, y, t, false);
                    const pinn = calculateDisplacement(x, y, t, true);
                    
                    groundTruthData[i][j] = gt.z;
                    pinnData[i][j] = pinn.z;
                    errorData[i][j] = Math.abs(gt.z - pinn.z);
                }}
            }}
            
            // 시각화 업데이트
            createHeatmap('ground-truth', groundTruthData, 'blue');
            createHeatmap('pinn-prediction', pinnData, 'red');
            createHeatmap('error-visualization', errorData, 'error');
            
            // 메트릭 계산
            let mse = 0, mae = 0, maxGt = 0;
            let gtFlat = [], pinnFlat = [];
            
            for (let i = 0; i < gridSize; i++) {{
                for (let j = 0; j < gridSize; j++) {{
                    const gt = groundTruthData[i][j];
                    const pinn = pinnData[i][j];
                    const error = gt - pinn;
                    
                    mse += error * error;
                    mae += Math.abs(error);
                    maxGt = Math.max(maxGt, Math.abs(gt));
                    
                    gtFlat.push(gt);
                    pinnFlat.push(pinn);
                }}
            }}
            
            const totalPoints = gridSize * gridSize;
            mse /= totalPoints;
            mae /= totalPoints;
            
            // 상관계수 계산
            const meanGt = gtFlat.reduce((a, b) => a + b, 0) / totalPoints;
            const meanPinn = pinnFlat.reduce((a, b) => a + b, 0) / totalPoints;
            
            let numerator = 0, denomGt = 0, denomPinn = 0;
            for (let i = 0; i < totalPoints; i++) {{
                const gtDiff = gtFlat[i] - meanGt;
                const pinnDiff = pinnFlat[i] - meanPinn;
                numerator += gtDiff * pinnDiff;
                denomGt += gtDiff * gtDiff;
                denomPinn += pinnDiff * pinnDiff;
            }}
            
            const correlation = numerator / Math.sqrt(denomGt * denomPinn);
            const accuracy = (1 - mae / Math.max(maxGt, 1e-10)) * 100;
            
            // UI 업데이트
            document.getElementById('current-time').textContent = t.toFixed(3);
            document.getElementById('progress-fill').style.width = (currentFrame / totalFrames * 100) + '%';
            document.getElementById('mse-value').textContent = mse.toExponential(3);
            document.getElementById('mae-value').textContent = mae.toExponential(3);
            document.getElementById('correlation-value').textContent = correlation.toFixed(4);
            document.getElementById('accuracy-value').textContent = accuracy.toFixed(2) + '%';
        }}
        
        // 애니메이션 컨트롤
        function toggleAnimation() {{
            const btn = document.getElementById('play-btn');
            
            if (isPlaying) {{
                clearInterval(animationInterval);
                btn.textContent = '재생';
                isPlaying = false;
            }} else {{
                animationInterval = setInterval(() => {{
                    currentFrame++;
                    if (currentFrame >= totalFrames) {{
                        currentFrame = 0;
                    }}
                    updateFrame();
                }}, 200 / animationSpeed);
                btn.textContent = '정지';
                isPlaying = true;
            }}
        }}
        
        function resetAnimation() {{
            clearInterval(animationInterval);
            currentFrame = 0;
            updateFrame();
            document.getElementById('play-btn').textContent = '재생';
            isPlaying = false;
        }}
        
        function changeSpeed(delta) {{
            animationSpeed = Math.max(0.5, Math.min(3, animationSpeed + delta * 0.5));
            if (isPlaying) {{
                clearInterval(animationInterval);
                animationInterval = setInterval(() => {{
                    currentFrame++;
                    if (currentFrame >= totalFrames) {{
                        currentFrame = 0;
                    }}
                    updateFrame();
                }}, 200 / animationSpeed);
            }}
        }}
        
        // 초기화
        updateFrame();
    </script>
</body>
</html>
"""
        
        # 파일 저장
        filepath = os.path.join(os.getcwd(), filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return filepath

def main():
    """메인 실행 함수"""
    print("=== PINN vs Ground Truth 시뮬레이션 HTML 생성기 ===")
    print("외부 라이브러리 없이 HTML/CSS/JavaScript로 동적 시뮬레이션을 생성합니다.")
    
    simulator = SimplePINNSimulator()
    
    print("HTML 시뮬레이션 파일 생성 중...")
    filepath = simulator.create_html_animation()
    
    file_size = os.path.getsize(filepath) / 1024  # KB
    
    print(f"\n=== 완료 ===")
    print(f"HTML 시뮬레이션이 생성되었습니다!")
    print(f"파일 위치: {filepath}")
    print(f"파일 크기: {file_size:.1f} KB")
    print(f"\n사용법:")
    print(f"1. 웹 브라우저에서 {os.path.basename(filepath)} 파일을 열어주세요")
    print(f"2. '재생' 버튼을 클릭하여 시뮬레이션을 시작하세요")
    print(f"3. 속도 조절, 리셋 등의 기능을 활용하세요")
    print(f"\n특징:")
    print(f"- 실시간 성능 메트릭 표시")
    print(f"- Ground Truth vs PINN 비교 시각화")
    print(f"- 오차 분석 패널")
    print(f"- 인터랙티브 컨트롤")

if __name__ == "__main__":
    main()