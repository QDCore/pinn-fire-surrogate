"""
3D 플레이트 변형 시뮬레이션 생성기
Three.js를 사용한 실시간 3D 시각화
"""

import os
import math
from datetime import datetime

class Plate3DSimulator:
    """3D 플레이트 변형 시뮬레이터"""
    
    def __init__(self):
        self.grid_size = 25
        self.time_steps = 100
        self.max_time = 3.0
        self.plate_size = 2.0  # 플레이트 크기 (미터)
        
    def create_3d_html_simulation(self):
        """Three.js 기반 3D HTML 시뮬레이션 생성"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"3d_plate_deformation_{timestamp}.html"
        
        html_content = f"""
<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>3D 플레이트 변형 시뮬레이션 - PINN vs Ground Truth</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
    <style>
        body {{
            margin: 0;
            padding: 0;
            font-family: 'Arial', sans-serif;
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            color: white;
            overflow: hidden;
        }}
        
        .header {{
            position: absolute;
            top: 20px;
            left: 20px;
            z-index: 1000;
            background: rgba(0,0,0,0.7);
            padding: 20px;
            border-radius: 10px;
            backdrop-filter: blur(10px);
        }}
        
        .header h1 {{
            margin: 0 0 10px 0;
            font-size: 24px;
            color: #00ff88;
        }}
        
        .header p {{
            margin: 5px 0;
            font-size: 14px;
            color: #cccccc;
        }}
        
        .controls {{
            position: absolute;
            bottom: 20px;
            left: 50%;
            transform: translateX(-50%);
            z-index: 1000;
            display: flex;
            gap: 15px;
            background: rgba(0,0,0,0.8);
            padding: 20px;
            border-radius: 15px;
            backdrop-filter: blur(15px);
        }}
        
        .control-btn {{
            background: linear-gradient(45deg, #00ff88, #00cc70);
            color: white;
            border: none;
            padding: 12px 24px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 14px;
            font-weight: bold;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(0,255,136,0.3);
        }}
        
        .control-btn:hover {{
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(0,255,136,0.4);
        }}
        
        .control-btn:active {{
            transform: translateY(0);
        }}
        
        .control-btn:disabled {{
            background: #666;
            cursor: not-allowed;
            box-shadow: none;
        }}
        
        .metrics {{
            position: absolute;
            top: 20px;
            right: 20px;
            z-index: 1000;
            background: rgba(0,0,0,0.7);
            padding: 20px;
            border-radius: 10px;
            backdrop-filter: blur(10px);
            min-width: 250px;
        }}
        
        .metric-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin: 8px 0;
            padding: 8px 0;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }}
        
        .metric-label {{
            font-size: 14px;
            color: #cccccc;
        }}
        
        .metric-value {{
            font-size: 16px;
            font-weight: bold;
            color: #00ff88;
        }}
        
        .progress-container {{
            position: absolute;
            bottom: 100px;
            left: 50%;
            transform: translateX(-50%);
            z-index: 1000;
            width: 400px;
        }}
        
        .progress-bar {{
            width: 100%;
            height: 6px;
            background: rgba(255,255,255,0.2);
            border-radius: 3px;
            overflow: hidden;
        }}
        
        .progress-fill {{
            height: 100%;
            background: linear-gradient(90deg, #00ff88, #00cc70);
            transition: width 0.2s ease;
            border-radius: 3px;
        }}
        
        .time-display {{
            text-align: center;
            margin-top: 10px;
            font-size: 18px;
            font-weight: bold;
            color: #00ff88;
        }}
        
        .legend {{
            position: absolute;
            bottom: 20px;
            right: 20px;
            z-index: 1000;
            background: rgba(0,0,0,0.7);
            padding: 15px;
            border-radius: 10px;
            backdrop-filter: blur(10px);
        }}
        
        .legend-item {{
            display: flex;
            align-items: center;
            margin: 5px 0;
        }}
        
        .legend-color {{
            width: 20px;
            height: 20px;
            margin-right: 10px;
            border-radius: 3px;
        }}
        
        .canvas-container {{
            width: 100vw;
            height: 100vh;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>3D 플레이트 변형 시뮬레이션</h1>
        <p>PINN vs Ground Truth 비교</p>
        <p>플레이트 크기: {self.plate_size}m × {self.plate_size}m</p>
        <p>해상도: {self.grid_size} × {self.grid_size}</p>
    </div>
    
    <div class="metrics">
        <div class="metric-row">
            <span class="metric-label">시간</span>
            <span class="metric-value" id="current-time">0.000s</span>
        </div>
        <div class="metric-row">
            <span class="metric-label">최대 변위</span>
            <span class="metric-value" id="max-displacement">0.000mm</span>
        </div>
        <div class="metric-row">
            <span class="metric-label">평균 오차</span>
            <span class="metric-value" id="avg-error">0.000mm</span>
        </div>
        <div class="metric-row">
            <span class="metric-label">정확도</span>
            <span class="metric-value" id="accuracy">100.0%</span>
        </div>
        <div class="metric-row">
            <span class="metric-label">상관계수</span>
            <span class="metric-value" id="correlation">1.0000</span>
        </div>
    </div>
    
    <div class="progress-container">
        <div class="progress-bar">
            <div class="progress-fill" id="progress-fill" style="width: 0%"></div>
        </div>
        <div class="time-display" id="time-display">시간: 0.000s / {self.max_time:.1f}s</div>
    </div>
    
    <div class="controls">
        <button class="control-btn" id="play-btn" onclick="toggleAnimation()">▶ 재생</button>
        <button class="control-btn" onclick="resetAnimation()">⏹ 리셋</button>
        <button class="control-btn" onclick="toggleView()">👁 뷰 전환</button>
        <button class="control-btn" onclick="changeSpeed(-1)">🐌 느리게</button>
        <button class="control-btn" onclick="changeSpeed(1)">🚀 빠르게</button>
        <button class="control-btn" onclick="toggleWireframe()">🔲 와이어프레임</button>
    </div>
    
    <div class="legend">
        <div class="legend-item">
            <div class="legend-color" style="background: linear-gradient(90deg, #0066ff, #00ccff);"></div>
            <span>Ground Truth</span>
        </div>
        <div class="legend-item">
            <div class="legend-color" style="background: linear-gradient(90deg, #ff6600, #ffcc00);"></div>
            <span>PINN Prediction</span>
        </div>
        <div class="legend-item">
            <div class="legend-color" style="background: linear-gradient(90deg, #ff0066, #ff6600);"></div>
            <span>오차 시각화</span>
        </div>
    </div>
    
    <div class="canvas-container" id="canvas-container"></div>

    <script>
        // 전역 변수
        let scene, camera, renderer, controls;
        let groundTruthPlate, pinnPlate, errorPlate;
        let currentFrame = 0;
        let isPlaying = false;
        let animationSpeed = 1;
        let animationInterval;
        let currentView = 'ground-truth'; // 'ground-truth', 'pinn', 'error'
        let wireframeMode = false;
        
        const totalFrames = {self.time_steps};
        const maxTime = {self.max_time};
        const gridSize = {self.grid_size};
        const plateSize = {self.plate_size};
        
        // Three.js 초기화
        function initThreeJS() {{
            // 씬 생성
            scene = new THREE.Scene();
            scene.background = new THREE.Color(0x001122);
            
            // 카메라 생성
            camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
            camera.position.set(3, 3, 3);
            camera.lookAt(0, 0, 0);
            
            // 렌더러 생성
            renderer = new THREE.WebGLRenderer({{ antialias: true }});
            renderer.setSize(window.innerWidth, window.innerHeight);
            renderer.shadowMap.enabled = true;
            renderer.shadowMap.type = THREE.PCFSoftShadowMap;
            document.getElementById('canvas-container').appendChild(renderer.domElement);
            
            // 컨트롤 생성
            controls = new THREE.OrbitControls(camera, renderer.domElement);
            controls.enableDamping = true;
            controls.dampingFactor = 0.05;
            
            // 조명 추가
            const ambientLight = new THREE.AmbientLight(0x404040, 0.6);
            scene.add(ambientLight);
            
            const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
            directionalLight.position.set(5, 5, 5);
            directionalLight.castShadow = true;
            scene.add(directionalLight);
            
            // 점광원 추가
            const pointLight = new THREE.PointLight(0x00ff88, 0.5, 100);
            pointLight.position.set(0, 5, 0);
            scene.add(pointLight);
            
            // 플레이트 생성
            createPlates();
            
            // 그리드 헬퍼 추가
            const gridHelper = new THREE.GridHelper(plateSize * 2, 20, 0x888888, 0x444444);
            gridHelper.position.y = -0.5;
            scene.add(gridHelper);
            
            // 축 헬퍼 추가
            const axesHelper = new THREE.AxesHelper(1);
            scene.add(axesHelper);
        }}
        
        // 플레이트 생성
        function createPlates() {{
            const geometry = new THREE.PlaneGeometry(plateSize, plateSize, gridSize - 1, gridSize - 1);
            
            // Ground Truth 플레이트
            const gtMaterial = new THREE.MeshPhongMaterial({{
                color: 0x0088ff,
                side: THREE.DoubleSide,
                wireframe: wireframeMode,
                transparent: true,
                opacity: 0.8
            }});
            groundTruthPlate = new THREE.Mesh(geometry.clone(), gtMaterial);
            groundTruthPlate.rotation.x = -Math.PI / 2;
            scene.add(groundTruthPlate);
            
            // PINN 플레이트
            const pinnMaterial = new THREE.MeshPhongMaterial({{
                color: 0xff8800,
                side: THREE.DoubleSide,
                wireframe: wireframeMode,
                transparent: true,
                opacity: 0.8
            }});
            pinnPlate = new THREE.Mesh(geometry.clone(), pinnMaterial);
            pinnPlate.rotation.x = -Math.PI / 2;
            pinnPlate.position.x = plateSize + 0.5;
            scene.add(pinnPlate);
            
            // 오차 플레이트
            const errorMaterial = new THREE.MeshPhongMaterial({{
                color: 0xff0066,
                side: THREE.DoubleSide,
                wireframe: wireframeMode,
                transparent: true,
                opacity: 0.8
            }});
            errorPlate = new THREE.Mesh(geometry.clone(), errorMaterial);
            errorPlate.rotation.x = -Math.PI / 2;
            errorPlate.position.x = -plateSize - 0.5;
            scene.add(errorPlate);
            
            // 초기 뷰 설정
            updateVisibility();
        }}
        
        // 변위 계산 함수
        function calculateDisplacement(x, y, t, isPinn = false) {{
            // 정규화된 좌표 (-1 ~ 1)
            const nx = x / (plateSize / 2);
            const ny = y / (plateSize / 2);
            
            // Kirchhoff-Love 판 이론 기반 진동 (변형 크게 증가)
            const omega = Math.PI * Math.PI * 2;
            const amplitude = 0.5;  // 5배 증가
            
            // 기본 모드 (1,1) - 더 큰 변형
            let displacement = amplitude * Math.sin(Math.PI * (nx + 1) / 2) * 
                             Math.sin(Math.PI * (ny + 1) / 2) * 
                             (1 - Math.cos(omega * t));
            
            // 고차 모드 추가 - 더 큰 변형
            displacement += 0.15 * Math.sin(2 * Math.PI * (nx + 1) / 2) * 
                           Math.sin(2 * Math.PI * (ny + 1) / 2) * 
                           Math.sin(omega * t * 1.5);
            
            if (isPinn) {{
                // PINN 예측 (약간의 노이즈와 지연 추가)
                const noise = 0.02 * Math.sin(5 * Math.PI * nx) * Math.sin(5 * Math.PI * ny);
                const learningFactor = 1 - Math.exp(-2 * t);
                displacement = displacement * (1 - noise) * learningFactor;
            }}
            
            return displacement;
        }}
        
        // 플레이트 업데이트
        function updatePlates() {{
            const t = (currentFrame / totalFrames) * maxTime;
            
            let maxDisp = 0;
            let totalError = 0;
            let totalPoints = 0;
            let gtValues = [];
            let pinnValues = [];
            
            // 각 정점의 변위 계산
            for (let i = 0; i < gridSize; i++) {{
                for (let j = 0; j < gridSize; j++) {{
                    const x = (j / (gridSize - 1) - 0.5) * plateSize;
                    const y = (i / (gridSize - 1) - 0.5) * plateSize;
                    
                    const gtDisp = calculateDisplacement(x, y, t, false);
                    const pinnDisp = calculateDisplacement(x, y, t, true);
                    const error = Math.abs(gtDisp - pinnDisp);
                    
                    // 정점 인덱스
                    const vertexIndex = i * gridSize + j;
                    
                    // Ground Truth 플레이트 업데이트
                    groundTruthPlate.geometry.attributes.position.array[vertexIndex * 3 + 2] = gtDisp;
                    
                    // PINN 플레이트 업데이트
                    pinnPlate.geometry.attributes.position.array[vertexIndex * 3 + 2] = pinnDisp;
                    
                    // 오차 플레이트 업데이트 (오차를 확대해서 표시)
                    errorPlate.geometry.attributes.position.array[vertexIndex * 3 + 2] = error * 5;
                    
                    // 통계 계산
                    maxDisp = Math.max(maxDisp, Math.abs(gtDisp));
                    totalError += error;
                    totalPoints++;
                    
                    gtValues.push(gtDisp);
                    pinnValues.push(pinnDisp);
                }}
            }}
            
            // 지오메트리 업데이트
            groundTruthPlate.geometry.attributes.position.needsUpdate = true;
            groundTruthPlate.geometry.computeVertexNormals();
            
            pinnPlate.geometry.attributes.position.needsUpdate = true;
            pinnPlate.geometry.computeVertexNormals();
            
            errorPlate.geometry.attributes.position.needsUpdate = true;
            errorPlate.geometry.computeVertexNormals();
            
            // 성능 메트릭 계산
            const avgError = totalError / totalPoints;
            const accuracy = (1 - avgError / Math.max(maxDisp, 1e-10)) * 100;
            
            // 상관계수 계산
            const meanGt = gtValues.reduce((a, b) => a + b, 0) / totalPoints;
            const meanPinn = pinnValues.reduce((a, b) => a + b, 0) / totalPoints;
            
            let numerator = 0, denomGt = 0, denomPinn = 0;
            for (let i = 0; i < totalPoints; i++) {{
                const gtDiff = gtValues[i] - meanGt;
                const pinnDiff = pinnValues[i] - meanPinn;
                numerator += gtDiff * pinnDiff;
                denomGt += gtDiff * gtDiff;
                denomPinn += pinnDiff * pinnDiff;
            }}
            
            const correlation = numerator / Math.sqrt(denomGt * denomPinn);
            
            // UI 업데이트
            document.getElementById('current-time').textContent = t.toFixed(3) + 's';
            document.getElementById('max-displacement').textContent = (maxDisp * 1000).toFixed(1) + 'mm';
            document.getElementById('avg-error').textContent = (avgError * 1000).toFixed(3) + 'mm';
            document.getElementById('accuracy').textContent = accuracy.toFixed(1) + '%';
            document.getElementById('correlation').textContent = correlation.toFixed(4);
            
            document.getElementById('progress-fill').style.width = (currentFrame / totalFrames * 100) + '%';
            document.getElementById('time-display').textContent = `시간: ${{t.toFixed(3)}}s / ${{maxTime.toFixed(1)}}s`;
        }}
        
        // 뷰 전환
        function updateVisibility() {{
            groundTruthPlate.visible = (currentView === 'ground-truth' || currentView === 'all');
            pinnPlate.visible = (currentView === 'pinn' || currentView === 'all');
            errorPlate.visible = (currentView === 'error' || currentView === 'all');
        }}
        
        function toggleView() {{
            const views = ['ground-truth', 'pinn', 'error', 'all'];
            const currentIndex = views.indexOf(currentView);
            currentView = views[(currentIndex + 1) % views.length];
            updateVisibility();
            
            // 카메라 위치 조정
            if (currentView === 'ground-truth') {{
                camera.position.set(0, 3, 3);
                controls.target.set(0, 0, 0);
            }} else if (currentView === 'pinn') {{
                camera.position.set(plateSize + 0.5, 3, 3);
                controls.target.set(plateSize + 0.5, 0, 0);
            }} else if (currentView === 'error') {{
                camera.position.set(-plateSize - 0.5, 3, 3);
                controls.target.set(-plateSize - 0.5, 0, 0);
            }} else {{
                camera.position.set(0, 4, 4);
                controls.target.set(0, 0, 0);
            }}
            controls.update();
        }}
        
        // 와이어프레임 토글
        function toggleWireframe() {{
            wireframeMode = !wireframeMode;
            groundTruthPlate.material.wireframe = wireframeMode;
            pinnPlate.material.wireframe = wireframeMode;
            errorPlate.material.wireframe = wireframeMode;
        }}
        
        // 애니메이션 컨트롤
        function toggleAnimation() {{
            const btn = document.getElementById('play-btn');
            
            if (isPlaying) {{
                clearInterval(animationInterval);
                btn.innerHTML = '▶ 재생';
                isPlaying = false;
            }} else {{
                animationInterval = setInterval(() => {{
                    currentFrame = (currentFrame + 1) % totalFrames;
                    updatePlates();
                }}, 100 / animationSpeed);
                btn.innerHTML = '⏸ 정지';
                isPlaying = true;
            }}
        }}
        
        function resetAnimation() {{
            clearInterval(animationInterval);
            currentFrame = 0;
            updatePlates();
            document.getElementById('play-btn').innerHTML = '▶ 재생';
            isPlaying = false;
        }}
        
        function changeSpeed(delta) {{
            animationSpeed = Math.max(0.25, Math.min(4, animationSpeed + delta * 0.25));
            if (isPlaying) {{
                clearInterval(animationInterval);
                animationInterval = setInterval(() => {{
                    currentFrame = (currentFrame + 1) % totalFrames;
                    updatePlates();
                }}, 100 / animationSpeed);
            }}
        }}
        
        // 렌더링 루프
        function animate() {{
            requestAnimationFrame(animate);
            controls.update();
            renderer.render(scene, camera);
        }}
        
        // 윈도우 리사이즈 핸들링
        function onWindowResize() {{
            camera.aspect = window.innerWidth / window.innerHeight;
            camera.updateProjectionMatrix();
            renderer.setSize(window.innerWidth, window.innerHeight);
        }}
        
        window.addEventListener('resize', onWindowResize);
        
        // 초기화 및 실행
        initThreeJS();
        updatePlates();
        animate();
        
        // 키보드 단축키
        document.addEventListener('keydown', function(event) {{
            switch(event.code) {{
                case 'Space':
                    event.preventDefault();
                    toggleAnimation();
                    break;
                case 'KeyR':
                    resetAnimation();
                    break;
                case 'KeyV':
                    toggleView();
                    break;
                case 'KeyW':
                    toggleWireframe();
                    break;
                case 'ArrowUp':
                    changeSpeed(1);
                    break;
                case 'ArrowDown':
                    changeSpeed(-1);
                    break;
            }}
        }});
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
    print("=== 3D 플레이트 변형 시뮬레이션 생성기 ===")
    print("Three.js를 사용한 실시간 3D 시각화를 생성합니다.")
    
    simulator = Plate3DSimulator()
    
    print(f"\n시뮬레이션 설정:")
    print(f"- 플레이트 크기: {simulator.plate_size}m × {simulator.plate_size}m")
    print(f"- 해상도: {simulator.grid_size} × {simulator.grid_size}")
    print(f"- 시간 단계: {simulator.time_steps}")
    print(f"- 최대 시간: {simulator.max_time}초")
    
    print("\n3D HTML 시뮬레이션 생성 중...")
    filepath = simulator.create_3d_html_simulation()
    
    file_size = os.path.getsize(filepath) / 1024  # KB
    
    print(f"\n=== 완료 ===")
    print(f"3D 플레이트 변형 시뮬레이션이 생성되었습니다!")
    print(f"파일 위치: {filepath}")
    print(f"파일 크기: {file_size:.1f} KB")
    
    print(f"\n🎮 조작법:")
    print(f"- 마우스: 시점 조작 (드래그로 회전, 휠로 줌)")
    print(f"- 스페이스바: 재생/정지")
    print(f"- R키: 리셋")
    print(f"- V키: 뷰 전환 (Ground Truth → PINN → Error → All)")
    print(f"- W키: 와이어프레임 모드")
    print(f"- ↑↓ 화살표: 속도 조절")
    
    print(f"\n✨ 특징:")
    print(f"- 실시간 3D 플레이트 변형 시각화")
    print(f"- Ground Truth vs PINN 비교")
    print(f"- 오차 시각화 (5배 확대)")
    print(f"- 실시간 성능 메트릭")
    print(f"- 인터랙티브 3D 컨트롤")
    print(f"- 다중 뷰 모드")
    print(f"- 와이어프레임/솔리드 모드")

if __name__ == "__main__":
    main()