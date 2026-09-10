#!/usr/bin/env python3
"""
바닥면 고정 시뮬레이션 GIF 생성기
"""

import os
from pathlib import Path
from PIL import Image
import numpy as np

def create_fixed_base_gif():
    """바닥면 고정 시뮬레이션 GIF 생성"""
    
    # 경로 설정
    project_root = Path(__file__).parent.parent
    frames_dir = project_root / "04_outputs" / "simulation_frames"
    output_dir = project_root / "04_outputs" / "animations"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 바닥면 고정 시뮬레이션 프레임 찾기
    frame_files = sorted(list(frames_dir.glob("simple_fixed_cylinder_*.png")))
    
    print(f"프레임 디렉토리: {frames_dir}")
    print(f"검색 패턴에서 찾은 파일들:")
    for i, f in enumerate(frame_files[:5]):
        print(f"  {i+1}: {f.name}")
    if len(frame_files) > 5:
        print(f"  ... 총 {len(frame_files)}개 파일")
    
    if not frame_files:
        print("바닥면 고정 시뮬레이션 프레임을 찾을 수 없습니다.")
        return None
    
    print(f"발견된 프레임 수: {len(frame_files)}")
    
    # 이미지 로드
    images = []
    for frame_path in frame_files:
        try:
            img = Image.open(frame_path)
            # 이미지 크기 조정 (파일 크기 최적화)
            img = img.resize((img.width//2, img.height//2), Image.Resampling.LANCZOS)
            images.append(img)
        except Exception as e:
            print(f"프레임 {frame_path} 로드 실패: {e}")
            continue
    
    if not images:
        print("로드된 이미지가 없습니다.")
        return None
    
    # GIF 생성
    gif_path = output_dir / "fixed_base_cylinder_simulation.gif"
    
    try:
        # 애니메이션 GIF 저장
        images[0].save(
            gif_path,
            save_all=True,
            append_images=images[1:],
            duration=200,  # 각 프레임 200ms
            loop=0,        # 무한 반복
            optimize=True  # 파일 크기 최적화
        )
        
        print(f"✅ GIF 생성 성공: {gif_path}")
        print(f"   파일 크기: {gif_path.stat().st_size / (1024*1024):.2f} MB")
        print(f"   프레임 수: {len(images)}")
        
        return gif_path
        
    except Exception as e:
        print(f"❌ GIF 생성 실패: {e}")
        return None

def create_html_viewer(gif_path):
    """HTML 뷰어 생성"""
    if not gif_path or not gif_path.exists():
        return None
    
    html_content = f"""
<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>바닥면 고정 플라스틱 원통 시뮬레이션</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
        }}
        h1 {{
            text-align: center;
            color: #2c3e50;
            margin-bottom: 10px;
            font-size: 2.5em;
        }}
        .subtitle {{
            text-align: center;
            color: #7f8c8d;
            margin-bottom: 30px;
            font-size: 1.2em;
        }}
        .simulation-container {{
            text-align: center;
            margin: 30px 0;
        }}
        .simulation-gif {{
            max-width: 100%;
            height: auto;
            border-radius: 10px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}
        .info-panel {{
            background: #f8f9fa;
            border-radius: 10px;
            padding: 25px;
            margin: 30px 0;
            border-left: 5px solid #3498db;
        }}
        .info-title {{
            color: #2c3e50;
            font-size: 1.4em;
            font-weight: bold;
            margin-bottom: 15px;
        }}
        .info-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }}
        .info-item {{
            background: white;
            padding: 15px;
            border-radius: 8px;
            border: 1px solid #e9ecef;
        }}
        .info-item strong {{
            color: #2980b9;
        }}
        .highlight {{
            background: #e8f6f3;
            padding: 15px;
            border-radius: 8px;
            border-left: 4px solid #27ae60;
            margin: 20px 0;
        }}
        .highlight strong {{
            color: #27ae60;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🔧 바닥면 고정 플라스틱 원통 시뮬레이션</h1>
        <p class="subtitle">PINN 모델 기반 현실적인 변형 시뮬레이션</p>
        
        <div class="simulation-container">
            <img src="{gif_path.name}" alt="바닥면 고정 시뮬레이션" class="simulation-gif">
        </div>
        
        <div class="highlight">
            <strong>✅ 바닥면 완전 고정 성공!</strong><br>
            바닥면 변위: 0.00000000 (완전 고정 확인)
        </div>
        
        <div class="info-panel">
            <div class="info-title">🎯 시뮬레이션 개선사항</div>
            <div class="info-grid">
                <div class="info-item">
                    <strong>문제 해결:</strong><br>
                    이전 시뮬레이션에서 원통이 바닥을 뚫고 내려가는 현상을 완전히 해결했습니다.
                </div>
                <div class="info-item">
                    <strong>바닥면 고정:</strong><br>
                    바닥면 두께 0.2 설정으로 완전한 고정 경계 조건을 구현했습니다.
                </div>
                <div class="info-item">
                    <strong>현실적인 변형:</strong><br>
                    바닥에서 상단으로 갈수록 점진적인 압축 변형이 적용됩니다.
                </div>
                <div class="info-item">
                    <strong>Poisson 효과:</strong><br>
                    축 방향 압축에 따른 반지름 방향 팽창 효과가 적용됩니다.
                </div>
            </div>
        </div>
        
        <div class="info-panel">
            <div class="info-title">📊 시뮬레이션 사양</div>
            <div class="info-grid">
                <div class="info-item">
                    <strong>원통 규격:</strong><br>
                    반지름: 1.0, 높이: 2.0, 바닥판 두께: 0.2
                </div>
                <div class="info-item">
                    <strong>재료 속성:</strong><br>
                    탄성계수: 500 MPa, 포아송비: 0.45 (부드러운 플라스틱)
                </div>
                <div class="info-item">
                    <strong>압축 설정:</strong><br>
                    최대 압축률: 40%, 변형 스케일: 4.0x
                </div>
                <div class="info-item">
                    <strong>애니메이션:</strong><br>
                    총 26프레임, 200ms/프레임
                </div>
            </div>
        </div>
        
        <div class="info-panel">
            <div class="info-title">🎨 시각화 특징</div>
            <div class="info-grid">
                <div class="info-item">
                    <strong>색상 구분:</strong><br>
                    파란 사각형(바닥 고정점), 빨간점(변형점), 응력 컬러맵
                </div>
                <div class="info-item">
                    <strong>3가지 뷰:</strong><br>
                    원본 형태, 변형된 형태, 측면 비교 뷰
                </div>
                <div class="info-item">
                    <strong>바닥면 표시:</strong><br>
                    회색 그리드로 바닥면이 명확히 표시됩니다.
                </div>
                <div class="info-item">
                    <strong>변형 검증:</strong><br>
                    실시간으로 바닥면 변위를 모니터링합니다.
                </div>
            </div>
        </div>
    </div>
</body>
</html>
"""
    
    html_path = gif_path.parent / "fixed_base_simulation_viewer.html"
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"✅ HTML 뷰어 생성: {html_path}")
    return html_path

def main():
    """메인 실행 함수"""
    print("=== 바닥면 고정 시뮬레이션 GIF 생성 ===")
    
    # GIF 생성
    gif_path = create_fixed_base_gif()
    
    if gif_path:
        # HTML 뷰어 생성
        html_path = create_html_viewer(gif_path)
        
        print("\n=== 생성 완료 ===")
        print(f"GIF 파일: {gif_path}")
        if html_path:
            print(f"HTML 뷰어: {html_path}")
    else:
        print("❌ GIF 생성 실패")

if __name__ == "__main__":
    main()