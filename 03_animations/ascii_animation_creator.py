"""
ASCII 아트와 텍스트 기반 시뮬레이션 애니메이션 생성기
외부 라이브러리 없이 콘솔/텍스트 기반 시각화 구현
"""

import os
import time
import math
from datetime import datetime

class ASCIISimulationAnimator:
    """ASCII 아트 기반 시뮬레이션 애니메이터"""
    
    def __init__(self):
        self.width = 40
        self.height = 20
        self.time_steps = 30
        self.max_time = 2.0
        
    def displacement_to_char(self, value):
        """변위 값을 ASCII 문자로 변환"""
        # 변위 값을 -0.1 ~ 0.1 범위로 정규화
        normalized = max(-1, min(1, value * 10))
        
        # ASCII 문자 매핑
        chars = " .:-=+*#%@"
        index = int((normalized + 1) * (len(chars) - 1) / 2)
        return chars[index]
    
    def calculate_displacement(self, x, y, t, is_pinn=False):
        """변위 계산"""
        omega = math.pi * math.pi
        displacement_z = 0.5 * math.sin(math.pi * x) * math.sin(math.pi * y) * (1 - math.cos(omega * t))  # 5배 증가
        
        if is_pinn:
            noise = 0.05 * math.sin(10 * math.pi * x) * math.sin(10 * math.pi * y)
            time_factor = 1 - math.exp(-3 * t)
            displacement_z *= (1 - noise * 0.1) * time_factor
        
        return displacement_z
    
    def create_frame(self, t):
        """단일 프레임 생성"""
        frame_lines = []
        frame_lines.append("=" * 120)
        frame_lines.append(f"PINN vs Ground Truth 시뮬레이션 | 시간: {t:.3f}s")
        frame_lines.append("=" * 120)
        frame_lines.append("")
        
        # Ground Truth, PINN, Error 패널을 나란히 배치
        gt_lines = []
        pinn_lines = []
        error_lines = []
        
        # 각 패널의 헤더
        gt_lines.append("    Ground Truth (해석해)    ")
        pinn_lines.append("     PINN Prediction       ")
        error_lines.append("       절대 오차           ")
        gt_lines.append("+" + "-" * 28 + "+")
        pinn_lines.append("+" + "-" * 28 + "+")
        error_lines.append("+" + "-" * 28 + "+")
        
        # 데이터 생성 및 시각화
        total_error = 0
        max_gt = 0
        
        for i in range(self.height):
            gt_line = "|"
            pinn_line = "|"
            error_line = "|"
            
            for j in range(self.width - 2):  # 테두리 제외
                x = j / (self.width - 3)
                y = i / (self.height - 1)
                
                gt_disp = self.calculate_displacement(x, y, t, False)
                pinn_disp = self.calculate_displacement(x, y, t, True)
                error = abs(gt_disp - pinn_disp)
                
                total_error += error
                max_gt = max(max_gt, abs(gt_disp))
                
                gt_line += self.displacement_to_char(gt_disp)
                pinn_line += self.displacement_to_char(pinn_disp)
                error_line += self.displacement_to_char(error * 10)  # 오차는 확대해서 표시
            
            gt_line += "|"
            pinn_line += "|"
            error_line += "|"
            
            gt_lines.append(gt_line)
            pinn_lines.append(pinn_line)
            error_lines.append(error_line)
        
        gt_lines.append("+" + "-" * 28 + "+")
        pinn_lines.append("+" + "-" * 28 + "+")
        error_lines.append("+" + "-" * 28 + "+")
        
        # 세 패널을 나란히 결합
        for i in range(len(gt_lines)):
            combined_line = gt_lines[i] + "  " + pinn_lines[i] + "  " + error_lines[i]
            frame_lines.append(combined_line)
        
        # 성능 메트릭 계산
        total_points = self.width * self.height
        mae = total_error / total_points
        accuracy = (1 - mae / max(max_gt, 1e-10)) * 100
        mse = mae * mae  # 근사치
        
        frame_lines.append("")
        frame_lines.append("성능 메트릭:")
        frame_lines.append(f"  MSE: {mse:.2e}   MAE: {mae:.2e}   정확도: {accuracy:.2f}%")
        frame_lines.append("")
        frame_lines.append("범례: 변위 강도 →  " + " ".join(" .:-=+*#%@"))
        frame_lines.append("      낮음                   높음")
        frame_lines.append("")
        
        return "\\n".join(frame_lines)
    
    def create_text_animation(self):
        """텍스트 기반 애니메이션 파일 생성"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"pinn_animation_{timestamp}.txt"
        filepath = os.path.join(os.getcwd(), filename)
        
        print("텍스트 애니메이션 생성 중...")
        
        all_frames = []
        for i in range(self.time_steps):
            t = (i / (self.time_steps - 1)) * self.max_time
            print(f"프레임 {i+1}/{self.time_steps} 생성 중... (t={t:.3f}s)")
            frame = self.create_frame(t)
            all_frames.append(frame)
        
        # 파일에 저장
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("PINN vs Ground Truth 시뮬레이션 애니메이션\\n")
            f.write("=" * 120 + "\\n\\n")
            
            for i, frame in enumerate(all_frames):
                f.write(f"프레임 {i+1}/{self.time_steps}\\n")
                f.write(frame)
                f.write("\\n" + "=" * 120 + "\\n\\n")
        
        return filepath
    
    def create_batch_viewer(self):
        """배치 파일 기반 애니메이션 뷰어 생성"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        bat_filename = f"view_animation_{timestamp}.bat"
        txt_filename = f"animation_frames_{timestamp}.txt"
        
        # 애니메이션 프레임들을 개별 파일로 저장
        frame_files = []
        for i in range(self.time_steps):
            t = (i / (self.time_steps - 1)) * self.max_time
            frame = self.create_frame(t)
            frame_filename = f"frame_{i:03d}.txt"
            frame_path = os.path.join(os.getcwd(), frame_filename)
            
            with open(frame_path, 'w', encoding='utf-8') as f:
                f.write(frame)
            
            frame_files.append(frame_filename)
        
        # 배치 파일 생성
        bat_content = f"""@echo off
chcp 65001 > nul
title PINN 시뮬레이션 애니메이션
cls

echo PINN vs Ground Truth 시뮬레이션 애니메이션
echo 프레임 수: {self.time_steps}
echo 총 시간: {self.max_time}초
echo.
echo 애니메이션을 시작하려면 아무 키나 누르세요...
pause > nul

:animation_loop
"""
        
        for i, frame_file in enumerate(frame_files):
            bat_content += f"""
cls
type "{frame_file}"
echo.
echo 프레임 {i+1}/{self.time_steps} | 'q'를 누르면 종료, 아무 키나 누르면 계속...
timeout /t 1 > nul
"""
        
        bat_content += """
echo.
echo 애니메이션이 완료되었습니다!
echo 다시 보려면 'r', 종료하려면 아무 키나 누르세요...
set /p choice=
if /i "%choice%"=="r" goto animation_loop

echo 정리 중...
"""
        
        # 임시 파일 삭제 명령 추가
        for frame_file in frame_files:
            bat_content += f'del "{frame_file}" > nul 2>&1\\n'
        
        bat_content += """
echo 완료!
pause
"""
        
        bat_path = os.path.join(os.getcwd(), bat_filename)
        with open(bat_path, 'w', encoding='cp949') as f:
            f.write(bat_content)
        
        return bat_path, frame_files

def main():
    """메인 실행 함수"""
    print("=== ASCII 아트 PINN 시뮬레이션 애니메이터 ===")
    print("텍스트 기반으로 시뮬레이션 애니메이션을 생성합니다.")
    
    animator = ASCIISimulationAnimator()
    
    print(f"\\n설정:")
    print(f"- 그리드 크기: {animator.width} x {animator.height}")
    print(f"- 시간 단계: {animator.time_steps}")
    print(f"- 최대 시간: {animator.max_time}초")
    
    # 텍스트 애니메이션 생성
    print("\\n1. 텍스트 파일 애니메이션 생성 중...")
    text_path = animator.create_text_animation()
    text_size = os.path.getsize(text_path) / 1024
    
    # 배치 파일 애니메이션 생성
    print("\\n2. 인터랙티브 배치 애니메이션 생성 중...")
    bat_path, frame_files = animator.create_batch_viewer()
    
    print(f"\\n=== 완료 ===")
    print(f"\\n생성된 파일들:")
    print(f"1. 텍스트 애니메이션: {os.path.basename(text_path)} ({text_size:.1f} KB)")
    print(f"2. 인터랙티브 뷰어: {os.path.basename(bat_path)}")
    print(f"3. 임시 프레임 파일들: {len(frame_files)}개")
    
    print(f"\\n사용법:")
    print(f"1. {os.path.basename(text_path)} - 메모장으로 열어서 전체 애니메이션 확인")
    print(f"2. {os.path.basename(bat_path)} - 더블클릭하여 인터랙티브 애니메이션 실행")
    
    print(f"\\n특징:")
    print(f"- 외부 라이브러리 불필요")
    print(f"- ASCII 아트 기반 시각화")
    print(f"- Ground Truth vs PINN 비교")
    print(f"- 실시간 성능 메트릭")
    print(f"- Windows 콘솔 최적화")

if __name__ == "__main__":
    main()