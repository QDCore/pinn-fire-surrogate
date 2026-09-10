#!/usr/bin/env python3
"""
플라스틱 원통 시뮬레이션 비디오 생성기
시뮬레이션 프레임들을 애니메이션 비디오로 변환
"""

import cv2
import numpy as np
import os
from pathlib import Path
import glob

class PlasticCylinderVideoCreator:
    def __init__(self, frames_dir=None, output_dir=None):
        """
        비디오 생성기 초기화
        
        Args:
            frames_dir: 시뮬레이션 프레임 디렉토리
            output_dir: 비디오 출력 디렉토리
        """
        self.project_root = Path(__file__).parent.parent
        
        if frames_dir is None:
            self.frames_dir = self.project_root / "04_outputs" / "simulation_frames"
        else:
            self.frames_dir = Path(frames_dir)
            
        if output_dir is None:
            self.output_dir = self.project_root / "04_outputs" / "animations"
        else:
            self.output_dir = Path(output_dir)
            
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 비디오 설정
        self.fps = 10  # 초당 프레임 수
        self.video_quality = 95  # 비디오 품질 (0-100)
        
    def create_basic_video(self, pattern="plastic_cylinder_step_*.png"):
        """
        기본 플라스틱 원통 시뮬레이션 비디오 생성
        
        Args:
            pattern: 프레임 파일 패턴
        """
        print("=== 플라스틱 원통 시뮬레이션 비디오 생성 ===")
        
        # 프레임 파일 찾기
        frame_pattern = str(self.frames_dir / pattern)
        frame_files = sorted(glob.glob(frame_pattern))
        
        if not frame_files:
            print(f"프레임 파일을 찾을 수 없습니다: {frame_pattern}")
            return None
            
        print(f"총 {len(frame_files)}개의 프레임을 찾았습니다.")
        
        # 첫 번째 프레임으로 비디오 크기 결정
        first_frame = cv2.imread(frame_files[0])
        if first_frame is None:
            print(f"첫 번째 프레임을 읽을 수 없습니다: {frame_files[0]}")
            return None
            
        height, width, layers = first_frame.shape
        print(f"비디오 해상도: {width}x{height}")
        
        # 비디오 출력 설정
        output_path = self.output_dir / "plastic_cylinder_deformation.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(str(output_path), fourcc, self.fps, (width, height))
        
        # 프레임별 비디오 작성
        for i, frame_file in enumerate(frame_files):
            frame = cv2.imread(frame_file)
            if frame is not None:
                video_writer.write(frame)
                
                # 진행률 출력
                if i % 10 == 0:
                    progress = (i + 1) / len(frame_files) * 100
                    print(f"진행률: {i+1}/{len(frame_files)} ({progress:.1f}%)")
            else:
                print(f"프레임을 읽을 수 없습니다: {frame_file}")
        
        video_writer.release()
        
        print(f"비디오 생성 완료: {output_path}")
        print(f"비디오 길이: {len(frame_files) / self.fps:.1f}초")
        
        return output_path
    
    def create_high_quality_video(self, pattern="plastic_cylinder_step_*.png"):
        """
        고품질 비디오 생성 (H.264 코덱 사용)
        
        Args:
            pattern: 프레임 파일 패턴
        """
        print("=== 고품질 플라스틱 원통 시뮬레이션 비디오 생성 ===")
        
        # 프레임 파일 찾기
        frame_pattern = str(self.frames_dir / pattern)
        frame_files = sorted(glob.glob(frame_pattern))
        
        if not frame_files:
            print(f"프레임 파일을 찾을 수 없습니다: {frame_pattern}")
            return None
            
        print(f"총 {len(frame_files)}개의 프레임을 찾았습니다.")
        
        # 첫 번째 프레임으로 비디오 크기 결정
        first_frame = cv2.imread(frame_files[0])
        if first_frame is None:
            print(f"첫 번째 프레임을 읽을 수 없습니다: {frame_files[0]}")
            return None
            
        height, width, layers = first_frame.shape
        print(f"비디오 해상도: {width}x{height}")
        
        # 고품질 비디오 출력 설정
        output_path = self.output_dir / "plastic_cylinder_deformation_hq.mp4"
        
        try:
            # H.264 코덱 시도
            fourcc = cv2.VideoWriter_fourcc(*'H264')
            video_writer = cv2.VideoWriter(str(output_path), fourcc, self.fps, (width, height))
            
            # 코덱 테스트
            test_frame = np.zeros((height, width, 3), dtype=np.uint8)
            video_writer.write(test_frame)
            
        except Exception as e:
            print(f"H.264 코덱 사용 불가, 기본 코덱으로 전환: {e}")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(str(output_path), fourcc, self.fps, (width, height))
        
        # 프레임별 비디오 작성
        for i, frame_file in enumerate(frame_files):
            frame = cv2.imread(frame_file)
            if frame is not None:
                video_writer.write(frame)
                
                # 진행률 출력
                if i % 5 == 0:
                    progress = (i + 1) / len(frame_files) * 100
                    print(f"진행률: {i+1}/{len(frame_files)} ({progress:.1f}%)")
            else:
                print(f"프레임을 읽을 수 없습니다: {frame_file}")
        
        video_writer.release()
        
        # 파일 크기 확인
        file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
        print(f"고품질 비디오 생성 완료: {output_path}")
        print(f"파일 크기: {file_size:.1f}MB")
        print(f"비디오 길이: {len(frame_files) / self.fps:.1f}초")
        
        return output_path
    
    def create_gif_animation(self, pattern="plastic_cylinder_step_*.png", duration=100):
        """
        GIF 애니메이션 생성
        
        Args:
            pattern: 프레임 파일 패턴
            duration: 프레임당 지속시간 (ms)
        """
        try:
            from PIL import Image
        except ImportError:
            print("PIL 라이브러리가 필요합니다: pip install Pillow")
            return None
            
        print("=== GIF 애니메이션 생성 ===")
        
        # 프레임 파일 찾기
        frame_pattern = str(self.frames_dir / pattern)
        frame_files = sorted(glob.glob(frame_pattern))
        
        if not frame_files:
            print(f"프레임 파일을 찾을 수 없습니다: {frame_pattern}")
            return None
            
        print(f"총 {len(frame_files)}개의 프레임을 찾았습니다.")
        
        # 이미지 로드
        images = []
        for i, frame_file in enumerate(frame_files[::2]):  # 2프레임마다 샘플링하여 파일 크기 줄이기
            try:
                img = Image.open(frame_file)
                # 크기 조정 (GIF 크기 최적화)
                img = img.resize((img.width // 2, img.height // 2), Image.Resampling.LANCZOS)
                images.append(img)
                
                if i % 10 == 0:
                    print(f"이미지 로딩: {i+1}/{len(frame_files[::2])}")
                    
            except Exception as e:
                print(f"이미지 로딩 실패: {frame_file}, {e}")
        
        if not images:
            print("로딩된 이미지가 없습니다.")
            return None
        
        # GIF 저장
        output_path = self.output_dir / "plastic_cylinder_deformation.gif"
        
        images[0].save(
            str(output_path),
            save_all=True,
            append_images=images[1:],
            duration=duration,
            loop=0,  # 무한 반복
            optimize=True
        )
        
        # 파일 크기 확인
        file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
        print(f"GIF 애니메이션 생성 완료: {output_path}")
        print(f"파일 크기: {file_size:.1f}MB")
        print(f"총 프레임: {len(images)}")
        
        return output_path
    
    def create_all_formats(self):
        """모든 형식으로 비디오/애니메이션 생성"""
        print("=== 모든 형식으로 애니메이션 생성 ===")
        
        results = {}
        
        # 1. 기본 MP4 비디오
        print("\n1. 기본 MP4 비디오 생성...")
        results['mp4_basic'] = self.create_basic_video()
        
        # 2. 고품질 MP4 비디오
        print("\n2. 고품질 MP4 비디오 생성...")
        results['mp4_hq'] = self.create_high_quality_video()
        
        # 3. GIF 애니메이션
        print("\n3. GIF 애니메이션 생성...")
        results['gif'] = self.create_gif_animation()
        
        print("\n=== 모든 애니메이션 생성 완료 ===")
        for format_name, file_path in results.items():
            if file_path:
                print(f"{format_name}: {file_path}")
            else:
                print(f"{format_name}: 생성 실패")
        
        return results

def main():
    """메인 실행 함수"""
    # 비디오 생성기 초기화
    video_creator = PlasticCylinderVideoCreator()
    
    # 모든 형식으로 애니메이션 생성
    results = video_creator.create_all_formats()
    
    print(f"\n결과 저장 위치: {video_creator.output_dir}")

if __name__ == "__main__":
    main()