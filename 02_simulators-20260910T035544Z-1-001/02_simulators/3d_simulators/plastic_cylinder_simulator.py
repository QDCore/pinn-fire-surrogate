#!/usr/bin/env python3
"""
플라스틱 원통 변형 시뮬레이터
학습된 PINN 모델을 사용하여 플라스틱 원통이 압축력에 의해 우그러지는 과정을 시뮬레이션
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
import sys
import os
from pathlib import Path

# 프로젝트 루트 경로 추가
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))
sys.path.append(str(project_root / "01_core_models"))

# PINN 모델 import
try:
    from pinn_model import ElasticityPINN
except ImportError:
    # 직접 경로로 로드
    import importlib.util
    spec = importlib.util.spec_from_file_location("pinn_model", project_root / "01_core_models" / "pinn_model.py")
    pinn_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pinn_module)
    ElasticityPINN = pinn_module.ElasticityPINN

class PlasticCylinderSimulator:
    def __init__(self, model_path=None):
        """
        플라스틱 원통 시뮬레이터 초기화
        
        Args:
            model_path: 학습된 모델 경로
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # PINN 모델 초기화
        self.model = ElasticityPINN(input_dim=3, hidden_dim=256, num_layers=8)
        
        # 학습된 모델 로드
        if model_path and os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                    print(f"모델 로드 성공: {model_path}")
                else:
                    self.model.load_state_dict(checkpoint)
                    print(f"모델 로드 성공: {model_path}")
            except Exception as e:
                print(f"모델 로드 실패: {e}")
                print("기본 초기화된 모델을 사용합니다.")
        else:
            print("모델 경로가 없습니다. 기본 초기화된 모델을 사용합니다.")
            
        self.model.to(self.device)
        self.model.eval()
        
        # 플라스틱 재질 파라미터 설정
        self.setup_plastic_properties()
        
        # 원통 기하학적 파라미터
        self.cylinder_radius = 1.0
        self.cylinder_height = 2.0
        self.mesh_resolution = 30
        
        # 압축 시뮬레이션 파라미터
        self.max_compression = 0.3  # 최대 30% 압축
        self.compression_steps = 50
        
        # 결과 저장 경로
        self.output_dir = project_root / "04_outputs" / "simulation_frames"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def setup_plastic_properties(self):
        """플라스틱 재질 속성 설정"""
        # 일반적인 플라스틱(HDPE) 물성값
        with torch.no_grad():
            # Young's modulus for HDPE: ~800-1000 MPa
            self.model.E.data = torch.tensor([900.0], device=self.device)
            # Poisson's ratio for HDPE: ~0.42
            self.model.nu.data = torch.tensor([0.42], device=self.device)
            
        print(f"플라스틱 재질 속성:")
        print(f"  Young's Modulus: {self.model.E.item():.1f} MPa")
        print(f"  Poisson's Ratio: {self.model.nu.item():.3f}")
        
    def generate_cylinder_mesh(self, compression_ratio=0.0):
        """
        원통 메쉬 생성
        
        Args:
            compression_ratio: 압축 비율 (0.0 = 압축 없음, 1.0 = 완전 압축)
        """
        # 원통형 좌표계 생성
        theta = np.linspace(0, 2*np.pi, self.mesh_resolution)
        r = np.linspace(0, self.cylinder_radius, self.mesh_resolution//3)
        z = np.linspace(0, self.cylinder_height, self.mesh_resolution)
        
        # 압축에 따른 높이 조정
        compressed_height = self.cylinder_height * (1 - compression_ratio)
        z = np.linspace(0, compressed_height, self.mesh_resolution)
        
        # 3D 메쉬 생성
        points = []
        
        # 원통 내부 점들
        for zi in z:
            for ri in r:
                for ti in theta[::4]:  # 샘플링 간격 조정
                    x = ri * np.cos(ti)
                    y = ri * np.sin(ti)
                    points.append([x, y, zi])
        
        # 원통 표면 점들 추가
        for zi in z:
            for ti in theta:
                x = self.cylinder_radius * np.cos(ti)
                y = self.cylinder_radius * np.sin(ti)
                points.append([x, y, zi])
        
        return np.array(points)
    
    def apply_boundary_conditions(self, points, compression_ratio):
        """
        경계 조건 적용
        
        Args:
            points: 메쉬 점들
            compression_ratio: 압축 비율
        """
        # 바닥면 고정 (z=0)
        bottom_mask = np.abs(points[:, 2]) < 1e-6
        
        # 상단면 압축 (z=height)
        compressed_height = self.cylinder_height * (1 - compression_ratio)
        top_mask = np.abs(points[:, 2] - compressed_height) < 1e-6
        
        # 압축력에 의한 변위 계산
        compression_displacement = np.zeros_like(points)
        
        # 상단면 압축 변위
        compression_displacement[top_mask, 2] = -self.cylinder_height * compression_ratio
        
        # 측면 팽창 (Poisson 효과)
        radial_distances = np.sqrt(points[:, 0]**2 + points[:, 1]**2)
        poisson_expansion = compression_ratio * 0.2  # 간단한 Poisson 효과 근사
        
        for i, (x, y, z) in enumerate(points):
            if radial_distances[i] > 0:
                expansion_factor = 1 + poisson_expansion * (z / self.cylinder_height)
                compression_displacement[i, 0] += x * poisson_expansion * expansion_factor
                compression_displacement[i, 1] += y * poisson_expansion * expansion_factor
        
        return compression_displacement
    
    def predict_deformation(self, points, compression_ratio):
        """
        PINN 모델을 사용한 변형 예측
        
        Args:
            points: 메쉬 점들
            compression_ratio: 압축 비율
        """
        # 입력 데이터 준비
        coords = torch.FloatTensor(points).to(self.device)
        coords.requires_grad_(True)
        
        # 압축 비율을 입력 특성으로 추가
        compression_feature = torch.full((coords.shape[0], 1), compression_ratio).to(self.device)
        enhanced_coords = torch.cat([coords, compression_feature], dim=1)
        
        with torch.no_grad():
            # 기본 변형 예측
            displacement = self.model(coords)
            
            # 경계 조건 적용
            boundary_displacement = self.apply_boundary_conditions(points, compression_ratio)
            boundary_displacement = torch.FloatTensor(boundary_displacement).to(self.device)
            
            # 물리적 제약 조건과 결합
            combined_displacement = displacement + boundary_displacement
            
        return combined_displacement.cpu().numpy()
    
    def create_frame(self, step, compression_ratio):
        """
        시뮬레이션 프레임 생성
        
        Args:
            step: 시뮬레이션 스텝
            compression_ratio: 압축 비율
        """
        # 원본 메쉬 생성
        original_points = self.generate_cylinder_mesh(0.0)
        
        # 변형 예측
        displacement = self.predict_deformation(original_points, compression_ratio)
        deformed_points = original_points + displacement
        
        # 시각화
        fig = plt.figure(figsize=(15, 5))
        
        # 원본 형태
        ax1 = fig.add_subplot(131, projection='3d')
        ax1.scatter(original_points[:, 0], original_points[:, 1], original_points[:, 2], 
                   c='blue', alpha=0.6, s=20)
        ax1.set_title(f'원본 원통\n(압축 전)')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.set_xlim([-1.5, 1.5])
        ax1.set_ylim([-1.5, 1.5])
        ax1.set_zlim([0, 2.5])
        
        # 변형된 형태
        ax2 = fig.add_subplot(132, projection='3d')
        colors = plt.cm.coolwarm(np.linalg.norm(displacement, axis=1) / np.max(np.linalg.norm(displacement, axis=1)))
        ax2.scatter(deformed_points[:, 0], deformed_points[:, 1], deformed_points[:, 2], 
                   c=colors, alpha=0.7, s=25)
        ax2.set_title(f'변형된 원통\n(압축률: {compression_ratio:.1%})')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')
        ax2.set_xlim([-1.5, 1.5])
        ax2.set_ylim([-1.5, 1.5])
        ax2.set_zlim([0, 2.5])
        
        # 변형 벡터 필드
        ax3 = fig.add_subplot(133, projection='3d')
        # 샘플링하여 벡터 필드 표시
        sample_indices = np.arange(0, len(original_points), max(1, len(original_points)//100))
        ax3.quiver(original_points[sample_indices, 0], 
                  original_points[sample_indices, 1], 
                  original_points[sample_indices, 2],
                  displacement[sample_indices, 0], 
                  displacement[sample_indices, 1], 
                  displacement[sample_indices, 2],
                  length=0.1, color='red', alpha=0.8)
        ax3.set_title(f'변형 벡터 필드\n(Step {step+1}/{self.compression_steps})')
        ax3.set_xlabel('X')
        ax3.set_ylabel('Y')
        ax3.set_zlabel('Z')
        ax3.set_xlim([-1.5, 1.5])
        ax3.set_ylim([-1.5, 1.5])
        ax3.set_zlim([0, 2.5])
        
        plt.tight_layout()
        
        # 결과 저장
        frame_path = self.output_dir / f"plastic_cylinder_step_{step:03d}.png"
        plt.savefig(frame_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"프레임 저장: {frame_path}")
        
        return {
            'step': step,
            'compression_ratio': compression_ratio,
            'original_points': original_points,
            'deformed_points': deformed_points,
            'displacement': displacement,
            'max_displacement': np.max(np.linalg.norm(displacement, axis=1))
        }
    
    def run_simulation(self):
        """전체 시뮬레이션 실행"""
        print("=== 플라스틱 원통 압축 시뮬레이션 시작 ===")
        print(f"원통 크기: 반지름 {self.cylinder_radius:.1f}, 높이 {self.cylinder_height:.1f}")
        print(f"최대 압축률: {self.max_compression:.1%}")
        print(f"시뮬레이션 스텝: {self.compression_steps}")
        
        results = []
        
        for step in range(self.compression_steps + 1):
            # 압축 비율 계산 (점진적 증가)
            compression_ratio = (step / self.compression_steps) * self.max_compression
            
            # 프레임 생성
            frame_result = self.create_frame(step, compression_ratio)
            results.append(frame_result)
            
            # 진행상황 출력
            if step % 10 == 0:
                print(f"진행률: {step}/{self.compression_steps} ({step/self.compression_steps*100:.1f}%)")
        
        print("=== 시뮬레이션 완료 ===")
        
        # 결과 분석
        self.analyze_results(results)
        
        return results
    
    def analyze_results(self, results):
        """시뮬레이션 결과 분석"""
        print("\n=== 시뮬레이션 결과 분석 ===")
        
        compression_ratios = [r['compression_ratio'] for r in results]
        max_displacements = [r['max_displacement'] for r in results]
        
        # 변형 그래프 생성
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(compression_ratios, max_displacements, 'b-o', linewidth=2, markersize=4)
        plt.xlabel('압축 비율')
        plt.ylabel('최대 변위')
        plt.title('압축 비율 vs 최대 변위')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        stiffness = np.array(compression_ratios[1:]) / np.array(max_displacements[1:])
        plt.plot(compression_ratios[1:], stiffness, 'r-s', linewidth=2, markersize=4)
        plt.xlabel('압축 비율')
        plt.ylabel('강성 (압축/변위)')
        plt.title('재료 강성 변화')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        analysis_path = self.output_dir.parent / "visualization_results" / "plastic_cylinder_analysis.png"
        plt.savefig(analysis_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"분석 결과 저장: {analysis_path}")
        print(f"최종 압축률: {compression_ratios[-1]:.1%}")
        print(f"최대 변위: {max_displacements[-1]:.3f}")
        print(f"평균 강성: {np.mean(stiffness):.3f}")

def main():
    """메인 실행 함수"""
    # 모델 경로 설정
    model_path = "C:/Users/devmo/Downloads/defor - 복사본 (1)/defor - 복사본/10_model_checkpoints/checkpoints/best_model.pth"
    
    # 시뮬레이터 생성 및 실행
    simulator = PlasticCylinderSimulator(model_path)
    results = simulator.run_simulation()
    
    print(f"\n총 {len(results)}개의 프레임이 생성되었습니다.")
    print(f"결과 저장 위치: {simulator.output_dir}")

if __name__ == "__main__":
    main()