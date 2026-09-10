#!/usr/bin/env python3
"""
실시간 변형 비교 시뮬레이터
원본과 변형된 형태를 나란히 비교하여 변형을 명확히 시각화
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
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
    import importlib.util
    spec = importlib.util.spec_from_file_location("pinn_model", project_root / "01_core_models" / "pinn_model.py")
    pinn_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pinn_module)
    ElasticityPINN = pinn_module.ElasticityPINN

class RealtimeDeformationComparator:
    def __init__(self, model_path=None):
        """
        실시간 변형 비교 시뮬레이터 초기화
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # PINN 모델 초기화
        self.model = ElasticityPINN(input_dim=3, hidden_dim=256, num_layers=8)
        
        if model_path and os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
                print("모델 로드 성공")
            except Exception as e:
                print(f"모델 로드 실패: {e}")
        
        self.model.to(self.device)
        self.model.eval()
        
        # 극대화된 변형을 위한 설정
        self.setup_extreme_deformation()
        
        # 기하학적 파라미터
        self.cylinder_radius = 1.0
        self.cylinder_height = 2.0
        self.mesh_density = 25
        
        # 극한 시뮬레이션 파라미터
        self.max_compression = 0.6  # 60% 압축
        self.deformation_amplifier = 8.0  # 8배 증폭
        self.steps = 50
        
        # 결과 저장
        self.output_dir = project_root / "04_outputs" / "simulation_frames"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def setup_extreme_deformation(self):
        """극한 변형을 위한 재료 설정"""
        with torch.no_grad():
            # 매우 유연한 재료 (고무 유사)
            self.model.E.data = torch.tensor([200.0], device=self.device)  # 매우 낮은 탄성계수
            self.model.nu.data = torch.tensor([0.48], device=self.device)  # 거의 비압축성
            
        print(f"극한 변형 재료 설정:")
        print(f"  Young's Modulus: {self.model.E.item():.1f} MPa (고무 수준)")
        print(f"  Poisson's Ratio: {self.model.nu.item():.3f} (거의 비압축성)")
        
    def generate_cylinder_wireframe(self):
        """와이어프레임 원통 생성 (변형 시각화에 최적화)"""
        points = []
        
        # 원통 외곽선 생성
        n_theta = self.mesh_density
        n_z = self.mesh_density
        
        theta = np.linspace(0, 2*np.pi, n_theta)
        z = np.linspace(0, self.cylinder_height, n_z)
        
        # 외벽 원형 라인들
        for zi in z:
            for ti in theta:
                x = self.cylinder_radius * np.cos(ti)
                y = self.cylinder_radius * np.sin(ti)
                points.append([x, y, zi])
        
        # 수직 라인들
        for ti in theta[::3]:  # 일부만 선택
            for zi in z:
                x = self.cylinder_radius * np.cos(ti)
                y = self.cylinder_radius * np.sin(ti)
                points.append([x, y, zi])
        
        # 상하단면
        r_values = np.linspace(0.3, self.cylinder_radius, 5)
        for zi in [0, self.cylinder_height]:
            for ri in r_values:
                for ti in theta[::2]:
                    x = ri * np.cos(ti)
                    y = ri * np.sin(ti)
                    points.append([x, y, zi])
        
        return np.array(points)
    
    def calculate_extreme_deformation(self, points, compression_ratio):
        """극한 변형 계산"""
        displacement = np.zeros_like(points)
        
        for i, (x, y, z) in enumerate(points):
            # 1. 기본 축 방향 압축 (비선형)
            height_factor = z / self.cylinder_height
            compression_factor = compression_ratio ** 0.7  # 비선형 압축
            
            # 높이별 차등 압축 (상단이 더 많이 압축)
            axial_compression = -compression_factor * self.cylinder_height * (0.5 + 0.5 * height_factor)
            displacement[i, 2] = axial_compression
            
            # 2. 극한 Poisson 효과 (반지름 방향 팽창)
            radial_distance = np.sqrt(x**2 + y**2)
            if radial_distance > 0:
                # 비압축성에 가까운 팽창
                poisson_expansion = compression_ratio * 0.8 * (1 + height_factor)
                
                # 상단부에서 더 큰 팽창
                expansion_amplifier = 1.0 + 2.0 * height_factor * compression_ratio
                
                displacement[i, 0] = x * poisson_expansion * expansion_amplifier
                displacement[i, 1] = y * poisson_expansion * expansion_amplifier
            
            # 3. 좌굴 효과 (압축 20% 이상에서)
            if compression_ratio > 0.2:
                buckling_factor = (compression_ratio - 0.2) / 0.8
                
                # 상단부 좌굴
                if height_factor > 0.6:
                    buckling_amplitude = buckling_factor * 0.4 * (height_factor - 0.6)
                    theta = np.arctan2(y, x)
                    
                    # 6개 웨이브 좌굴 패턴
                    buckling_pattern = np.sin(6 * theta) * buckling_amplitude
                    
                    if radial_distance > 0:
                        displacement[i, 0] += x/radial_distance * buckling_pattern
                        displacement[i, 1] += y/radial_distance * buckling_pattern
            
            # 4. 접촉 변형 (상단 10% 영역)
            if z > self.cylinder_height * 0.9:
                contact_factor = (z - self.cylinder_height * 0.9) / (self.cylinder_height * 0.1)
                
                # 접촉부 집중 변형
                contact_compression = -compression_ratio * 0.3 * contact_factor
                displacement[i, 2] += contact_compression
                
                # 접촉부 반지름 방향 팽창
                if radial_distance > 0:
                    contact_expansion = compression_ratio * 0.5 * contact_factor
                    displacement[i, 0] += x * contact_expansion
                    displacement[i, 1] += y * contact_expansion
            
            # 5. 소성 변형 (압축 40% 이상)
            if compression_ratio > 0.4:
                plastic_factor = (compression_ratio - 0.4) / 0.6
                
                # 영구 변형
                plastic_compression = -plastic_factor * 0.2 * height_factor
                displacement[i, 2] += plastic_compression
                
                # 소성 팽창
                if radial_distance > 0:
                    plastic_expansion = plastic_factor * 0.2 * height_factor
                    displacement[i, 0] += x * plastic_expansion
                    displacement[i, 1] += y * plastic_expansion
        
        # 변형 증폭
        displacement *= self.deformation_amplifier
        
        return displacement
    
    def create_comparison_frame(self, step, compression_ratio):
        """비교 프레임 생성"""
        # 원본 메쉬
        original_points = self.generate_cylinder_wireframe()
        
        # 극한 변형 계산
        displacement = self.calculate_extreme_deformation(original_points, compression_ratio)
        deformed_points = original_points + displacement
        
        # 변형률 계산
        strain_magnitude = np.linalg.norm(displacement, axis=1)
        max_strain = np.max(strain_magnitude) if np.max(strain_magnitude) > 0 else 1
        strain_normalized = strain_magnitude / max_strain
        
        # 시각화
        fig = plt.figure(figsize=(24, 8))
        
        # 1. 원본 형태 (왼쪽)
        ax1 = fig.add_subplot(131, projection='3d')
        ax1.scatter(original_points[:, 0], original_points[:, 1], original_points[:, 2], 
                   c='lightblue', alpha=0.6, s=30)
        ax1.set_title(f'ORIGINAL CYLINDER\n(Before Compression)', fontsize=16, fontweight='bold')
        ax1.set_xlabel('X', fontsize=12)
        ax1.set_ylabel('Y', fontsize=12)
        ax1.set_zlabel('Z', fontsize=12)
        
        # 2. 변형 형태 (중앙)
        ax2 = fig.add_subplot(132, projection='3d')
        scatter = ax2.scatter(deformed_points[:, 0], deformed_points[:, 1], deformed_points[:, 2], 
                            c=strain_normalized, cmap='plasma', alpha=0.8, s=40)
        ax2.set_title(f'DEFORMED CYLINDER\nCompression: {compression_ratio:.1%} | Step: {step+1}/{self.steps}', 
                     fontsize=16, fontweight='bold')
        ax2.set_xlabel('X', fontsize=12)
        ax2.set_ylabel('Y', fontsize=12)
        ax2.set_zlabel('Z', fontsize=12)
        cbar = plt.colorbar(scatter, ax=ax2, shrink=0.8)
        cbar.set_label('Strain Intensity', fontsize=11)
        
        # 3. 오버레이 비교 (오른쪽)
        ax3 = fig.add_subplot(133, projection='3d')
        ax3.scatter(original_points[:, 0], original_points[:, 1], original_points[:, 2], 
                   c='lightblue', alpha=0.3, s=15, label='Original')
        ax3.scatter(deformed_points[:, 0], deformed_points[:, 1], deformed_points[:, 2], 
                   c='red', alpha=0.8, s=25, label='Deformed')
        
        # 변형 벡터 (일부만)
        sample_indices = np.arange(0, len(original_points), max(1, len(original_points)//50))
        ax3.quiver(original_points[sample_indices, 0], 
                  original_points[sample_indices, 1], 
                  original_points[sample_indices, 2],
                  displacement[sample_indices, 0] * 0.3,  # 스케일 조정
                  displacement[sample_indices, 1] * 0.3, 
                  displacement[sample_indices, 2] * 0.3,
                  color='green', alpha=0.7, arrow_length_ratio=0.1)
        
        ax3.set_title(f'OVERLAY COMPARISON\nMax Displacement: {np.max(strain_magnitude):.3f}', 
                     fontsize=16, fontweight='bold')
        ax3.set_xlabel('X', fontsize=12)
        ax3.set_ylabel('Y', fontsize=12)
        ax3.set_zlabel('Z', fontsize=12)
        ax3.legend()
        
        # 모든 축 범위 통일
        for ax in [ax1, ax2, ax3]:
            ax.set_xlim([-3, 3])
            ax.set_ylim([-3, 3])
            ax.set_zlim([0, 2.5])
            ax.view_init(elev=15, azim=45)
        
        plt.tight_layout()
        
        # 전체 정보 텍스트 추가
        fig.suptitle(f'EXTREME PLASTIC CYLINDER DEFORMATION SIMULATION\n'
                    f'Material: Ultra-Soft Plastic (E={self.model.E.item():.0f}MPa, ν={self.model.nu.item():.3f}) | '
                    f'Amplification: {self.deformation_amplifier:.1f}x', 
                    fontsize=18, fontweight='bold', y=0.95)
        
        # 프레임 저장
        frame_path = self.output_dir / f"realtime_comparison_step_{step:03d}.png"
        plt.savefig(frame_path, dpi=200, bbox_inches='tight')
        plt.close()
        
        print(f"비교 프레임 {step+1:03d}: 압축={compression_ratio:6.1%}, 최대변위={np.max(strain_magnitude):.3f}")
        
        return {
            'step': step,
            'compression_ratio': compression_ratio,
            'max_displacement': np.max(strain_magnitude),
            'original_points': original_points,
            'deformed_points': deformed_points
        }
    
    def run_comparison_simulation(self):
        """비교 시뮬레이션 실행"""
        print("=== 실시간 변형 비교 시뮬레이션 시작 ===")
        print(f"극한 변형 설정: {self.max_compression:.1%} 압축, {self.deformation_amplifier:.1f}x 증폭")
        print(f"시뮬레이션 스텝: {self.steps}")
        
        results = []
        
        for step in range(self.steps + 1):
            # 지수적 압축 증가 (더 극적인 변형)
            normalized_step = step / self.steps
            compression_ratio = self.max_compression * (normalized_step ** 0.8)
            
            # 비교 프레임 생성
            result = self.create_comparison_frame(step, compression_ratio)
            results.append(result)
            
            # 진행상황
            if step % 10 == 0:
                print(f"진행률: {step}/{self.steps} ({step/self.steps*100:.1f}%)")
        
        print("=== 비교 시뮬레이션 완료 ===")
        print(f"최종 압축률: {results[-1]['compression_ratio']:.1%}")
        print(f"최대 변위: {results[-1]['max_displacement']:.3f}")
        
        return results

def main():
    """메인 실행 함수"""
    model_path = "C:/Users/devmo/Downloads/defor - 복사본 (1)/defor - 복사본/10_model_checkpoints/checkpoints/best_model.pth"
    
    # 실시간 비교 시뮬레이터 실행
    comparator = RealtimeDeformationComparator(model_path)
    results = comparator.run_comparison_simulation()
    
    print(f"\n총 {len(results)}개의 비교 프레임이 생성되었습니다.")
    print(f"결과 저장 위치: {comparator.output_dir}")

if __name__ == "__main__":
    main()