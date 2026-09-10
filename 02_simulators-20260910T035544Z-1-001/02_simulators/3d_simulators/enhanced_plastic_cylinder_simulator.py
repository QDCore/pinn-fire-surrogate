#!/usr/bin/env python3
"""
개선된 플라스틱 원통 변형 시뮬레이터
더 현실적인 변형 표현과 향상된 물리 모델링
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
import sys
import os
from pathlib import Path
import time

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

class EnhancedPlasticCylinderSimulator:
    def __init__(self, model_path=None):
        """
        개선된 플라스틱 원통 시뮬레이터 초기화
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
        
        # 물리적 파라미터 설정
        self.setup_enhanced_physics()
        
        # 기하학적 파라미터
        self.cylinder_radius = 1.0
        self.cylinder_height = 2.0
        self.wall_thickness = 0.08  # 더 얇은 벽 (더 큰 변형을 위해)
        self.mesh_resolution = 35
        
        # 시뮬레이션 파라미터
        self.max_compression_ratio = 0.4  # 40% 압축 (더 큰 변형)
        self.compression_steps = 60
        self.force_amplification = 5.0  # 변형 증폭 팩터
        
        # 결과 저장
        self.output_dir = project_root / "04_outputs" / "simulation_frames"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def setup_enhanced_physics(self):
        """향상된 물리 속성 설정"""
        # 더 유연한 플라스틱 속성 (더 큰 변형을 위해)
        with torch.no_grad():
            # 낮은 탄성계수로 더 큰 변형 허용
            self.model.E.data = torch.tensor([500.0], device=self.device)  # 더 낮은 탄성계수
            self.model.nu.data = torch.tensor([0.45], device=self.device)  # 높은 포아송비
            
        print(f"향상된 플라스틱 재질 속성:")
        print(f"  Young's Modulus: {self.model.E.item():.1f} MPa (유연한 플라스틱)")
        print(f"  Poisson's Ratio: {self.model.nu.item():.3f} (고무 유사)")
        
        # 비선형 변형 파라미터
        self.plasticity_threshold = 0.8  # 소성 변형 시작점
        self.hardening_factor = 0.3  # 경화 계수
        self.large_deformation_factor = 2.0  # 대변형 증폭
        
    def generate_detailed_cylinder_mesh(self):
        """더 세밀한 원통 메쉬 생성"""
        points = []
        
        # 더 조밀한 메쉬 생성
        n_theta = self.mesh_resolution
        n_r = max(3, self.mesh_resolution // 8)
        n_z = self.mesh_resolution
        
        theta = np.linspace(0, 2*np.pi, n_theta, endpoint=False)
        z = np.linspace(0, self.cylinder_height, n_z)
        
        # 반지름 방향 점들 (내부부터 외부까지)
        r_inner = self.cylinder_radius - self.wall_thickness
        r_outer = self.cylinder_radius
        r_values = np.linspace(r_inner, r_outer, n_r)
        
        # 3D 메쉬 점 생성
        for zi in z:
            for ri in r_values:
                for ti in theta:
                    x = ri * np.cos(ti)
                    y = ri * np.sin(ti)
                    points.append([x, y, zi])
        
        # 상하단면 추가 점들
        for zi in [0, self.cylinder_height]:
            for ri in np.linspace(r_inner, r_outer, n_r):
                for ti in theta[::2]:  # 더 조밀하게
                    x = ri * np.cos(ti)
                    y = ri * np.sin(ti)
                    points.append([x, y, zi])
        
        return np.array(points)
    
    def calculate_enhanced_deformation(self, points, compression_ratio):
        """향상된 변형 계산"""
        # 1. 기본 물리 기반 변형
        physical_displacement = self.calculate_physical_deformation(points, compression_ratio)
        
        # 2. 기하학적 비선형성 추가
        geometric_displacement = self.calculate_geometric_nonlinearity(points, compression_ratio)
        
        # 3. 재료 비선형성
        material_displacement = self.calculate_material_nonlinearity(points, compression_ratio)
        
        # 4. 접촉 및 경계 효과
        contact_displacement = self.calculate_contact_effects(points, compression_ratio)
        
        # 모든 효과 결합
        total_displacement = (physical_displacement + 
                            geometric_displacement + 
                            material_displacement + 
                            contact_displacement)
        
        return total_displacement
    
    def calculate_physical_deformation(self, points, compression_ratio):
        """물리 기반 기본 변형"""
        displacement = np.zeros_like(points)
        
        # 축 방향 압축
        z_compression = -compression_ratio * self.cylinder_height
        
        for i, (x, y, z) in enumerate(points):
            # 높이에 따른 축 방향 변형 (위로 갈수록 더 큰 압축)
            height_factor = z / self.cylinder_height
            displacement[i, 2] = z_compression * height_factor
            
            # Poisson 효과 (반지름 방향 팽창)
            radial_distance = np.sqrt(x**2 + y**2)
            if radial_distance > 0:
                poisson_expansion = compression_ratio * self.model.nu.item() * 0.8
                expansion_factor = 1.0 + poisson_expansion * height_factor
                
                displacement[i, 0] = x * poisson_expansion * expansion_factor
                displacement[i, 1] = y * poisson_expansion * expansion_factor
        
        return displacement
    
    def calculate_geometric_nonlinearity(self, points, compression_ratio):
        """기하학적 비선형성 계산"""
        displacement = np.zeros_like(points)
        
        # 좌굴 효과 (압축시 불안정성)
        buckling_threshold = 0.15
        if compression_ratio > buckling_threshold:
            buckling_factor = (compression_ratio - buckling_threshold) / (1 - buckling_threshold)
            
            for i, (x, y, z) in enumerate(points):
                height_factor = z / self.cylinder_height
                radial_distance = np.sqrt(x**2 + y**2)
                
                # 상단부에서 더 큰 좌굴
                if height_factor > 0.7:
                    buckling_amplitude = buckling_factor * 0.3 * (height_factor - 0.7)
                    
                    # 좌굴 패턴 (4개 웨이브)
                    theta = np.arctan2(y, x)
                    buckling_pattern = np.sin(4 * theta) * buckling_amplitude
                    
                    if radial_distance > 0:
                        displacement[i, 0] += x/radial_distance * buckling_pattern
                        displacement[i, 1] += y/radial_distance * buckling_pattern
        
        return displacement
    
    def calculate_material_nonlinearity(self, points, compression_ratio):
        """재료 비선형성 계산"""
        displacement = np.zeros_like(points)
        
        # 소성 변형 (항복 후 영구 변형)
        if compression_ratio > self.plasticity_threshold:
            plastic_strain = (compression_ratio - self.plasticity_threshold) * self.hardening_factor
            
            for i, (x, y, z) in enumerate(points):
                height_factor = z / self.cylinder_height
                
                # 소성 변형은 주로 상단부에서 발생
                plastic_factor = plastic_strain * height_factor**2
                
                # 축 방향 소성 변형
                displacement[i, 2] -= plastic_factor * self.cylinder_height * 0.1
                
                # 반지름 방향 소성 팽창
                radial_distance = np.sqrt(x**2 + y**2)
                if radial_distance > 0:
                    plastic_expansion = plastic_factor * 0.05
                    displacement[i, 0] += x * plastic_expansion
                    displacement[i, 1] += y * plastic_expansion
        
        return displacement
    
    def calculate_contact_effects(self, points, compression_ratio):
        """접촉 및 경계 효과"""
        displacement = np.zeros_like(points)
        
        # 상단면 접촉 효과
        contact_zone_height = 0.1  # 접촉 영향 구역
        
        for i, (x, y, z) in enumerate(points):
            if z > self.cylinder_height - contact_zone_height:
                # 접촉부 근처에서 응력 집중으로 인한 추가 변형
                contact_factor = (z - (self.cylinder_height - contact_zone_height)) / contact_zone_height
                stress_concentration = 1.0 + 2.0 * contact_factor * compression_ratio
                
                # 접촉부 변형 집중
                displacement[i, 2] -= compression_ratio * contact_factor * 0.2
                
                # 접촉부 반지름 방향 팽창 증가
                radial_distance = np.sqrt(x**2 + y**2)
                if radial_distance > 0:
                    contact_expansion = compression_ratio * contact_factor * 0.15
                    displacement[i, 0] += x * contact_expansion
                    displacement[i, 1] += y * contact_expansion
        
        return displacement
    
    def calculate_stress_field(self, points, displacement, compression_ratio):
        """응력장 계산"""
        stress_levels = np.zeros(len(points))
        
        for i, (x, y, z) in enumerate(points):
            # 기본 압축 응력
            height_factor = z / self.cylinder_height
            base_stress = compression_ratio * 50  # MPa
            
            # 높이에 따른 응력 분포
            axial_stress = base_stress * (1.5 - 0.5 * height_factor)
            
            # 반지름 방향 응력 (Poisson 효과)
            radial_distance = np.sqrt(x**2 + y**2)
            radial_stress = base_stress * self.model.nu.item() * 0.3
            
            # 접촉부 응력 집중
            if z > self.cylinder_height * 0.8:
                contact_factor = (z - self.cylinder_height * 0.8) / (self.cylinder_height * 0.2)
                stress_concentration = 1.0 + 3.0 * contact_factor
                axial_stress *= stress_concentration
            
            # 좌굴로 인한 응력 증가
            if compression_ratio > 0.15:
                buckling_stress = (compression_ratio - 0.15) * 30
                axial_stress += buckling_stress
            
            # von Mises 등가 응력
            stress_levels[i] = np.sqrt(axial_stress**2 + radial_stress**2)
        
        return stress_levels
    
    def create_enhanced_frame(self, step, compression_ratio):
        """향상된 프레임 생성"""
        # 메쉬 생성
        original_points = self.generate_detailed_cylinder_mesh()
        
        # 향상된 변형 계산
        displacement = self.calculate_enhanced_deformation(original_points, compression_ratio)
        
        # 변형 증폭 (시각적 효과를 위해)
        displacement *= self.force_amplification
        
        # 변형된 점들
        deformed_points = original_points + displacement
        
        # 응력 계산
        stress_levels = self.calculate_stress_field(original_points, displacement, compression_ratio)
        
        # 시각화
        fig = plt.figure(figsize=(20, 12))
        
        # 1. 변형 전후 비교 (측면도)
        ax1 = fig.add_subplot(231, projection='3d')
        ax1.scatter(original_points[:, 0], original_points[:, 1], original_points[:, 2], 
                   c='lightblue', alpha=0.3, s=8, label='Original')
        ax1.scatter(deformed_points[:, 0], deformed_points[:, 1], deformed_points[:, 2], 
                   c='red', alpha=0.8, s=15, label='Deformed')
        ax1.set_title(f'Deformation Comparison\nCompression: {compression_ratio:.1%}', fontsize=12)
        ax1.legend()
        ax1.view_init(elev=0, azim=0)  # 측면도
        
        # 2. 응력 분포 (3D)
        ax2 = fig.add_subplot(232, projection='3d')
        scatter = ax2.scatter(deformed_points[:, 0], deformed_points[:, 1], deformed_points[:, 2], 
                            c=stress_levels, cmap='plasma', s=20, alpha=0.8)
        ax2.set_title('Stress Distribution\n(von Mises)', fontsize=12)
        plt.colorbar(scatter, ax=ax2, label='Stress (MPa)', shrink=0.6)
        ax2.view_init(elev=20, azim=45)
        
        # 3. 변형 벡터 필드
        ax3 = fig.add_subplot(233, projection='3d')
        # 벡터 필드 샘플링
        sample_indices = np.arange(0, len(original_points), max(1, len(original_points)//80))
        ax3.quiver(original_points[sample_indices, 0], 
                  original_points[sample_indices, 1], 
                  original_points[sample_indices, 2],
                  displacement[sample_indices, 0], 
                  displacement[sample_indices, 1], 
                  displacement[sample_indices, 2],
                  length=0.1, color='green', alpha=0.7, arrow_length_ratio=0.1)
        ax3.set_title('Displacement Vectors', fontsize=12)
        ax3.view_init(elev=30, azim=60)
        
        # 4. 상면도 (변형 패턴)
        ax4 = fig.add_subplot(234)
        top_mask = original_points[:, 2] > self.cylinder_height * 0.9
        if np.any(top_mask):
            top_original = original_points[top_mask]
            top_deformed = deformed_points[top_mask]
            top_stress = stress_levels[top_mask]
            
            ax4.scatter(top_original[:, 0], top_original[:, 1], c='lightblue', s=20, alpha=0.5, label='Original')
            scatter4 = ax4.scatter(top_deformed[:, 0], top_deformed[:, 1], c=top_stress, 
                                 cmap='plasma', s=30, alpha=0.8, label='Deformed')
            ax4.set_title('Top View - Deformation Pattern', fontsize=12)
            ax4.set_xlabel('X')
            ax4.set_ylabel('Y')
            ax4.axis('equal')
            ax4.legend()
            plt.colorbar(scatter4, ax=ax4, label='Stress (MPa)')
        
        # 5. 측면 단면도
        ax5 = fig.add_subplot(235)
        mid_mask = np.abs(original_points[:, 1]) < 0.1  # Y=0 근처 단면
        mid_mask = mid_mask & (original_points[:, 0] >= 0)  # 양의 X만
        if np.any(mid_mask):
            mid_original = original_points[mid_mask]
            mid_deformed = deformed_points[mid_mask]
            mid_stress = stress_levels[mid_mask]
            
            ax5.scatter(mid_original[:, 0], mid_original[:, 2], c='lightblue', s=15, alpha=0.5, label='Original')
            scatter5 = ax5.scatter(mid_deformed[:, 0], mid_deformed[:, 2], c=mid_stress, 
                                 cmap='plasma', s=25, alpha=0.8, label='Deformed')
            ax5.set_title('Cross-Section View (X-Z)', fontsize=12)
            ax5.set_xlabel('Radius (X)')
            ax5.set_ylabel('Height (Z)')
            ax5.legend()
            plt.colorbar(scatter5, ax=ax5, label='Stress (MPa)')
        
        # 6. 변형률 분포
        ax6 = fig.add_subplot(236)
        strain_magnitude = np.linalg.norm(displacement, axis=1) / np.linalg.norm(original_points, axis=1)
        strain_magnitude = np.nan_to_num(strain_magnitude)
        heights = original_points[:, 2]
        
        ax6.scatter(heights, strain_magnitude, c=stress_levels, cmap='plasma', alpha=0.7, s=20)
        ax6.set_title('Strain vs Height Distribution', fontsize=12)
        ax6.set_xlabel('Height (Z)')
        ax6.set_ylabel('Strain Magnitude')
        ax6.grid(True, alpha=0.3)
        
        # 모든 3D 축 범위 설정
        for ax in [ax1, ax2, ax3]:
            ax.set_xlim([-1.8, 1.8])
            ax.set_ylim([-1.8, 1.8])
            ax.set_zlim([0, 2.5])
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
        
        plt.tight_layout()
        
        # 프레임 저장
        frame_path = self.output_dir / f"enhanced_plastic_cylinder_step_{step:03d}.png"
        plt.savefig(frame_path, dpi=200, bbox_inches='tight')
        plt.close()
        
        # 결과 데이터
        result = {
            'step': step,
            'compression_ratio': compression_ratio,
            'original_points': original_points,
            'deformed_points': deformed_points,
            'displacement': displacement,
            'stress_levels': stress_levels,
            'max_displacement': np.max(np.linalg.norm(displacement, axis=1)),
            'max_stress': np.max(stress_levels),
            'avg_strain': np.mean(strain_magnitude)
        }
        
        print(f"프레임 {step+1:03d}: 압축={compression_ratio:6.1%}, "
              f"최대변위={result['max_displacement']:.3f}, "
              f"최대응력={result['max_stress']:.1f}MPa, "
              f"평균변형률={result['avg_strain']:.4f}")
        
        return result
    
    def run_enhanced_simulation(self):
        """향상된 시뮬레이션 실행"""
        print("=== 향상된 플라스틱 원통 변형 시뮬레이션 시작 ===")
        print(f"원통 사양: R={self.cylinder_radius:.1f}, H={self.cylinder_height:.1f}, t={self.wall_thickness:.2f}")
        print(f"최대 압축률: {self.max_compression_ratio:.1%}")
        print(f"변형 증폭: {self.force_amplification:.1f}x")
        print(f"시뮬레이션 스텝: {self.compression_steps}")
        
        results = []
        
        for step in range(self.compression_steps + 1):
            # 비선형 압축 증가 (초기에는 천천히, 나중에는 빠르게)
            normalized_step = step / self.compression_steps
            compression_ratio = self.max_compression_ratio * (normalized_step ** 1.5)
            
            # 프레임 생성
            result = self.create_enhanced_frame(step, compression_ratio)
            results.append(result)
            
            # 진행상황 출력
            if step % 15 == 0:
                print(f"진행률: {step}/{self.compression_steps} ({step/self.compression_steps*100:.1f}%)")
        
        print("=== 향상된 시뮬레이션 완료 ===")
        
        # 고급 분석
        self.analyze_enhanced_results(results)
        
        return results
    
    def analyze_enhanced_results(self, results):
        """향상된 결과 분석"""
        print("\n=== 향상된 시뮬레이션 결과 분석 ===")
        
        compression_ratios = [r['compression_ratio'] for r in results]
        max_displacements = [r['max_displacement'] for r in results]
        max_stresses = [r['max_stress'] for r in results]
        avg_strains = [r['avg_strain'] for r in results]
        
        # 고급 분석 그래프
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. 압축-변위 관계 (비선형)
        axes[0,0].plot(np.array(compression_ratios)*100, max_displacements, 'b-o', linewidth=3, markersize=4)
        axes[0,0].set_xlabel('Compression Ratio (%)', fontsize=12)
        axes[0,0].set_ylabel('Max Displacement', fontsize=12)
        axes[0,0].set_title('Enhanced Compression-Displacement Curve', fontsize=14, fontweight='bold')
        axes[0,0].grid(True, alpha=0.3)
        
        # 2. 응력-변형률 관계
        axes[0,1].scatter(avg_strains, max_stresses, c=compression_ratios, cmap='viridis', s=50, alpha=0.8)
        axes[0,1].set_xlabel('Average Strain', fontsize=12)
        axes[0,1].set_ylabel('Max Stress (MPa)', fontsize=12)
        axes[0,1].set_title('Stress-Strain Relationship', fontsize=14, fontweight='bold')
        axes[0,1].grid(True, alpha=0.3)
        cbar1 = plt.colorbar(axes[0,1].collections[0], ax=axes[0,1])
        cbar1.set_label('Compression Ratio')
        
        # 3. 변형 진화
        steps = list(range(len(results)))
        axes[1,0].plot(steps, max_displacements, 'r-', linewidth=2, label='Displacement')
        ax_twin = axes[1,0].twinx()
        ax_twin.plot(steps, max_stresses, 'g--', linewidth=2, label='Stress')
        axes[1,0].set_xlabel('Simulation Step', fontsize=12)
        axes[1,0].set_ylabel('Max Displacement', color='red', fontsize=12)
        ax_twin.set_ylabel('Max Stress (MPa)', color='green', fontsize=12)
        axes[1,0].set_title('Deformation Evolution', fontsize=14, fontweight='bold')
        axes[1,0].grid(True, alpha=0.3)
        
        # 4. 비선형성 지수
        nonlinearity_index = []
        for i in range(1, len(compression_ratios)):
            if compression_ratios[i] > 0:
                expected_linear = max_displacements[1] * (compression_ratios[i] / compression_ratios[1])
                actual = max_displacements[i]
                nonlinearity = actual / expected_linear if expected_linear > 0 else 1
                nonlinearity_index.append(nonlinearity)
        
        axes[1,1].plot(compression_ratios[1:len(nonlinearity_index)+1], nonlinearity_index, 'purple', linewidth=3, marker='s', markersize=4)
        axes[1,1].axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Linear behavior')
        axes[1,1].set_xlabel('Compression Ratio', fontsize=12)
        axes[1,1].set_ylabel('Nonlinearity Index', fontsize=12)
        axes[1,1].set_title('Material Nonlinearity', fontsize=14, fontweight='bold')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 분석 결과 저장
        analysis_path = self.output_dir.parent / "visualization_results" / "enhanced_plastic_cylinder_analysis.png"
        plt.savefig(analysis_path, dpi=200, bbox_inches='tight')
        plt.close()
        
        # 통계 출력
        print(f"분석 결과 저장: {analysis_path}")
        print(f"최종 압축률: {compression_ratios[-1]:.1%}")
        print(f"최대 변위: {max_displacements[-1]:.3f}")
        print(f"최대 응력: {max_stresses[-1]:.1f}MPa")
        print(f"평균 변형률: {avg_strains[-1]:.4f}")
        print(f"비선형성 지수: {nonlinearity_index[-1]:.2f}")
        if nonlinearity_index[-1] > 1.5:
            print("⚠️  강한 비선형 거동 감지 - 소성 변형 영역")
        elif nonlinearity_index[-1] > 1.2:
            print("⚠️  중간 비선형 거동 - 기하학적 비선형성")
        else:
            print("✅ 선형 탄성 거동 범위")

def main():
    """메인 실행 함수"""
    # 모델 경로
    model_path = "C:/Users/devmo/Downloads/defor - 복사본 (1)/defor - 복사본/10_model_checkpoints/checkpoints/best_model.pth"
    
    # 향상된 시뮬레이터 생성 및 실행
    simulator = EnhancedPlasticCylinderSimulator(model_path)
    results = simulator.run_enhanced_simulation()
    
    print(f"\n총 {len(results)}개의 향상된 프레임이 생성되었습니다.")
    print(f"결과 저장 위치: {simulator.output_dir}")

if __name__ == "__main__":
    main()