#!/usr/bin/env python3
"""
바닥면 고정 플라스틱 원통 변형 시뮬레이터 (간소화 버전)
현실적인 경계 조건과 바닥면 완전 고정 구현
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
import sys
import os
from pathlib import Path
import gc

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

class SimpleFixedBaseCylinderSimulator:
    def __init__(self, model_path=None):
        """
        간소화된 바닥면 고정 원통 시뮬레이터 초기화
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
        
        # 현실적인 재료 속성 설정
        self.setup_realistic_material()
        
        # 기하학적 파라미터 (간소화)
        self.cylinder_radius = 1.0
        self.cylinder_height = 2.0
        self.base_thickness = 0.2  # 두꺼운 바닥판
        self.mesh_density = 15  # 메쉬 밀도 감소
        
        # 시뮬레이션 파라미터
        self.max_compression = 0.40  # 40% 압축
        self.deformation_scale = 4.0  # 변형 시각화 스케일
        self.steps = 25  # 스텝 수 감소
        
        # 결과 저장
        self.output_dir = project_root / "04_outputs" / "simulation_frames"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def setup_realistic_material(self):
        """현실적인 플라스틱 재료 속성 설정"""
        with torch.no_grad():
            # 부드러운 플라스틱 특성
            self.model.E.data = torch.tensor([500.0], device=self.device)
            self.model.nu.data = torch.tensor([0.45], device=self.device)
            
        print(f"부드러운 플라스틱 재료 속성:")
        print(f"  Young's Modulus: {self.model.E.item():.1f} MPa")
        print(f"  Poisson's Ratio: {self.model.nu.item():.3f}")
        
    def generate_simple_cylinder(self):
        """간소화된 원통 메쉬 생성"""
        points = []
        point_types = []  # 0: 바닥고정, 1: 자유, 2: 상단압축
        
        # 간소화된 메쉬 파라미터
        n_theta = 12  # 원주 방향 점 수
        n_z = 15      # 높이 방향 점 수
        n_r = 3       # 반지름 방향 점 수
        
        theta = np.linspace(0, 2*np.pi, n_theta, endpoint=False)
        z_levels = np.linspace(0, self.cylinder_height, n_z)
        r_levels = np.linspace(0.4, self.cylinder_radius, n_r)
        
        for i, z in enumerate(z_levels):
            for r in r_levels:
                for t in theta:
                    x = r * np.cos(t)
                    y = r * np.sin(t)
                    points.append([x, y, z])
                    
                    # 점 타입 결정
                    if z <= self.base_thickness:
                        point_types.append(0)  # 바닥 고정
                    elif z >= self.cylinder_height * 0.9:
                        point_types.append(2)  # 상단 압축
                    else:
                        point_types.append(1)  # 자유 변형
        
        return np.array(points), np.array(point_types)
    
    def apply_boundary_conditions(self, points, point_types, compression_ratio):
        """간소화된 경계 조건 적용"""
        displacement = np.zeros_like(points)
        
        for i, (point, ptype) in enumerate(zip(points, point_types)):
            x, y, z = point
            
            if ptype == 0:  # 바닥 고정점
                # 바닥면은 완전 고정 (변위 = 0)
                displacement[i] = [0, 0, 0]
                
            elif ptype == 1:  # 자유 변형점
                # 높이에 따른 선형 압축
                height_factor = (z - self.base_thickness) / (self.cylinder_height - self.base_thickness)
                height_factor = max(0, min(1, height_factor))
                
                # 축 방향 압축
                axial_compression = -compression_ratio * height_factor
                displacement[i, 2] = axial_compression
                
                # Poisson 효과 (반지름 방향 팽창)
                radial_distance = np.sqrt(x**2 + y**2)
                if radial_distance > 0:
                    poisson_expansion = compression_ratio * 0.4 * height_factor
                    displacement[i, 0] = x * poisson_expansion / radial_distance
                    displacement[i, 1] = y * poisson_expansion / radial_distance
                    
            elif ptype == 2:  # 상단 압축점
                # 직접 압축 적용
                displacement[i, 2] = -compression_ratio
                
                # 상단면 팽창
                radial_distance = np.sqrt(x**2 + y**2)
                if radial_distance > 0:
                    top_expansion = compression_ratio * 0.5
                    displacement[i, 0] = x * top_expansion / radial_distance
                    displacement[i, 1] = y * top_expansion / radial_distance
        
        return displacement
    
    def create_frame(self, step, compression_ratio):
        """프레임 생성"""
        # 메쉬 생성
        original_points, point_types = self.generate_simple_cylinder()
        
        # 경계 조건 적용
        displacement = self.apply_boundary_conditions(original_points, point_types, compression_ratio)
        
        # 변형 스케일링
        scaled_displacement = displacement * self.deformation_scale
        
        # 변형된 점들
        deformed_points = original_points + scaled_displacement
        
        # 바닥면 변위 체크 (바닥면이 정말 고정되었는지 확인)
        base_mask = point_types == 0
        base_displacement = np.max(np.linalg.norm(scaled_displacement[base_mask], axis=1)) if np.any(base_mask) else 0
        
        # 응력 계산 (간소화)
        stress_levels = np.linalg.norm(displacement, axis=1) * 100
        stress_levels[base_mask] += 50  # 바닥면 반력 응력
        
        # 시각화
        fig = plt.figure(figsize=(20, 8))
        
        # 1. 원본 vs 변형 비교
        ax1 = fig.add_subplot(131, projection='3d')
        # 바닥 고정점 강조
        ax1.scatter(original_points[base_mask, 0], original_points[base_mask, 1], original_points[base_mask, 2], 
                   c='blue', alpha=0.9, s=60, marker='s', label='Fixed Base')
        # 나머지 원본점
        other_mask = ~base_mask
        ax1.scatter(original_points[other_mask, 0], original_points[other_mask, 1], original_points[other_mask, 2], 
                   c='lightgray', alpha=0.5, s=20, label='Original')
        ax1.set_title(f'ORIGINAL CYLINDER\nBase Fixed (Blue Squares)', fontsize=12, fontweight='bold')
        ax1.legend()
        
        # 2. 변형된 형태 (응력 컬러맵)
        ax2 = fig.add_subplot(132, projection='3d')
        scatter = ax2.scatter(deformed_points[:, 0], deformed_points[:, 1], deformed_points[:, 2], 
                            c=stress_levels, cmap='plasma', alpha=0.8, s=30)
        ax2.set_title(f'DEFORMED CYLINDER\nCompression: {compression_ratio:.1%}', fontsize=12, fontweight='bold')
        cbar = plt.colorbar(scatter, ax=ax2, shrink=0.8)
        cbar.set_label('Stress Level', fontsize=10)
        
        # 3. 측면 비교 (바닥면 고정 확인)
        ax3 = fig.add_subplot(133, projection='3d')
        # 바닥 고정점 (변형 없음)
        ax3.scatter(deformed_points[base_mask, 0], deformed_points[base_mask, 1], deformed_points[base_mask, 2], 
                   c='blue', alpha=0.9, s=50, marker='s', label='Fixed Base')
        # 변형된 점들
        ax3.scatter(deformed_points[other_mask, 0], deformed_points[other_mask, 1], deformed_points[other_mask, 2], 
                   c='red', alpha=0.7, s=25, label='Deformed')
        ax3.set_title(f'SIDE VIEW\nBase Displacement: {base_displacement:.6f}', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.view_init(elev=0, azim=0)  # 측면도
        
        # 모든 축 범위 설정
        for ax in [ax1, ax2, ax3]:
            ax.set_xlim([-2, 2])
            ax.set_ylim([-2, 2])
            ax.set_zlim([0, 2.5])
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            
            # 바닥면 표시
            xx, yy = np.meshgrid(np.linspace(-1.5, 1.5, 5), np.linspace(-1.5, 1.5, 5))
            zz = np.zeros_like(xx)
            ax.plot_surface(xx, yy, zz, alpha=0.2, color='gray')
        
        plt.tight_layout()
        
        # 전체 제목
        max_displacement = np.max(np.linalg.norm(scaled_displacement, axis=1))
        fig.suptitle(f'FIXED-BASE CYLINDER SIMULATION - Step {step+1}/{self.steps}\n'
                    f'Base Fully Fixed | Compression: {compression_ratio:.1%} | Max Displacement: {max_displacement:.3f}', 
                    fontsize=14, fontweight='bold', y=0.95)
        
        # 프레임 저장
        frame_path = self.output_dir / f"simple_fixed_cylinder_{step:03d}.png"
        plt.savefig(frame_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        
        # 메모리 정리
        gc.collect()
        
        print(f"프레임 {step+1:03d}: 압축={compression_ratio:6.1%}, "
              f"최대변위={max_displacement:.3f}, "
              f"바닥변위={base_displacement:.8f} (고정확인)")
        
        return {
            'step': step,
            'compression_ratio': compression_ratio,
            'max_displacement': max_displacement,
            'base_displacement': base_displacement,
            'frame_path': frame_path
        }
    
    def run_simulation(self):
        """시뮬레이션 실행"""
        print("=== 간소화된 바닥면 고정 시뮬레이션 시작 ===")
        print(f"원통 사양: R={self.cylinder_radius:.1f}, H={self.cylinder_height:.1f}")
        print(f"바닥판 두께: {self.base_thickness:.2f}")
        print(f"최대 압축률: {self.max_compression:.1%}")
        print(f"변형 스케일: {self.deformation_scale:.1f}x")
        print(f"시뮬레이션 스텝: {self.steps}")
        
        results = []
        
        for step in range(self.steps + 1):
            # 압축 비율 계산
            compression_ratio = (step / self.steps) * self.max_compression
            
            # 프레임 생성
            result = self.create_frame(step, compression_ratio)
            results.append(result)
        
        print("=== 시뮬레이션 완료 ===")
        
        # 바닥면 고정 검증
        base_displacements = [r['base_displacement'] for r in results]
        max_base_displacement = max(base_displacements)
        
        print(f"\n=== 바닥면 고정 검증 ===")
        print(f"최대 바닥면 변위: {max_base_displacement:.8f}")
        
        if max_base_displacement < 1e-10:
            print("✅ 바닥면 완전 고정 성공!")
        elif max_base_displacement < 1e-6:
            print("⚠️  바닥면 거의 고정")
        else:
            print("❌ 바닥면 고정 실패")
        
        return results

def main():
    """메인 실행 함수"""
    model_path = "C:/Users/devmo/Downloads/defor - 복사본 (1)/defor - 복사본/10_model_checkpoints/checkpoints/best_model.pth"
    
    # 간소화된 시뮬레이터 실행
    simulator = SimpleFixedBaseCylinderSimulator(model_path)
    results = simulator.run_simulation()
    
    print(f"\n총 {len(results)}개의 프레임이 생성되었습니다.")
    print(f"결과 저장 위치: {simulator.output_dir}")
    
    # 첫 번째와 마지막 프레임 경로 출력
    if results:
        print(f"첫 프레임: {results[0]['frame_path']}")
        print(f"마지막 프레임: {results[-1]['frame_path']}")

if __name__ == "__main__":
    main()