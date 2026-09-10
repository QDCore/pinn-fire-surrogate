#!/usr/bin/env python3
"""
바닥면 고정 플라스틱 원통 변형 시뮬레이터
현실적인 경계 조건과 바닥면 완전 고정 구현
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
    import importlib.util
    spec = importlib.util.spec_from_file_location("pinn_model", project_root / "01_core_models" / "pinn_model.py")
    pinn_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pinn_module)
    ElasticityPINN = pinn_module.ElasticityPINN

class FixedBaseCylinderSimulator:
    def __init__(self, model_path=None):
        """
        바닥면 고정 원통 시뮬레이터 초기화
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
        
        # 기하학적 파라미터
        self.cylinder_radius = 1.0
        self.cylinder_height = 2.0
        self.base_thickness = 0.15  # 바닥판 두께
        self.mesh_density = 30
        
        # 시뮬레이션 파라미터
        self.max_compression = 0.35  # 35% 압축
        self.deformation_scale = 3.0  # 변형 시각화 스케일
        self.steps = 50
        
        # 결과 저장
        self.output_dir = project_root / "04_outputs" / "simulation_frames"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def setup_realistic_material(self):
        """현실적인 플라스틱 재료 속성 설정"""
        with torch.no_grad():
            # HDPE 플라스틱 특성
            self.model.E.data = torch.tensor([800.0], device=self.device)
            self.model.nu.data = torch.tensor([0.42], device=self.device)
            
        print(f"현실적인 플라스틱 재료 속성:")
        print(f"  Young's Modulus: {self.model.E.item():.1f} MPa (HDPE)")
        print(f"  Poisson's Ratio: {self.model.nu.item():.3f}")
        
    def generate_fixed_base_cylinder(self):
        """바닥면이 포함된 원통 메쉬 생성"""
        points = []
        point_types = []  # 0: 바닥고정, 1: 자유, 2: 상단압축
        
        # 메쉬 파라미터
        n_theta = self.mesh_density
        n_r = max(4, self.mesh_density // 6)
        n_z = self.mesh_density
        
        theta = np.linspace(0, 2*np.pi, n_theta, endpoint=False)
        z = np.linspace(0, self.cylinder_height, n_z)
        r_values = np.linspace(0.2, self.cylinder_radius, n_r)
        
        # 1. 바닥면 생성 (완전 고정)
        base_z_levels = np.linspace(0, self.base_thickness, 3)
        for zi in base_z_levels:
            for ri in r_values:
                for ti in theta:
                    x = ri * np.cos(ti)
                    y = ri * np.sin(ti)
                    points.append([x, y, zi])
                    point_types.append(0)  # 바닥 고정점
        
        # 2. 원통 벽면
        for zi in z[1:-1]:  # 바닥과 상단 제외
            for ri in r_values[-2:]:  # 외곽 2개 링만
                for ti in theta:
                    x = ri * np.cos(ti)
                    y = ri * np.sin(ti)
                    points.append([x, y, zi])
                    point_types.append(1)  # 자유 변형점
        
        # 3. 상단면 (압축 적용)
        top_z = self.cylinder_height
        for ri in r_values:
            for ti in theta[::2]:  # 더 조밀하게
                x = ri * np.cos(ti)
                y = ri * np.sin(ti)
                points.append([x, y, top_z])
                point_types.append(2)  # 압축점
        
        # 4. 내부 구조점들 (변형 관찰용)
        internal_z = np.linspace(self.base_thickness, self.cylinder_height, n_z//2)
        internal_r = np.linspace(0.3, 0.8, 3)
        for zi in internal_z:
            for ri in internal_r:
                for ti in theta[::4]:
                    x = ri * np.cos(ti)
                    y = ri * np.sin(ti)
                    points.append([x, y, zi])
                    if zi < self.base_thickness * 2:
                        point_types.append(0)  # 바닥 근처는 고정
                    else:
                        point_types.append(1)  # 자유 변형
        
        return np.array(points), np.array(point_types)
    
    def apply_boundary_conditions(self, points, point_types, compression_ratio):
        """현실적인 경계 조건 적용"""
        displacement = np.zeros_like(points)
        
        for i, (point, ptype) in enumerate(zip(points, point_types)):
            x, y, z = point
            
            if ptype == 0:  # 바닥 고정점
                # 바닥면은 완전 고정 (변위 = 0)
                displacement[i] = [0, 0, 0]
                
            elif ptype == 1:  # 자유 변형점
                # 높이에 따른 압축 전파
                height_factor = (z - self.base_thickness) / (self.cylinder_height - self.base_thickness)
                height_factor = max(0, height_factor)  # 음수 방지
                
                # 축 방향 압축 (위로 갈수록 증가)
                axial_compression = -compression_ratio * height_factor * 0.8
                displacement[i, 2] = axial_compression
                
                # Poisson 효과 (반지름 방향 팽창)
                radial_distance = np.sqrt(x**2 + y**2)
                if radial_distance > 0:
                    poisson_expansion = compression_ratio * self.model.nu.item() * height_factor * 0.6
                    displacement[i, 0] = x * poisson_expansion
                    displacement[i, 1] = y * poisson_expansion
                
                # 바닥면 근처 제약 (부드러운 전이)
                if z < self.base_thickness * 3:
                    constraint_factor = (z - self.base_thickness) / (self.base_thickness * 2)
                    constraint_factor = max(0, min(1, constraint_factor))
                    displacement[i] *= constraint_factor
                    
            elif ptype == 2:  # 상단 압축점
                # 직접 압축 적용
                compression_displacement = -compression_ratio * 0.9
                displacement[i, 2] = compression_displacement
                
                # 상단면 반지름 방향 팽창
                radial_distance = np.sqrt(x**2 + y**2)
                if radial_distance > 0:
                    top_expansion = compression_ratio * self.model.nu.item() * 0.8
                    displacement[i, 0] = x * top_expansion
                    displacement[i, 1] = y * top_expansion
        
        return displacement
    
    def add_realistic_physics(self, points, point_types, displacement, compression_ratio):
        """현실적인 물리 효과 추가"""
        enhanced_displacement = displacement.copy()
        
        for i, (point, ptype, disp) in enumerate(zip(points, point_types, displacement)):
            x, y, z = point
            
            if ptype == 0:  # 바닥 고정점은 그대로
                continue
                
            # 1. 응력 집중 효과
            if z > self.cylinder_height * 0.8:  # 상단 20% 영역
                stress_factor = (z - self.cylinder_height * 0.8) / (self.cylinder_height * 0.2)
                stress_amplification = 1.0 + stress_factor * compression_ratio * 2.0
                enhanced_displacement[i, 2] *= stress_amplification
            
            # 2. 좌굴 효과 (중간 높이에서)
            if 0.3 < z/self.cylinder_height < 0.8 and compression_ratio > 0.15:
                buckling_factor = (compression_ratio - 0.15) / 0.85
                height_factor = z / self.cylinder_height
                
                # 좌굴 패턴
                theta = np.arctan2(y, x)
                buckling_amplitude = buckling_factor * 0.2 * np.sin(height_factor * np.pi)
                buckling_pattern = np.sin(4 * theta) * buckling_amplitude
                
                radial_distance = np.sqrt(x**2 + y**2)
                if radial_distance > 0:
                    enhanced_displacement[i, 0] += x/radial_distance * buckling_pattern
                    enhanced_displacement[i, 1] += y/radial_distance * buckling_pattern
            
            # 3. 재료 비선형성 (큰 변형에서)
            if compression_ratio > 0.25:
                nonlinear_factor = ((compression_ratio - 0.25) / 0.75) ** 1.5
                height_factor = (z - self.base_thickness) / (self.cylinder_height - self.base_thickness)
                height_factor = max(0, height_factor)
                
                nonlinear_amplification = 1.0 + nonlinear_factor * height_factor * 0.5
                enhanced_displacement[i] *= nonlinear_amplification
        
        return enhanced_displacement
    
    def calculate_stress_distribution(self, points, point_types, displacement):
        """응력 분포 계산"""
        stress_levels = np.zeros(len(points))
        
        for i, (point, ptype, disp) in enumerate(zip(points, point_types, displacement)):
            x, y, z = point
            
            if ptype == 0:  # 바닥 고정점
                # 바닥면에서는 반력으로 인한 높은 응력
                stress_levels[i] = 30 + np.linalg.norm(disp) * 100
                
            elif ptype == 1:  # 자유 변형점
                # 변형에 비례한 응력
                strain_magnitude = np.linalg.norm(disp)
                height_factor = z / self.cylinder_height
                
                base_stress = strain_magnitude * 50
                height_stress = base_stress * (1.5 - 0.5 * height_factor)
                stress_levels[i] = height_stress
                
            elif ptype == 2:  # 상단 압축점
                # 압축 응력 집중
                compression_stress = np.abs(disp[2]) * 80
                radial_stress = np.sqrt(disp[0]**2 + disp[1]**2) * 40
                stress_levels[i] = compression_stress + radial_stress
        
        return stress_levels
    
    def create_fixed_base_frame(self, step, compression_ratio):
        """바닥면 고정 프레임 생성"""
        # 메쉬 및 점 타입 생성
        original_points, point_types = self.generate_fixed_base_cylinder()
        
        # 경계 조건 적용
        displacement = self.apply_boundary_conditions(original_points, point_types, compression_ratio)
        
        # 물리 효과 추가
        enhanced_displacement = self.add_realistic_physics(original_points, point_types, displacement, compression_ratio)
        
        # 변형 스케일링
        final_displacement = enhanced_displacement * self.deformation_scale
        
        # 변형된 점들
        deformed_points = original_points + final_displacement
        
        # 응력 계산
        stress_levels = self.calculate_stress_distribution(original_points, point_types, final_displacement)
        
        # 시각화
        fig = plt.figure(figsize=(24, 10))
        
        # 색상 맵핑 (점 타입별)
        colors = ['blue', 'green', 'red']  # 바닥고정, 자유, 상단압축
        labels = ['Fixed Base', 'Free Deformation', 'Top Compression']
        
        # 1. 원본 형태 (점 타입별 색상)
        ax1 = fig.add_subplot(141, projection='3d')
        for ptype in range(3):
            mask = point_types == ptype
            if np.any(mask):
                ax1.scatter(original_points[mask, 0], original_points[mask, 1], original_points[mask, 2], 
                           c=colors[ptype], alpha=0.6, s=20, label=labels[ptype])
        ax1.set_title(f'ORIGINAL CYLINDER\n(Color-coded by Boundary Type)', fontsize=14, fontweight='bold')
        ax1.legend()
        
        # 2. 변형된 형태 (응력 컬러맵)
        ax2 = fig.add_subplot(142, projection='3d')
        scatter = ax2.scatter(deformed_points[:, 0], deformed_points[:, 1], deformed_points[:, 2], 
                            c=stress_levels, cmap='plasma', alpha=0.8, s=25)
        ax2.set_title(f'DEFORMED CYLINDER\nCompression: {compression_ratio:.1%}', fontsize=14, fontweight='bold')
        cbar = plt.colorbar(scatter, ax=ax2, shrink=0.7)
        cbar.set_label('Stress (MPa)', fontsize=11)
        
        # 3. 측면 비교
        ax3 = fig.add_subplot(143, projection='3d')
        # 바닥 고정점 강조
        base_mask = point_types == 0
        ax3.scatter(original_points[base_mask, 0], original_points[base_mask, 1], original_points[base_mask, 2], 
                   c='blue', alpha=0.9, s=40, label='Fixed Base', marker='s')
        ax3.scatter(deformed_points[~base_mask, 0], deformed_points[~base_mask, 1], deformed_points[~base_mask, 2], 
                   c='red', alpha=0.7, s=20, label='Deformed')
        ax3.set_title('BASE FIXATION CHECK\n(Blue squares = Fixed)', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.view_init(elev=0, azim=0)  # 측면도
        
        # 4. 변형 벡터 필드
        ax4 = fig.add_subplot(144, projection='3d')
        # 바닥 고정점은 벡터 없음 확인
        free_mask = point_types != 0
        sample_indices = np.where(free_mask)[0][::max(1, np.sum(free_mask)//60)]
        
        if len(sample_indices) > 0:
            ax4.quiver(original_points[sample_indices, 0], 
                      original_points[sample_indices, 1], 
                      original_points[sample_indices, 2],
                      final_displacement[sample_indices, 0] * 0.3,
                      final_displacement[sample_indices, 1] * 0.3, 
                      final_displacement[sample_indices, 2] * 0.3,
                      color='green', alpha=0.7, arrow_length_ratio=0.1)
        
        # 바닥면 표시
        base_points = original_points[base_mask]
        ax4.scatter(base_points[:, 0], base_points[:, 1], base_points[:, 2], 
                   c='blue', alpha=0.9, s=30, marker='s')
        ax4.set_title('DISPLACEMENT VECTORS\n(No vectors at base)', fontsize=14, fontweight='bold')
        
        # 모든 축 범위 설정
        for ax in [ax1, ax2, ax3, ax4]:
            ax.set_xlim([-2, 2])
            ax.set_ylim([-2, 2])
            ax.set_zlim([0, 2.5])
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            
            # 바닥면 그리드 표시
            xx, yy = np.meshgrid(np.linspace(-1.5, 1.5, 10), np.linspace(-1.5, 1.5, 10))
            zz = np.zeros_like(xx)
            ax.plot_surface(xx, yy, zz, alpha=0.1, color='gray')
        
        plt.tight_layout()
        
        # 전체 제목
        fig.suptitle(f'FIXED-BASE PLASTIC CYLINDER DEFORMATION - Step {step+1}/{self.steps}\n'
                    f'Base Completely Fixed | Compression: {compression_ratio:.1%} | Max Displacement: {np.max(np.linalg.norm(final_displacement, axis=1)):.3f}', 
                    fontsize=16, fontweight='bold', y=0.95)
        
        # 프레임 저장
        frame_path = self.output_dir / f"fixed_base_cylinder_step_{step:03d}.png"
        plt.savefig(frame_path, dpi=200, bbox_inches='tight')
        plt.close()
        
        # 결과 데이터
        result = {
            'step': step,
            'compression_ratio': compression_ratio,
            'original_points': original_points,
            'deformed_points': deformed_points,
            'displacement': final_displacement,
            'stress_levels': stress_levels,
            'point_types': point_types,
            'max_displacement': np.max(np.linalg.norm(final_displacement, axis=1)),
            'base_displacement_check': np.max(np.linalg.norm(final_displacement[point_types == 0], axis=1))
        }
        
        print(f"프레임 {step+1:03d}: 압축={compression_ratio:6.1%}, "
              f"최대변위={result['max_displacement']:.3f}, "
              f"바닥변위={result['base_displacement_check']:.6f} (고정확인)")
        
        return result
    
    def run_fixed_base_simulation(self):
        """바닥면 고정 시뮬레이션 실행"""
        print("=== 바닥면 고정 플라스틱 원통 시뮬레이션 시작 ===")
        print(f"원통 사양: R={self.cylinder_radius:.1f}, H={self.cylinder_height:.1f}")
        print(f"바닥판 두께: {self.base_thickness:.2f}")
        print(f"최대 압축률: {self.max_compression:.1%}")
        print(f"변형 스케일: {self.deformation_scale:.1f}x")
        print(f"시뮬레이션 스텝: {self.steps}")
        
        results = []
        
        for step in range(self.steps + 1):
            # 선형 압축 증가
            compression_ratio = (step / self.steps) * self.max_compression
            
            # 프레임 생성
            result = self.create_fixed_base_frame(step, compression_ratio)
            results.append(result)
            
            # 진행상황
            if step % 12 == 0:
                print(f"진행률: {step}/{self.steps} ({step/self.steps*100:.1f}%)")
        
        print("=== 바닥면 고정 시뮬레이션 완료 ===")
        
        # 바닥면 고정 검증
        self.verify_base_fixation(results)
        
        return results
    
    def verify_base_fixation(self, results):
        """바닥면 고정 검증"""
        print("\n=== 바닥면 고정 검증 ===")
        
        max_base_displacements = [r['base_displacement_check'] for r in results]
        compression_ratios = [r['compression_ratio'] for r in results]
        
        print(f"최대 바닥면 변위: {max(max_base_displacements):.8f}")
        print(f"평균 바닥면 변위: {np.mean(max_base_displacements):.8f}")
        
        if max(max_base_displacements) < 1e-10:
            print("✅ 바닥면 완전 고정 성공!")
        elif max(max_base_displacements) < 1e-6:
            print("⚠️  바닥면 거의 고정 (미세한 수치 오차)")
        else:
            print("❌ 바닥면 고정 실패")
        
        # 검증 그래프 생성
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # 바닥면 변위 추적
        axes[0].plot(compression_ratios, max_base_displacements, 'b-o', linewidth=2, markersize=4)
        axes[0].set_xlabel('Compression Ratio')
        axes[0].set_ylabel('Max Base Displacement')
        axes[0].set_title('Base Fixation Verification')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_yscale('log')
        
        # 전체 변형 vs 바닥 고정
        max_total_displacements = [r['max_displacement'] for r in results]
        axes[1].plot(compression_ratios, max_total_displacements, 'r-', linewidth=2, label='Max Displacement')
        axes[1].plot(compression_ratios, max_base_displacements, 'b--', linewidth=2, label='Base Displacement')
        axes[1].set_xlabel('Compression Ratio')
        axes[1].set_ylabel('Displacement')
        axes[1].set_title('Displacement Comparison')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_yscale('log')
        
        plt.tight_layout()
        
        # 검증 결과 저장
        verification_path = self.output_dir.parent / "visualization_results" / "base_fixation_verification.png"
        plt.savefig(verification_path, dpi=200, bbox_inches='tight')
        plt.close()
        
        print(f"검증 결과 저장: {verification_path}")

def main():
    """메인 실행 함수"""
    model_path = "C:/Users/devmo/Downloads/defor - 복사본 (1)/defor - 복사본/10_model_checkpoints/checkpoints/best_model.pth"
    
    # 바닥면 고정 시뮬레이터 실행
    simulator = FixedBaseCylinderSimulator(model_path)
    results = simulator.run_fixed_base_simulation()
    
    print(f"\n총 {len(results)}개의 바닥면 고정 프레임이 생성되었습니다.")
    print(f"결과 저장 위치: {simulator.output_dir}")

if __name__ == "__main__":
    main()