#!/usr/bin/env python3
"""
고급 플라스틱 원통 변형 시뮬레이터
물리 기반 렌더링과 실시간 상호작용이 가능한 시뮬레이터
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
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

class AdvancedPlasticCylinderSimulator:
    def __init__(self, model_path=None):
        """
        고급 플라스틱 원통 시뮬레이터 초기화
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
        
        # 고급 물리 설정
        self.setup_advanced_physics()
        
        # 원통 파라미터
        self.cylinder_radius = 1.0
        self.cylinder_height = 2.0
        self.wall_thickness = 0.1  # 벽 두께
        self.mesh_resolution = 40
        
        # 시뮬레이션 파라미터
        self.max_force = 1000.0  # N
        self.loading_rate = 50.0  # N/s
        self.simulation_steps = 100
        self.dt = 0.02  # 시간 스텝
        
        # 애니메이션 설정
        self.animation_speed = 50  # ms per frame
        
        # 결과 저장
        self.output_dir = project_root / "04_outputs" / "simulation_frames"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 시뮬레이션 상태
        self.current_force = 0.0
        self.simulation_time = 0.0
        self.deformation_history = []
        
    def setup_advanced_physics(self):
        """고급 물리 속성 설정"""
        # 플라스틱 종류별 물성값
        self.plastic_types = {
            'HDPE': {'E': 800, 'nu': 0.42, 'density': 0.96, 'yield_strength': 22},
            'PVC': {'E': 3000, 'nu': 0.38, 'density': 1.40, 'yield_strength': 50},
            'PP': {'E': 1300, 'nu': 0.41, 'density': 0.91, 'yield_strength': 32},
            'ABS': {'E': 2300, 'nu': 0.35, 'density': 1.05, 'yield_strength': 40}
        }
        
        # 기본 재질: HDPE
        self.current_material = 'HDPE'
        self.update_material_properties()
        
        # 비선형 거동 파라미터
        self.nonlinearity_factor = 0.1
        self.creep_factor = 0.05
        self.stress_concentration_factor = 2.0
        
    def update_material_properties(self):
        """재질 속성 업데이트"""
        props = self.plastic_types[self.current_material]
        
        with torch.no_grad():
            self.model.E.data = torch.tensor([props['E']], device=self.device)
            self.model.nu.data = torch.tensor([props['nu']], device=self.device)
            
        self.density = props['density']
        self.yield_strength = props['yield_strength']
        
        print(f"재질 업데이트: {self.current_material}")
        print(f"  Young's Modulus: {props['E']} MPa")
        print(f"  Poisson's Ratio: {props['nu']}")
        print(f"  Density: {props['density']} g/cm³")
        print(f"  Yield Strength: {props['yield_strength']} MPa")
        
    def generate_hollow_cylinder_mesh(self):
        """중공 원통 메쉬 생성"""
        points = []
        
        # 각도 및 높이 분할
        theta = np.linspace(0, 2*np.pi, self.mesh_resolution)
        z = np.linspace(0, self.cylinder_height, self.mesh_resolution)
        r_outer = self.cylinder_radius
        r_inner = self.cylinder_radius - self.wall_thickness
        
        # 벽면 점들
        for zi in z:
            for ti in theta:
                # 외벽
                x_outer = r_outer * np.cos(ti)
                y_outer = r_outer * np.sin(ti)
                points.append([x_outer, y_outer, zi])
                
                # 내벽 (상하단 제외)
                if 0.1 < zi < self.cylinder_height - 0.1:
                    x_inner = r_inner * np.cos(ti)
                    y_inner = r_inner * np.sin(ti)
                    points.append([x_inner, y_inner, zi])
        
        # 상하단면
        r_range = np.linspace(r_inner, r_outer, max(1, self.mesh_resolution//4))
        for ri in r_range:
            for ti in theta[::4]:
                x = ri * np.cos(ti)
                y = ri * np.sin(ti)
                # 바닥면
                points.append([x, y, 0])
                # 상면
                points.append([x, y, self.cylinder_height])
        
        return np.array(points)
    
    def calculate_stress_concentration(self, points, applied_force):
        """응력 집중 계산"""
        # 상단면 중앙에서의 거리 기반 응력 집중
        top_center = np.array([0, 0, self.cylinder_height])
        distances = np.linalg.norm(points - top_center, axis=1)
        
        # 응력 집중 팩터 계산
        stress_factors = np.ones(len(points))
        top_region_mask = (points[:, 2] > self.cylinder_height * 0.8)
        
        for i, dist in enumerate(distances):
            if top_region_mask[i]:
                # 중앙에 가까울수록 높은 응력
                normalized_dist = dist / self.cylinder_radius
                stress_factors[i] = 1.0 + self.stress_concentration_factor * np.exp(-normalized_dist * 3)
        
        return stress_factors
    
    def calculate_nonlinear_deformation(self, points, applied_force):
        """비선형 변형 계산"""
        # 기본 선형 변형
        coords = torch.FloatTensor(points).to(self.device)
        coords.requires_grad_(True)
        
        with torch.no_grad():
            linear_displacement = self.model(coords).cpu().numpy()
        
        # 비선형 효과 추가
        stress_factors = self.calculate_stress_concentration(points, applied_force)
        force_factor = applied_force / self.max_force
        
        # 비선형 변형 계산
        nonlinear_displacement = linear_displacement.copy()
        
        for i, (point, stress_factor) in enumerate(zip(points, stress_factors)):
            # 력에 따른 비선형 증폭
            nonlinear_factor = 1.0 + self.nonlinearity_factor * (force_factor ** 2) * stress_factor
            nonlinear_displacement[i] *= nonlinear_factor
            
            # 크리프 효과 (시간 의존성)
            creep_effect = 1.0 + self.creep_factor * self.simulation_time * force_factor
            nonlinear_displacement[i] *= creep_effect
            
            # 좌굴 효과 (압축시)
            if point[2] > self.cylinder_height * 0.5:  # 상단부
                buckling_factor = 1.0 + 0.5 * (force_factor ** 3) * stress_factor
                # 반지름 방향 변형 증가
                radial_dist = np.sqrt(point[0]**2 + point[1]**2)
                if radial_dist > 0:
                    radial_direction = np.array([point[0], point[1], 0]) / radial_dist
                    nonlinear_displacement[i, :2] += radial_direction[:2] * 0.1 * buckling_factor * force_factor
        
        return nonlinear_displacement
    
    def create_advanced_frame(self, step, applied_force):
        """고급 프레임 생성"""
        # 메쉬 생성
        original_points = self.generate_hollow_cylinder_mesh()
        
        # 비선형 변형 계산
        displacement = self.calculate_nonlinear_deformation(original_points, applied_force)
        deformed_points = original_points + displacement
        
        # 응력 계산
        stress_factors = self.calculate_stress_concentration(original_points, applied_force)
        stress_levels = stress_factors * applied_force / (np.pi * self.cylinder_radius * self.wall_thickness)
        
        # 시각화
        fig = plt.figure(figsize=(20, 8))
        
        # 1. 원본 vs 변형 비교
        ax1 = fig.add_subplot(141, projection='3d')
        ax1.scatter(original_points[:, 0], original_points[:, 1], original_points[:, 2], 
                   c='lightblue', alpha=0.4, s=15, label='원본')
        ax1.scatter(deformed_points[:, 0], deformed_points[:, 1], deformed_points[:, 2], 
                   c='red', alpha=0.7, s=20, label='변형')
        ax1.set_title(f'변형 비교\n힘: {applied_force:.1f}N')
        ax1.legend()
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        
        # 2. 응력 분포
        ax2 = fig.add_subplot(142, projection='3d')
        scatter = ax2.scatter(deformed_points[:, 0], deformed_points[:, 1], deformed_points[:, 2], 
                            c=stress_levels, cmap='hot', s=25, alpha=0.8)
        ax2.set_title('응력 분포\n(von Mises)')
        plt.colorbar(scatter, ax=ax2, label='응력 (MPa)', shrink=0.8)
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')
        
        # 3. 변형 벡터 필드
        ax3 = fig.add_subplot(143, projection='3d')
        sample_indices = np.arange(0, len(original_points), max(1, len(original_points)//50))
        ax3.quiver(original_points[sample_indices, 0], 
                  original_points[sample_indices, 1], 
                  original_points[sample_indices, 2],
                  displacement[sample_indices, 0], 
                  displacement[sample_indices, 1], 
                  displacement[sample_indices, 2],
                  length=0.1, color='green', alpha=0.7)
        ax3.set_title('변형 벡터 필드')
        ax3.set_xlabel('X')
        ax3.set_ylabel('Y')
        ax3.set_zlabel('Z')
        
        # 4. 단면도 (Z=height/2)
        ax4 = fig.add_subplot(144)
        mid_height_mask = np.abs(original_points[:, 2] - self.cylinder_height/2) < 0.1
        if np.any(mid_height_mask):
            mid_original = original_points[mid_height_mask]
            mid_deformed = deformed_points[mid_height_mask]
            mid_stress = stress_levels[mid_height_mask]
            
            ax4.scatter(mid_original[:, 0], mid_original[:, 1], c='lightblue', s=30, alpha=0.5, label='원본')
            scatter4 = ax4.scatter(mid_deformed[:, 0], mid_deformed[:, 1], c=mid_stress, 
                                 cmap='hot', s=40, alpha=0.8, label='변형')
            ax4.set_title('중간 단면도\n(Z = H/2)')
            ax4.set_xlabel('X')
            ax4.set_ylabel('Y')
            ax4.axis('equal')
            ax4.legend()
            plt.colorbar(scatter4, ax=ax4, label='응력 (MPa)')
        
        # 모든 축 범위 설정
        for ax in [ax1, ax2, ax3]:
            ax.set_xlim([-1.5, 1.5])
            ax.set_ylim([-1.5, 1.5])
            ax.set_zlim([0, 2.5])
        
        plt.tight_layout()
        
        # 프레임 저장
        frame_path = self.output_dir / f"advanced_plastic_cylinder_step_{step:03d}.png"
        plt.savefig(frame_path, dpi=200, bbox_inches='tight')
        plt.close()
        
        # 결과 데이터 저장
        result = {
            'step': step,
            'time': self.simulation_time,
            'applied_force': applied_force,
            'original_points': original_points,
            'deformed_points': deformed_points,
            'displacement': displacement,
            'stress_levels': stress_levels,
            'max_displacement': np.max(np.linalg.norm(displacement, axis=1)),
            'max_stress': np.max(stress_levels),
            'material': self.current_material
        }
        
        self.deformation_history.append(result)
        
        print(f"프레임 {step+1:03d}: F={applied_force:6.1f}N, "
              f"최대변위={result['max_displacement']:.4f}, "
              f"최대응력={result['max_stress']:.1f}MPa")
        
        return result
    
    def run_advanced_simulation(self, material_type='HDPE'):
        """고급 시뮬레이션 실행"""
        print("=== 고급 플라스틱 원통 시뮬레이션 시작 ===")
        
        # 재질 설정
        if material_type in self.plastic_types:
            self.current_material = material_type
            self.update_material_properties()
        
        print(f"원통 사양: 반지름 {self.cylinder_radius:.1f}, 높이 {self.cylinder_height:.1f}, 벽두께 {self.wall_thickness:.2f}")
        print(f"최대 하중: {self.max_force:.1f}N")
        print(f"하중 속도: {self.loading_rate:.1f}N/s")
        print(f"시뮬레이션 스텝: {self.simulation_steps}")
        
        self.deformation_history = []
        
        for step in range(self.simulation_steps + 1):
            # 하중 계산 (점진적 증가)
            self.current_force = (step / self.simulation_steps) * self.max_force
            self.simulation_time = step * self.dt
            
            # 프레임 생성
            result = self.create_advanced_frame(step, self.current_force)
            
            # 진행상황 출력
            if step % 20 == 0:
                print(f"진행률: {step}/{self.simulation_steps} ({step/self.simulation_steps*100:.1f}%)")
                print(f"현재 하중: {self.current_force:.1f}N, 시간: {self.simulation_time:.2f}s")
        
        print("=== 시뮬레이션 완료 ===")
        
        # 상세 분석
        self.analyze_advanced_results()
        
        return self.deformation_history
    
    def analyze_advanced_results(self):
        """고급 결과 분석"""
        print("\n=== 고급 시뮬레이션 결과 분석 ===")
        
        forces = [r['applied_force'] for r in self.deformation_history]
        max_displacements = [r['max_displacement'] for r in self.deformation_history]
        max_stresses = [r['max_stress'] for r in self.deformation_history]
        times = [r['time'] for r in self.deformation_history]
        
        # 상세 분석 그래프
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Force-Displacement 곡선
        axes[0,0].plot(max_displacements, forces, 'b-o', linewidth=2, markersize=3)
        axes[0,0].set_xlabel('최대 변위 (mm)')
        axes[0,0].set_ylabel('하중 (N)')
        axes[0,0].set_title('Force-Displacement 곡선')
        axes[0,0].grid(True, alpha=0.3)
        
        # 2. 응력-시간 곡선
        axes[0,1].plot(times, max_stresses, 'r-s', linewidth=2, markersize=3)
        axes[0,1].set_xlabel('시간 (s)')
        axes[0,1].set_ylabel('최대 응력 (MPa)')
        axes[0,1].set_title('응력 시간 이력')
        axes[0,1].grid(True, alpha=0.3)
        
        # 3. 강성 변화
        stiffness = np.array(forces[1:]) / np.array(max_displacements[1:])
        axes[0,2].plot(forces[1:], stiffness, 'g-^', linewidth=2, markersize=3)
        axes[0,2].set_xlabel('하중 (N)')
        axes[0,2].set_ylabel('강성 (N/mm)')
        axes[0,2].set_title('강성 변화')
        axes[0,2].grid(True, alpha=0.3)
        
        # 4. 에너지 흡수
        energy_absorbed = np.cumsum(np.array(forces[1:]) * np.diff(max_displacements))
        axes[1,0].plot(max_displacements[1:], energy_absorbed, 'purple', linewidth=2)
        axes[1,0].set_xlabel('변위 (mm)')
        axes[1,0].set_ylabel('흡수 에너지 (J)')
        axes[1,0].set_title('에너지 흡수 특성')
        axes[1,0].grid(True, alpha=0.3)
        
        # 5. 재료 효율성
        material_efficiency = np.array(max_stresses) / self.yield_strength
        axes[1,1].plot(forces, material_efficiency * 100, 'orange', linewidth=2)
        axes[1,1].axhline(y=100, color='red', linestyle='--', label='항복점')
        axes[1,1].set_xlabel('하중 (N)')
        axes[1,1].set_ylabel('항복 대비 응력 (%)')
        axes[1,1].set_title('재료 활용도')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        # 6. 변형 속도
        deformation_rate = np.diff(max_displacements) / np.diff(times)
        axes[1,2].plot(times[1:], deformation_rate, 'brown', linewidth=2)
        axes[1,2].set_xlabel('시간 (s)')
        axes[1,2].set_ylabel('변형 속도 (mm/s)')
        axes[1,2].set_title('변형 속도 변화')
        axes[1,2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 분석 결과 저장
        analysis_path = self.output_dir.parent / "visualization_results" / f"advanced_cylinder_analysis_{self.current_material}.png"
        plt.savefig(analysis_path, dpi=200, bbox_inches='tight')
        plt.close()
        
        # 통계 출력
        print(f"분석 결과 저장: {analysis_path}")
        print(f"재질: {self.current_material}")
        print(f"최종 하중: {forces[-1]:.1f}N")
        print(f"최대 변위: {max_displacements[-1]:.4f}mm")
        print(f"최대 응력: {max_stresses[-1]:.1f}MPa")
        print(f"항복 여부: {'YES' if max_stresses[-1] > self.yield_strength else 'NO'}")
        print(f"총 에너지 흡수: {energy_absorbed[-1]:.2f}J")
        print(f"평균 강성: {np.mean(stiffness):.1f}N/mm")

def main():
    """메인 실행 함수"""
    # 모델 경로
    model_path = "C:/Users/devmo/Downloads/defor - 복사본 (1)/defor - 복사본/10_model_checkpoints/checkpoints/best_model.pth"
    
    # 시뮬레이터 생성
    simulator = AdvancedPlasticCylinderSimulator(model_path)
    
    # 다양한 재질로 시뮬레이션 실행
    materials = ['HDPE', 'PVC', 'PP', 'ABS']
    
    print("다양한 플라스틱 재질 비교 시뮬레이션을 시작합니다.")
    
    for material in materials:
        print(f"\n{'='*50}")
        print(f"재질: {material}")
        print(f"{'='*50}")
        
        results = simulator.run_advanced_simulation(material)
        
        print(f"{material} 시뮬레이션 완료: {len(results)}개 프레임 생성")
    
    print(f"\n모든 시뮬레이션 완료!")
    print(f"결과 저장 위치: {simulator.output_dir}")

if __name__ == "__main__":
    main()