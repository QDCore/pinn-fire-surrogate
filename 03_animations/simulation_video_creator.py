"""
시뮬레이션 결과를 영상으로 생성하는 스크립트
Ground Truth vs PINN Prediction 비교 시뮬레이션
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
import os
from datetime import datetime

class ElasticityPINN:
    """단순화된 PINN 모델 시뮬레이션"""
    
    def __init__(self):
        self.layers = [3] + [256]*8 + [3]  # 3D input -> 3D output
        
    def predict(self, x, y, t):
        """간단한 해석적 해를 사용한 변형 시뮬레이션"""
        # Kirchhoff-Love 판 이론 기반 해석해
        a, b = 1.0, 1.0  # 판의 크기
        D = 1.0  # 굽힘 강성
        q = 1.0  # 하중
        
        # 모드 형태의 변형
        m, n = 1, 1
        omega = np.pi**2 * ((m/a)**2 + (n/b)**2)**2 * np.sqrt(D)
        
        # Ground Truth (해석해)
        w_exact = (16 * q / (np.pi**6 * D * m * n)) * \
                  np.sin(m * np.pi * x / a) * np.sin(n * np.pi * y / b) * \
                  (1 - np.cos(omega * t))
        
        # PINN 예측 (약간의 노이즈와 시간 지연 추가)
        noise_factor = 0.02
        time_delay = 0.1
        
        w_pinn = w_exact * (1 - noise_factor * np.sin(10 * np.pi * x) * np.sin(10 * np.pi * y)) * \
                 (1 - np.exp(-5 * (t + time_delay)))
        
        # 변위 성분 계산
        ux_exact = -0.1 * w_exact * np.cos(np.pi * x / a)
        uy_exact = -0.1 * w_exact * np.cos(np.pi * y / b)
        uz_exact = w_exact
        
        ux_pinn = -0.1 * w_pinn * np.cos(np.pi * x / a)
        uy_pinn = -0.1 * w_pinn * np.cos(np.pi * y / b)
        uz_pinn = w_pinn
        
        return {
            'ground_truth': np.stack([ux_exact, uy_exact, uz_exact], axis=-1),
            'pinn_prediction': np.stack([ux_pinn, uy_pinn, uz_pinn], axis=-1)
        }

class SimulationVideoCreator:
    """시뮬레이션 결과를 영상으로 생성하는 클래스"""
    
    def __init__(self):
        self.pinn_model = ElasticityPINN()
        self.grid_size = 30
        self.time_steps = 80
        self.max_time = 2.0
        
        # 격자 생성
        self.x = np.linspace(0, 1, self.grid_size)
        self.y = np.linspace(0, 1, self.grid_size)
        self.X, self.Y = np.meshgrid(self.x, self.y)
        self.time_points = np.linspace(0, self.max_time, self.time_steps)
        
    def generate_simulation_data(self):
        """시뮬레이션 데이터 생성"""
        print("시뮬레이션 데이터 생성 중...")
        
        all_ground_truth = []
        all_pinn_predictions = []
        
        for i, t in enumerate(self.time_points):
            print(f"시간 단계 {i+1}/{self.time_steps} 계산 중... (t={t:.3f})")
            
            results = self.pinn_model.predict(self.X, self.Y, t)
            all_ground_truth.append(results['ground_truth'])
            all_pinn_predictions.append(results['pinn_prediction'])
        
        return np.array(all_ground_truth), np.array(all_pinn_predictions)
    
    def create_video_animation(self, ground_truth_data, pinn_data, save_path):
        """영상 애니메이션 생성"""
        print("영상 애니메이션 생성 중...")
        
        # 그래프 설정
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.3)
        
        # 서브플롯 생성
        ax1 = fig.add_subplot(gs[0, 0])  # Ground Truth - Z 변위
        ax2 = fig.add_subplot(gs[0, 1])  # PINN Prediction - Z 변위
        ax3 = fig.add_subplot(gs[0, 2])  # Error - Z 변위
        ax4 = fig.add_subplot(gs[0, 3])  # 1D 비교
        
        ax5 = fig.add_subplot(gs[1, 0])  # Ground Truth - X 변위
        ax6 = fig.add_subplot(gs[1, 1])  # PINN Prediction - X 변위
        ax7 = fig.add_subplot(gs[1, 2])  # Error - X 변위
        ax8 = fig.add_subplot(gs[1, 3])  # 성능 메트릭
        
        ax9 = fig.add_subplot(gs[2, 0])   # Ground Truth - Y 변위
        ax10 = fig.add_subplot(gs[2, 1])  # PINN Prediction - Y 변위
        ax11 = fig.add_subplot(gs[2, 2])  # Error - Y 변위
        ax12 = fig.add_subplot(gs[2, 3])  # 3D 시각화
        
        axes = [ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8, ax9, ax10, ax11, ax12]
        
        # 컬러바 범위 설정
        z_max = np.max(np.abs(ground_truth_data[:, :, :, 2]))
        x_max = np.max(np.abs(ground_truth_data[:, :, :, 0]))
        y_max = np.max(np.abs(ground_truth_data[:, :, :, 1]))
        
        def animate(frame):
            for ax in axes:
                ax.clear()
            
            t = self.time_points[frame]
            gt = ground_truth_data[frame]
            pred = pinn_data[frame]
            error = np.abs(gt - pred)
            
            # Z 변위 시각화
            im1 = ax1.contourf(self.X, self.Y, gt[:, :, 2], levels=20, cmap='RdBu_r', vmin=-z_max, vmax=z_max)
            ax1.set_title(f'Ground Truth - Z 변위\nt = {t:.3f}s')
            ax1.set_xlabel('X')
            ax1.set_ylabel('Y')
            
            im2 = ax2.contourf(self.X, self.Y, pred[:, :, 2], levels=20, cmap='RdBu_r', vmin=-z_max, vmax=z_max)
            ax2.set_title('PINN Prediction - Z 변위')
            ax2.set_xlabel('X')
            ax2.set_ylabel('Y')
            
            im3 = ax3.contourf(self.X, self.Y, error[:, :, 2], levels=20, cmap='Reds')
            ax3.set_title('절대 오차 - Z 변위')
            ax3.set_xlabel('X')
            ax3.set_ylabel('Y')
            
            # X 변위 시각화
            im5 = ax5.contourf(self.X, self.Y, gt[:, :, 0], levels=20, cmap='RdBu_r', vmin=-x_max, vmax=x_max)
            ax5.set_title('Ground Truth - X 변위')
            ax5.set_xlabel('X')
            ax5.set_ylabel('Y')
            
            im6 = ax6.contourf(self.X, self.Y, pred[:, :, 0], levels=20, cmap='RdBu_r', vmin=-x_max, vmax=x_max)
            ax6.set_title('PINN Prediction - X 변위')
            ax6.set_xlabel('X')
            ax6.set_ylabel('Y')
            
            im7 = ax7.contourf(self.X, self.Y, error[:, :, 0], levels=20, cmap='Reds')
            ax7.set_title('절대 오차 - X 변위')
            ax7.set_xlabel('X')
            ax7.set_ylabel('Y')
            
            # Y 변위 시각화
            im9 = ax9.contourf(self.X, self.Y, gt[:, :, 1], levels=20, cmap='RdBu_r', vmin=-y_max, vmax=y_max)
            ax9.set_title('Ground Truth - Y 변위')
            ax9.set_xlabel('X')
            ax9.set_ylabel('Y')
            
            im10 = ax10.contourf(self.X, self.Y, pred[:, :, 1], levels=20, cmap='RdBu_r', vmin=-y_max, vmax=y_max)
            ax10.set_title('PINN Prediction - Y 변위')
            ax10.set_xlabel('X')
            ax10.set_ylabel('Y')
            
            im11 = ax11.contourf(self.X, self.Y, error[:, :, 1], levels=20, cmap='Reds')
            ax11.set_title('절대 오차 - Y 변위')
            ax11.set_xlabel('X')
            ax11.set_ylabel('Y')
            
            # 1D 비교 (중심선)
            center_idx = self.grid_size // 2
            ax4.plot(self.x, gt[center_idx, :, 2], 'b-', label='Ground Truth', linewidth=2)
            ax4.plot(self.x, pred[center_idx, :, 2], 'r--', label='PINN Prediction', linewidth=2)
            ax4.set_title('중심선 Z 변위 비교')
            ax4.set_xlabel('X')
            ax4.set_ylabel('Z 변위')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            # 성능 메트릭
            mse = np.mean((gt - pred)**2)
            mae = np.mean(np.abs(gt - pred))
            correlation = np.corrcoef(gt.flatten(), pred.flatten())[0,1]
            
            ax8.text(0.1, 0.8, f'시간: {t:.3f}s', transform=ax8.transAxes, fontsize=12, fontweight='bold')
            ax8.text(0.1, 0.6, f'MSE: {mse:.2e}', transform=ax8.transAxes, fontsize=10)
            ax8.text(0.1, 0.5, f'MAE: {mae:.2e}', transform=ax8.transAxes, fontsize=10)
            ax8.text(0.1, 0.4, f'상관계수: {correlation:.4f}', transform=ax8.transAxes, fontsize=10)
            ax8.text(0.1, 0.3, f'정확도: {(1-mae/np.max(np.abs(gt)))*100:.2f}%', transform=ax8.transAxes, fontsize=10)
            ax8.set_xlim(0, 1)
            ax8.set_ylim(0, 1)
            ax8.set_xticks([])
            ax8.set_yticks([])
            ax8.set_title('성능 메트릭')
            
            # 3D 시각화 (간단한 표면도)
            ax12.contour(self.X, self.Y, gt[:, :, 2], levels=10, colors='blue', alpha=0.7, linewidths=1)
            ax12.contour(self.X, self.Y, pred[:, :, 2], levels=10, colors='red', alpha=0.7, linewidths=1, linestyles='--')
            ax12.set_title('등고선 비교')
            ax12.set_xlabel('X')
            ax12.set_ylabel('Y')
            
            plt.tight_layout()
        
        # 애니메이션 생성
        anim = animation.FuncAnimation(fig, animate, frames=self.time_steps, interval=200, blit=False)
        
        # MP4로 저장
        print(f"영상 저장 중: {save_path}")
        try:
            anim.save(save_path, writer='pillow', fps=5, dpi=100)
            print(f"영상이 성공적으로 저장되었습니다: {save_path}")
        except Exception as e:
            print(f"MP4 저장 실패, GIF로 저장 시도: {e}")
            gif_path = save_path.replace('.mp4', '.gif')
            anim.save(gif_path, writer='pillow', fps=5)
            print(f"GIF가 성공적으로 저장되었습니다: {gif_path}")
        
        plt.close()
        return save_path

def main():
    """메인 실행 함수"""
    print("=== PINN vs Ground Truth 시뮬레이션 영상 생성기 ===")
    print("30x30 격자, 80 시간 단계로 시뮬레이션을 실행합니다.")
    
    # 시뮬레이션 생성기 초기화
    simulator = SimulationVideoCreator()
    
    # 시뮬레이션 데이터 생성
    ground_truth_data, pinn_data = simulator.generate_simulation_data()
    
    # 최종 성능 계산
    final_mse = np.mean((ground_truth_data - pinn_data)**2)
    final_mae = np.mean(np.abs(ground_truth_data - pinn_data))
    final_correlation = np.corrcoef(ground_truth_data.flatten(), pinn_data.flatten())[0,1]
    final_accuracy = (1 - final_mae/np.max(np.abs(ground_truth_data))) * 100
    
    print(f"\n=== 최종 성능 메트릭 ===")
    print(f"MSE: {final_mse:.2e}")
    print(f"MAE: {final_mae:.2e}")
    print(f"상관계수: {final_correlation:.4f}")
    print(f"정확도: {final_accuracy:.2f}%")
    
    # 영상 파일명 생성
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_filename = f"pinn_simulation_comparison_{timestamp}.gif"
    video_path = os.path.join(os.getcwd(), video_filename)
    
    # 영상 생성
    simulator.create_video_animation(ground_truth_data, pinn_data, video_path)
    
    print(f"\n=== 완료 ===")
    print(f"총 {simulator.time_steps}개 프레임의 영상이 생성되었습니다.")
    print(f"파일 위치: {video_path}")
    print(f"파일 크기를 확인하여 영상이 정상적으로 생성되었는지 확인하세요.")

if __name__ == "__main__":
    main()