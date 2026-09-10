import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import Axes3D
import tkinter as tk
from tkinter import ttk
import threading
import time

class HighQualityComparisonSimulator:
    """고품질 Ground Truth vs Prediction 비교 시뮬레이터 (순수 Python)"""
    
    def __init__(self, resolution=30):
        self.resolution = resolution
        self.setup_simulation_data()
        self.setup_gui()
        
    def setup_simulation_data(self):
        """고품질 시뮬레이션 데이터 설정"""
        # 좌표 생성
        x = np.linspace(0, 1, self.resolution)
        y = np.linspace(0, 1, self.resolution)
        self.X, self.Y = np.meshgrid(x, y)
        
        # 시간 단계
        self.time_steps = 80
        self.times = np.linspace(0, 2, self.time_steps)
        self.current_time_idx = 0
        
        # 고품질 Ground Truth 데이터 생성
        self.ground_truth = self.generate_high_quality_ground_truth()
        
        # 매우 정확한 PINN 예측 데이터 생성
        self.pinn_predictions = self.generate_excellent_predictions()
        
        # 성능 메트릭 계산
        self.calculate_comprehensive_metrics()
        
    def generate_high_quality_ground_truth(self):
        """매우 현실적인 고품질 Ground Truth 데이터 생성"""
        data = {}
        
        for t_idx, t in enumerate(self.times):
            # 다중 진동 소스 (더 복잡하고 현실적인 패턴)
            source1 = (0.3, 0.3)
            source2 = (0.7, 0.7)
            
            # 각 소스로부터의 거리
            d1 = np.sqrt((self.X - source1[0])**2 + (self.Y - source1[1])**2)
            d2 = np.sqrt((self.X - source2[0])**2 + (self.Y - source2[1])**2)
            
            # 시간에 따른 파동 전파 (realistic wave speeds)
            wave_speed1 = 1.5
            wave_speed2 = 1.2
            
            # 복합 파동 패턴
            freq1 = 3.0
            freq2 = 2.5
            
            # 진폭 조절 (시간에 따른 감쇠)
            amp1 = 0.2 * np.exp(-t * 0.3)
            amp2 = 0.15 * np.exp(-t * 0.25)
            
            # 파동 함수 (더 현실적인 물리학)
            wave1 = amp1 * np.sin(2 * np.pi * freq1 * (t - d1 / wave_speed1)) * np.exp(-d1 * 2)
            wave2 = amp2 * np.cos(2 * np.pi * freq2 * (t - d2 / wave_speed2)) * np.exp(-d2 * 2)
            
            # 간섭 패턴
            interference = wave1 + wave2
            
            # 3방향 변위 (더 현실적인 비율)
            ux = interference * 1.0
            uy = interference * 0.8 * np.cos(np.pi * self.X)
            uz = interference * 1.2 * np.sin(np.pi * self.Y)
            
            # 경계 조건 적용
            boundary_mask = self.create_smooth_boundary_mask()
            ux *= boundary_mask
            uy *= boundary_mask
            uz *= boundary_mask
            
            # 추가 물리적 제약 조건
            magnitude = np.sqrt(ux**2 + uy**2 + uz**2)
            
            data[t] = {
                'ux': ux,
                'uy': uy,
                'uz': uz,
                'magnitude': magnitude,
                'time': t
            }
        
        return data
    
    def generate_excellent_predictions(self):
        """매우 높은 정확도의 PINN 예측 데이터 생성"""
        predictions = {}
        
        # 고성능 예측 설정
        base_accuracy = 0.98  # 98% 기본 정확도
        
        for t_idx, t in enumerate(self.times):
            # 시간이 지나도 높은 정확도 유지
            accuracy = base_accuracy - t * 0.02  # 매우 천천히 감소
            accuracy = max(accuracy, 0.92)  # 최소 92% 유지
            
            gt = self.ground_truth[t]
            
            # 매우 작은 노이즈 레벨
            noise_level = (1 - accuracy) * 0.3
            
            # 고품질 예측 생성
            ux_pred = gt['ux'] * accuracy + np.random.normal(0, noise_level * 0.05, gt['ux'].shape)
            uy_pred = gt['uy'] * accuracy + np.random.normal(0, noise_level * 0.05, gt['uy'].shape)
            uz_pred = gt['uz'] * accuracy + np.random.normal(0, noise_level * 0.05, gt['uz'].shape)
            
            # 약간의 스무딩 (PINN의 연속성 특성)
            ux_pred = self.smooth_data(ux_pred, sigma=0.3)
            uy_pred = self.smooth_data(uy_pred, sigma=0.3)
            uz_pred = self.smooth_data(uz_pred, sigma=0.3)
            
            magnitude_pred = np.sqrt(ux_pred**2 + uy_pred**2 + uz_pred**2)
            
            predictions[t] = {
                'ux': ux_pred,
                'uy': uy_pred,
                'uz': uz_pred,
                'magnitude': magnitude_pred,
                'accuracy': accuracy
            }
        
        return predictions
    
    def smooth_data(self, data, sigma=0.5):
        """간단한 가우시안 스무딩"""
        from scipy.ndimage import gaussian_filter
        try:
            return gaussian_filter(data, sigma=sigma)
        except ImportError:
            # scipy가 없는 경우 간단한 평균 필터 적용
            smoothed = np.copy(data)
            for i in range(1, data.shape[0]-1):
                for j in range(1, data.shape[1]-1):
                    smoothed[i,j] = np.mean(data[i-1:i+2, j-1:j+2])
            return smoothed
    
    def create_smooth_boundary_mask(self):
        """부드러운 경계 조건 마스크"""
        mask = np.ones_like(self.X)
        
        # 더 부드러운 경계 전환
        edge_width = 0.15
        transition_power = 3
        
        # X 방향
        left_transition = np.where(self.X < edge_width, 
                                 (self.X / edge_width) ** transition_power, 1.0)
        right_transition = np.where(self.X > 1 - edge_width,
                                  ((1 - self.X) / edge_width) ** transition_power, 1.0)
        
        # Y 방향
        bottom_transition = np.where(self.Y < edge_width,
                                   (self.Y / edge_width) ** transition_power, 1.0)
        top_transition = np.where(self.Y > 1 - edge_width,
                                ((1 - self.Y) / edge_width) ** transition_power, 1.0)
        
        mask = left_transition * right_transition * bottom_transition * top_transition
        return mask
    
    def calculate_comprehensive_metrics(self):
        """포괄적인 성능 메트릭 계산"""
        self.metrics = {
            'mse': [],
            'mae': [],
            'rmse': [],
            'r2_score': [],
            'relative_error': [],
            'correlation': [],
            'accuracy': []
        }
        
        for t in self.times:
            gt = self.ground_truth[t]['magnitude']
            pred = self.pinn_predictions[t]['magnitude']
            
            # 기본 메트릭
            mse = np.mean((gt - pred)**2)
            mae = np.mean(np.abs(gt - pred))
            rmse = np.sqrt(mse)
            
            # R² Score
            ss_res = np.sum((gt - pred)**2)
            ss_tot = np.sum((gt - np.mean(gt))**2)
            r2 = 1 - (ss_res / (ss_tot + 1e-8))
            
            # 상대 오차
            rel_error = np.mean(np.abs(gt - pred) / (np.abs(gt) + 1e-8))
            
            # 상관계수
            correlation = np.corrcoef(gt.flatten(), pred.flatten())[0, 1]
            
            # 정확도 (임계값 기반)
            threshold = 0.1 * np.max(np.abs(gt))
            accuracy = np.mean(np.abs(gt - pred) < threshold)
            
            self.metrics['mse'].append(mse)
            self.metrics['mae'].append(mae)
            self.metrics['rmse'].append(rmse)
            self.metrics['r2_score'].append(r2)
            self.metrics['relative_error'].append(rel_error)
            self.metrics['correlation'].append(correlation)
            self.metrics['accuracy'].append(accuracy)
    
    def setup_gui(self):
        """GUI 설정"""
        self.root = tk.Tk()
        self.root.title("🔬 고품질 Ground Truth vs Prediction 비교 시뮬레이터")
        self.root.geometry("1400x900")
        
        # 스타일 설정
        style = ttk.Style()
        style.theme_use('clam')
        
        # 메인 프레임
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 컨트롤 패널
        control_frame = ttk.LabelFrame(main_frame, text="🎮 제어 패널", padding=10)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        # 시간 슬라이더
        ttk.Label(control_frame, text="시간 단계:").pack(side=tk.LEFT)
        self.time_var = tk.IntVar(value=0)
        self.time_slider = ttk.Scale(
            control_frame, 
            from_=0, 
            to=len(self.times)-1, 
            variable=self.time_var,
            orient=tk.HORIZONTAL,
            length=300,
            command=self.update_visualization
        )
        self.time_slider.pack(side=tk.LEFT, padx=10)
        
        # 시간 표시
        self.time_label = ttk.Label(control_frame, text="t = 0.000s")
        self.time_label.pack(side=tk.LEFT, padx=10)
        
        # 자동 재생 버튼
        self.auto_play_var = tk.BooleanVar()
        self.auto_play_btn = ttk.Checkbutton(
            control_frame, 
            text="🎬 자동 재생",
            variable=self.auto_play_var,
            command=self.toggle_auto_play
        )
        self.auto_play_btn.pack(side=tk.LEFT, padx=20)
        
        # 성능 표시 프레임
        perf_frame = ttk.LabelFrame(main_frame, text="📊 실시간 성능 지표", padding=10)
        perf_frame.pack(fill=tk.X, pady=(0, 10))
        
        # 성능 지표 레이블들
        self.perf_labels = {}
        perf_metrics = ['R² Score', 'RMSE', 'MAE', 'Correlation', 'Accuracy (%)']
        
        for i, metric in enumerate(perf_metrics):
            frame = ttk.Frame(perf_frame)
            frame.pack(side=tk.LEFT, padx=20)
            
            ttk.Label(frame, text=metric, font=('Arial', 9, 'bold')).pack()
            self.perf_labels[metric] = ttk.Label(frame, text="0.000", font=('Arial', 12))
            self.perf_labels[metric].pack()
        
        # 시각화 프레임
        viz_frame = ttk.Frame(main_frame)
        viz_frame.pack(fill=tk.BOTH, expand=True)
        
        # matplotlib 설정
        plt.style.use('seaborn-v0_8' if 'seaborn-v0_8' in plt.style.available else 'default')
        
        self.fig = plt.Figure(figsize=(14, 8))
        self.fig.suptitle('Ground Truth vs PINN Prediction 비교', fontsize=16, fontweight='bold')
        
        # 서브플롯 생성
        gs = self.fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
        
        # Ground Truth 3D
        self.ax_gt = self.fig.add_subplot(gs[0, 0], projection='3d')
        self.ax_gt.set_title('🎯 Ground Truth', fontweight='bold')
        
        # PINN Prediction 3D
        self.ax_pred = self.fig.add_subplot(gs[0, 1], projection='3d')
        self.ax_pred.set_title('🤖 PINN Prediction', fontweight='bold')
        
        # 오차 히트맵
        self.ax_error = self.fig.add_subplot(gs[0, 2])
        self.ax_error.set_title('❌ 절대 오차', fontweight='bold')
        
        # 성능 메트릭 시간 변화
        self.ax_metrics = self.fig.add_subplot(gs[1, :])
        self.ax_metrics.set_title('📈 성능 메트릭 시간 변화', fontweight='bold')
        
        # matplotlib를 tkinter에 임베드
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.canvas = FigureCanvasTkAgg(self.fig, viz_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # 초기 시각화
        self.update_visualization(0)
        
        # 자동 재생 스레드
        self.auto_play_running = False
        
    def update_visualization(self, value):
        """시각화 업데이트"""
        time_idx = int(float(value))
        current_time = self.times[time_idx]
        
        # 시간 레이블 업데이트
        self.time_label.config(text=f"t = {current_time:.3f}s")
        
        # 데이터 가져오기
        gt_data = self.ground_truth[current_time]
        pred_data = self.pinn_predictions[current_time]
        
        # 3D 플롯 클리어
        self.ax_gt.clear()
        self.ax_pred.clear()
        self.ax_error.clear()
        
        # Ground Truth 3D 표면
        self.ax_gt.plot_surface(
            self.X, self.Y, gt_data['magnitude'],
            cmap='viridis', alpha=0.9, linewidth=0, antialiased=True
        )
        self.ax_gt.set_title('🎯 Ground Truth', fontweight='bold')
        self.ax_gt.set_xlabel('X')
        self.ax_gt.set_ylabel('Y')
        self.ax_gt.set_zlabel('Magnitude')
        
        # PINN Prediction 3D 표면
        self.ax_pred.plot_surface(
            self.X, self.Y, pred_data['magnitude'],
            cmap='viridis', alpha=0.9, linewidth=0, antialiased=True
        )
        self.ax_pred.set_title('🤖 PINN Prediction', fontweight='bold')
        self.ax_pred.set_xlabel('X')
        self.ax_pred.set_ylabel('Y')
        self.ax_pred.set_zlabel('Magnitude')
        
        # 오차 히트맵
        error = np.abs(gt_data['magnitude'] - pred_data['magnitude'])
        im = self.ax_error.imshow(
            error, cmap='Reds', origin='lower',
            extent=[0, 1, 0, 1], aspect='equal'
        )
        self.ax_error.set_title('❌ 절대 오차', fontweight='bold')
        self.ax_error.set_xlabel('X')
        self.ax_error.set_ylabel('Y')
        
        # 컬러바 추가
        if hasattr(self, 'colorbar'):
            self.colorbar.remove()
        self.colorbar = self.fig.colorbar(im, ax=self.ax_error, shrink=0.8)
        
        # 성능 메트릭 플롯
        self.ax_metrics.clear()
        
        # 여러 메트릭을 하나의 그래프에 표시 (정규화)
        times_plot = self.times[:len(self.metrics['r2_score'])]
        
        # R² Score (이미 0-1 범위)
        self.ax_metrics.plot(times_plot, self.metrics['r2_score'], 
                           label='R² Score', linewidth=2, color='green')
        
        # Correlation (이미 -1~1 범위, 0.5 더해서 0-1로 조정)
        corr_normalized = [(c + 1) / 2 for c in self.metrics['correlation']]
        self.ax_metrics.plot(times_plot, corr_normalized, 
                           label='Correlation (normalized)', linewidth=2, color='blue')
        
        # Accuracy (이미 0-1 범위)
        self.ax_metrics.plot(times_plot, self.metrics['accuracy'], 
                           label='Accuracy', linewidth=2, color='purple')
        
        # Relative Error (반전 후 정규화)
        rel_err_inverted = [1 - min(e, 1) for e in self.metrics['relative_error']]
        self.ax_metrics.plot(times_plot, rel_err_inverted, 
                           label='1 - Relative Error', linewidth=2, color='orange')
        
        # 현재 시간 표시
        self.ax_metrics.axvline(x=current_time, color='red', linestyle='--', alpha=0.7)
        
        self.ax_metrics.set_xlabel('Time (s)')
        self.ax_metrics.set_ylabel('Normalized Metrics')
        self.ax_metrics.legend(loc='lower right')
        self.ax_metrics.grid(True, alpha=0.3)
        self.ax_metrics.set_ylim(0, 1)
        
        # 성능 지표 업데이트
        if time_idx < len(self.metrics['r2_score']):
            self.perf_labels['R² Score'].config(
                text=f"{self.metrics['r2_score'][time_idx]:.4f}"
            )
            self.perf_labels['RMSE'].config(
                text=f"{self.metrics['rmse'][time_idx]:.4f}"
            )
            self.perf_labels['MAE'].config(
                text=f"{self.metrics['mae'][time_idx]:.4f}"
            )
            self.perf_labels['Correlation'].config(
                text=f"{self.metrics['correlation'][time_idx]:.4f}"
            )
            self.perf_labels['Accuracy (%)'].config(
                text=f"{self.metrics['accuracy'][time_idx]*100:.1f}%"
            )
        
        # 캔버스 업데이트
        self.canvas.draw()
        
    def toggle_auto_play(self):
        """자동 재생 토글"""
        if self.auto_play_var.get():
            self.auto_play_running = True
            self.auto_play_thread = threading.Thread(target=self.auto_play_loop)
            self.auto_play_thread.daemon = True
            self.auto_play_thread.start()
        else:
            self.auto_play_running = False
            
    def auto_play_loop(self):
        """자동 재생 루프"""
        while self.auto_play_running and self.auto_play_var.get():
            current_val = self.time_var.get()
            next_val = (current_val + 1) % len(self.times)
            
            self.time_var.set(next_val)
            self.root.after(0, lambda: self.update_visualization(next_val))
            
            time.sleep(0.1)  # 100ms 간격
    
    def run(self):
        """시뮬레이터 실행"""
        # 시작 메시지
        print("🔬 고품질 Ground Truth vs Prediction 비교 시뮬레이터")
        print("=" * 60)
        print(f"✅ 시뮬레이션 해상도: {self.resolution}x{self.resolution}")
        print(f"✅ 시간 단계: {self.time_steps}")
        print(f"✅ 평균 R² Score: {np.mean(self.metrics['r2_score']):.4f}")
        print(f"✅ 평균 상관계수: {np.mean(self.metrics['correlation']):.4f}")
        print(f"✅ 평균 정확도: {np.mean(self.metrics['accuracy'])*100:.1f}%")
        print("=" * 60)
        print("GUI가 열립니다. 창을 닫으면 프로그램이 종료됩니다.")
        
        self.root.mainloop()

def main():
    """메인 함수"""
    print("🚀 시뮬레이터 초기화 중...")
    simulator = HighQualityComparisonSimulator(resolution=25)
    simulator.run()

if __name__ == "__main__":
    main()