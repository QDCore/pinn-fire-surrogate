import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
import torch.nn as nn
import time
from pathlib import Path
import json
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap
import imageio
from PIL import Image
import io
import base64
from datetime import datetime

# OpenCV import를 조건부로 처리
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    st.warning("⚠️ OpenCV가 설치되지 않아 MP4 생성 기능이 제한됩니다. GIF 생성은 정상 작동합니다.")

# 페이지 설정
st.set_page_config(
    page_title="🎬 Ground Truth vs PINN 영상 생성기",
    page_icon="🎬",
    layout="wide"
)

class ElasticityPINN(nn.Module):
    """학습된 PINN 모델 클래스"""
    def __init__(self, input_dim=3, hidden_dim=256, num_layers=8):
        super(ElasticityPINN, self).__init__()
        
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        
        for _ in range(num_layers - 1):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
            
        self.layers.append(nn.Linear(hidden_dim, input_dim))
        self.activation = nn.Tanh()
        
        # 물리 상수
        self.E = nn.Parameter(torch.tensor([1000.0], requires_grad=True))
        self.nu = nn.Parameter(torch.tensor([0.3], requires_grad=True))
        
    def forward(self, x):
        for i, layer in enumerate(self.layers[:-1]):
            x = self.activation(layer(x))
        return self.layers[-1](x)

class VideoExportSimulator:
    """Ground Truth vs PINN 비교 영상 생성기"""
    
    def __init__(self, resolution=18):
        self.resolution = resolution
        self.pinn_model = None
        self.nodes = None
        self.cells = None
        
        self.load_models_and_data()
        self.initialize_mesh()
    
    def load_models_and_data(self):
        """PINN 모델과 Ground Truth 데이터 로드"""
        try:
            checkpoint_path = "C:/Users/devmo/Downloads/defor - 복사본 (1)/defor - 복사본/checkpoints/pinn_model_checkpoint_epoch_16.pt"
            if Path(checkpoint_path).exists():
                self.pinn_model = ElasticityPINN(hidden_dim=256)
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                
                if 'model_state_dict' in checkpoint:
                    self.pinn_model.load_state_dict(checkpoint['model_state_dict'])
                    epoch = checkpoint.get('epoch', 'Unknown')
                    loss = checkpoint.get('loss', 'Unknown')
                    st.success(f"✅ PINN 모델 로드 성공! (에포크: {epoch}, 손실: {loss:.6f})")
                else:
                    self.pinn_model.load_state_dict(checkpoint)
                    st.success("✅ PINN 모델 로드 성공! (기본 형식)")
                
                self.pinn_model.eval()
            else:
                st.warning("⚠️ PINN 모델을 찾을 수 없습니다.")
        except Exception as e:
            st.error(f"PINN 모델 로드 실패: {e}")
    
    def initialize_mesh(self):
        """메시 초기화"""
        nx, ny = self.resolution, self.resolution
        
        # 노드 생성
        x = np.linspace(-1, 1, nx)
        y = np.linspace(-1, 1, ny)
        X, Y = np.meshgrid(x, y)
        
        self.nodes = np.zeros((nx * ny, 3))
        self.nodes[:, 0] = X.flatten()
        self.nodes[:, 1] = Y.flatten()
        self.nodes[:, 2] = 0.0
        
        # 삼각형 셀 생성
        cells = []
        for i in range(nx - 1):
            for j in range(ny - 1):
                bl = i * ny + j
                br = i * ny + (j + 1)
                tl = (i + 1) * ny + j
                tr = (i + 1) * ny + (j + 1)
                
                cells.append([bl, br, tl])
                cells.append([br, tr, tl])
        
        self.cells = np.array(cells)
    
    def generate_ground_truth(self, time_progress, force_params):
        """Ground Truth 데이터 생성"""
        force_magnitude = force_params['magnitude']
        force_position = force_params['position']
        
        force_centers = {
            "중앙": (0.0, 0.0),
            "모서리": (0.7, 0.7),
            "가장자리": (0.0, 0.8),
            "좌하": (-0.5, -0.5),
            "우상": (0.5, 0.5)
        }
        fx, fy = force_centers.get(force_position, (0.0, 0.0))
        
        positions_gt = self.nodes.copy()
        E_real = 70e9
        nu_real = 0.33
        thickness = 0.001
        
        for i, (x, y, z) in enumerate(self.nodes):
            if abs(x) > 0.95 or abs(y) > 0.95:
                positions_gt[i, 2] = 0.0
                continue
            
            distance = np.sqrt((x - fx)**2 + (y - fy)**2)
            a = 1.0
            D = E_real * thickness**3 / (12 * (1 - nu_real**2))
            time_factor = 1 - np.exp(-5 * time_progress)
            
            if distance < 0.1:
                deflection = -force_magnitude * time_factor / (16 * np.pi * D) * \
                           (a**2 * np.log(distance + 0.01) + distance**2 / 4)
            else:
                deflection = -force_magnitude * time_factor * a**2 / (8 * np.pi * D) * \
                           np.log(distance / a + 1e-6)
            
            positions_gt[i, 2] = np.clip(deflection * 1e10, -0.5, 0.5)
        
        return positions_gt
    
    def generate_pinn_prediction(self, time_progress, force_params):
        """PINN 모델 예측"""
        if not self.pinn_model:
            return self.generate_approximate_prediction(time_progress, force_params)
        
        try:
            input_data = []
            for node in self.nodes:
                x, y, z = node
                input_data.append([x, y, time_progress])
            
            input_tensor = torch.tensor(input_data, dtype=torch.float32)
            
            with torch.no_grad():
                predictions = self.pinn_model(input_tensor)
                displacements = predictions.numpy()
            
            positions_pred = self.nodes.copy()
            scale_factor = force_params['magnitude'] * 0.01
            
            for i, (dx, dy, dz) in enumerate(displacements):
                x, y, _ = self.nodes[i]
                
                if abs(x) > 0.95 or abs(y) > 0.95:
                    positions_pred[i, 2] = 0.0
                else:
                    positions_pred[i, 2] = dz * scale_factor
                    positions_pred[i, 2] = np.clip(positions_pred[i, 2], -0.5, 0.5)
            
            return positions_pred
            
        except Exception as e:
            st.error(f"PINN 예측 중 오류: {e}")
            return self.generate_approximate_prediction(time_progress, force_params)
    
    def generate_approximate_prediction(self, time_progress, force_params):
        """PINN 모델이 없을 경우 근사 예측"""
        force_magnitude = force_params['magnitude']
        force_position = force_params['position']
        
        force_centers = {
            "중앙": (0.0, 0.0),
            "모서리": (0.7, 0.7),
            "가장자리": (0.0, 0.8),
            "좌하": (-0.5, -0.5),
            "우상": (0.5, 0.5)
        }
        fx, fy = force_centers.get(force_position, (0.0, 0.0))
        
        positions_approx = self.nodes.copy()
        
        for i, (x, y, z) in enumerate(self.nodes):
            if abs(x) > 0.95 or abs(y) > 0.95:
                positions_approx[i, 2] = 0.0
                continue
            
            distance = np.sqrt((x - fx)**2 + (y - fy)**2)
            influence = np.exp(-(distance**2) / (2 * 0.3**2))
            time_factor = 1 - np.exp(-3 * time_progress)
            amplitude = force_magnitude * 0.005 * time_factor
            noise = 0.1 * np.sin(10 * distance) * np.cos(8 * time_progress)
            
            positions_approx[i, 2] = -(amplitude * influence * (1 + noise))
        
        return positions_approx
    
    def create_matplotlib_frame(self, gt_positions, pred_positions, step, total_steps, force_params):
        """Matplotlib을 사용한 프레임 생성"""
        nx, ny = self.resolution, self.resolution
        
        # 데이터 준비
        X_gt = gt_positions[:, 0].reshape(nx, ny)
        Y_gt = gt_positions[:, 1].reshape(nx, ny)
        Z_gt = gt_positions[:, 2].reshape(nx, ny)
        
        X_pred = pred_positions[:, 0].reshape(nx, ny)
        Y_pred = pred_positions[:, 1].reshape(nx, ny)
        Z_pred = pred_positions[:, 2].reshape(nx, ny)
        
        # 그림 생성
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), subplot_kw={'projection': '3d'})
        
        # 공통 z 범위 설정
        z_min = min(Z_gt.min(), Z_pred.min())
        z_max = max(Z_gt.max(), Z_pred.max())
        
        # Ground Truth 플롯
        surf1 = ax1.plot_surface(X_gt, Y_gt, Z_gt, cmap='Blues', alpha=0.9, 
                                linewidth=0, antialiased=True)
        ax1.set_title(f'🎯 Ground Truth (Step {step+1}/{total_steps})', fontsize=14, fontweight='bold')
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_zlim(z_min-0.1, z_max+0.1)
        ax1.view_init(elev=30, azim=45)
        
        # PINN Prediction 플롯
        surf2 = ax2.plot_surface(X_pred, Y_pred, Z_pred, cmap='Reds', alpha=0.9,
                                linewidth=0, antialiased=True)
        ax2.set_title(f'🤖 PINN Prediction (Step {step+1}/{total_steps})', fontsize=14, fontweight='bold')
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_zlabel('Z (m)')
        ax2.set_zlim(z_min-0.1, z_max+0.1)
        ax2.view_init(elev=30, azim=45)
        
        # 전체 제목
        fig.suptitle(f'Ground Truth vs PINN Prediction Comparison\n'
                    f'Force: {force_params["magnitude"]}N at {force_params["position"]}', 
                    fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        
        # 이미지로 변환
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img = Image.open(buf)
        plt.close(fig)
        
        return np.array(img)
    
    def generate_gif_animation(self, force_params, total_steps=100, duration_per_frame=0.1):
        """GIF 애니메이션 생성"""
        frames = []
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for step in range(total_steps):
            time_progress = step / (total_steps - 1) if total_steps > 1 else 1.0
            
            # 데이터 생성
            gt_positions = self.generate_ground_truth(time_progress, force_params)
            pred_positions = self.generate_pinn_prediction(time_progress, force_params)
            
            # 프레임 생성
            frame = self.create_matplotlib_frame(gt_positions, pred_positions, step, total_steps, force_params)
            frames.append(frame)
            
            # 진행률 업데이트
            progress = (step + 1) / total_steps
            progress_bar.progress(progress)
            status_text.text(f'프레임 생성 중: {step+1}/{total_steps} ({progress*100:.1f}%)')
        
        # GIF 저장
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        gif_filename = f"gt_vs_pinn_comparison_{timestamp}.gif"
        
        imageio.mimsave(gif_filename, frames, duration=duration_per_frame, loop=0)
        
        progress_bar.progress(1.0)
        status_text.text(f'✅ GIF 생성 완료: {gif_filename}')
        
        return gif_filename, frames
    
    def generate_mp4_animation(self, force_params, total_steps=100, fps=10):
        """MP4 애니메이션 생성 (OpenCV 필요)"""
        if not CV2_AVAILABLE:
            st.error("❌ MP4 생성을 위해 OpenCV가 필요합니다. GIF 형식을 사용해주세요.")
            return None
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        mp4_filename = f"gt_vs_pinn_comparison_{timestamp}.mp4"
        
        # 비디오 라이터 설정
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = None
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for step in range(total_steps):
            time_progress = step / (total_steps - 1) if total_steps > 1 else 1.0
            
            # 데이터 생성
            gt_positions = self.generate_ground_truth(time_progress, force_params)
            pred_positions = self.generate_pinn_prediction(time_progress, force_params)
            
            # 프레임 생성
            frame = self.create_matplotlib_frame(gt_positions, pred_positions, step, total_steps, force_params)
            
            # 비디오 라이터 초기화 (첫 번째 프레임에서)
            if out is None:
                height, width, _ = frame.shape
                out = cv2.VideoWriter(mp4_filename, fourcc, fps, (width, height))
            
            # BGR로 변환 (OpenCV 요구사항)
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)
            
            # 진행률 업데이트
            progress = (step + 1) / total_steps
            progress_bar.progress(progress)
            status_text.text(f'비디오 생성 중: {step+1}/{total_steps} ({progress*100:.1f}%)')
        
        if out:
            out.release()
        
        progress_bar.progress(1.0)
        status_text.text(f'✅ MP4 생성 완료: {mp4_filename}')
        
        return mp4_filename

def main():
    st.title("🎬 Ground Truth vs PINN 영상 생성기")
    st.markdown("**실제 물리 데이터와 PINN 예측 결과를 GIF/MP4 영상으로 내보내기**")
    
    # 세션 상태 초기화
    if 'video_simulator' not in st.session_state:
        st.session_state.video_simulator = VideoExportSimulator()
    
    simulator = st.session_state.video_simulator
    
    # 사이드바 설정
    st.sidebar.header("🎬 영상 생성 설정")
    
    # 시뮬레이션 파라미터
    st.sidebar.subheader("⚙️ 물리 파라미터")
    force_magnitude = st.sidebar.slider("힘의 크기 (N)", 100.0, 1000.0, 400.0)
    force_position = st.sidebar.selectbox(
        "힘 적용 위치",
        ["중앙", "모서리", "가장자리", "좌하", "우상"]
    )
    
    # 영상 설정
    st.sidebar.subheader("🎥 영상 설정")
    if CV2_AVAILABLE:
        video_format = st.sidebar.selectbox("영상 형식", ["GIF", "MP4"])
    else:
        video_format = st.sidebar.selectbox("영상 형식", ["GIF"], help="MP4 생성을 위해서는 OpenCV 설치가 필요합니다.")
        st.sidebar.info("💡 MP4 생성을 위해 `pip install opencv-python` 명령으로 OpenCV를 설치해주세요.")
    total_steps = st.sidebar.slider("총 프레임 수", 50, 200, 100)
    
    if video_format == "GIF":
        duration_per_frame = st.sidebar.slider("프레임당 지속시간 (초)", 0.05, 0.3, 0.1)
    else:  # MP4
        fps = st.sidebar.slider("FPS (초당 프레임)", 5, 30, 10)
    
    # 메인 컨트롤
    st.subheader("🎯 영상 생성")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🎬 영상 생성 시작", type="primary"):
            force_params = {
                'magnitude': force_magnitude,
                'position': force_position
            }
            
            if video_format == "GIF":
                st.info("🎨 GIF 애니메이션을 생성하고 있습니다...")
                gif_filename, frames = simulator.generate_gif_animation(
                    force_params, total_steps, duration_per_frame
                )
                
                # GIF 파일 다운로드 링크
                with open(gif_filename, "rb") as f:
                    gif_bytes = f.read()
                
                st.success(f"✅ GIF 생성 완료! 파일 크기: {len(gif_bytes)/1024/1024:.2f} MB")
                st.download_button(
                    label="📥 GIF 다운로드",
                    data=gif_bytes,
                    file_name=gif_filename,
                    mime="image/gif"
                )
                
                # 미리보기
                st.subheader("🎞️ GIF 미리보기")
                st.image(gif_filename)
                
            else:  # MP4
                if not CV2_AVAILABLE:
                    st.error("❌ MP4 생성을 위해 OpenCV가 필요합니다.")
                    st.info("💡 해결 방법: `pip install opencv-python` 명령으로 OpenCV를 설치하거나 GIF 형식을 사용해주세요.")
                else:
                    st.info("🎥 MP4 비디오를 생성하고 있습니다...")
                    mp4_filename = simulator.generate_mp4_animation(
                        force_params, total_steps, fps
                    )
                    
                    # MP4 파일 정보
                    if mp4_filename and Path(mp4_filename).exists():
                        file_size = Path(mp4_filename).stat().st_size
                        st.success(f"✅ MP4 생성 완료! 파일 크기: {file_size/1024/1024:.2f} MB")
                        
                        # MP4 파일 다운로드 링크
                        with open(mp4_filename, "rb") as f:
                            mp4_bytes = f.read()
                        
                        st.download_button(
                            label="📥 MP4 다운로드",
                            data=mp4_bytes,
                            file_name=mp4_filename,
                            mime="video/mp4"
                        )
                        
                        # 비디오 플레이어
                        st.subheader("🎥 MP4 미리보기")
                        st.video(mp4_filename)
    
    with col2:
        if st.button("📊 단일 프레임 미리보기"):
            force_params = {
                'magnitude': force_magnitude,
                'position': force_position
            }
            
            # 중간 시점 프레임 생성
            time_progress = 0.7
            gt_positions = simulator.generate_ground_truth(time_progress, force_params)
            pred_positions = simulator.generate_pinn_prediction(time_progress, force_params)
            
            frame = simulator.create_matplotlib_frame(
                gt_positions, pred_positions, 70, 100, force_params
            )
            
            st.subheader("🖼️ 프레임 미리보기")
            st.image(frame, caption="Ground Truth vs PINN 비교 (70% 진행)")
    
    # 정보 패널
    st.subheader("ℹ️ 영상 생성 정보")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("""
        **🎨 GIF 형식**
        - 웹에서 바로 재생 가능
        - 무한 반복 재생
        - 상대적으로 큰 파일 크기
        - 호환성 우수
        """)
    
    with col2:
        if CV2_AVAILABLE:
            st.info("""
            **🎥 MP4 형식**
            - 고품질 비디오
            - 압축률 우수
            - 대부분 플레이어 지원
            - 작은 파일 크기
            """)
        else:
            st.warning("""
            **🎥 MP4 형식 (사용불가)**
            - OpenCV 설치 필요
            - `pip install opencv-python`
            - 설치 후 앱 재시작
            - 현재는 GIF만 사용 가능
            """)
    
    with col3:
        st.info("""
        **⚙️ 추천 설정**
        - 프레임 수: 100-150개
        - GIF: 0.1초/프레임
        - MP4: 10-15 FPS
        - 고품질: MP4 선택
        """)
    
    # 현재 설정 요약
    st.subheader("📋 현재 설정 요약")
    
    settings_col1, settings_col2 = st.columns(2)
    
    with settings_col1:
        st.write("**물리 파라미터:**")
        st.write(f"- 힘의 크기: {force_magnitude} N")
        st.write(f"- 힘 적용 위치: {force_position}")
        st.write(f"- 메시 해상도: {simulator.resolution}×{simulator.resolution}")
    
    with settings_col2:
        st.write("**영상 설정:**")
        st.write(f"- 형식: {video_format}")
        st.write(f"- 총 프레임: {total_steps}개")
        if video_format == "GIF":
            st.write(f"- 프레임 지속시간: {duration_per_frame}초")
            st.write(f"- 예상 총 시간: {total_steps * duration_per_frame:.1f}초")
        else:
            st.write(f"- FPS: {fps}")
            st.write(f"- 예상 총 시간: {total_steps / fps:.1f}초")

if __name__ == "__main__":
    main()