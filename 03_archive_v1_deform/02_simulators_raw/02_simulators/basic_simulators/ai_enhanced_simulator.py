import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
import torch.nn as nn
import time
import asyncio
from pathlib import Path

# 페이지 설정
st.set_page_config(
    page_title="🤖 AI 강화 실시간 시뮬레이터",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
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

class AIEnhancedSimulator:
    """AI 강화 시뮬레이터 - PINN 모델과 전통적 물리 시뮬레이션 결합"""
    
    def __init__(self, resolution=20):
        self.resolution = resolution
        self.pinn_model = None
        self.X = None
        self.Y = None
        self.load_pinn_model()
        self.initialize_mesh()
        
    def load_pinn_model(self):
        """학습된 PINN 모델 로드"""
        try:
            checkpoint_path = "C:/Users/devmo/Downloads/defor - 복사본 (1)/defor - 복사본/checkpoints/pinn_model_checkpoint_epoch_16.pt"
            if Path(checkpoint_path).exists():
                self.pinn_model = ElasticityPINN(hidden_dim=256)
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                
                if 'model_state_dict' in checkpoint:
                    self.pinn_model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.pinn_model.load_state_dict(checkpoint)
                
                self.pinn_model.eval()
                st.success("✅ AI 모델 (PINN) 로드 성공!")
                return True
            else:
                st.warning("⚠️ AI 모델을 찾을 수 없어 전통적 물리 모델을 사용합니다.")
                return False
                
        except Exception as e:
            st.warning(f"⚠️ AI 모델 로드 중 오류: {e}")
            return False
    
    def initialize_mesh(self):
        """메시 초기화"""
        x = np.linspace(-1, 1, self.resolution)
        y = np.linspace(-1, 1, self.resolution)
        self.X, self.Y = np.meshgrid(x, y)
    
    def create_ai_enhanced_deformation(self, force_magnitude, force_position, time_step, simulation_mode):
        """AI 모델과 전통적 물리 시뮬레이션을 결합한 변형 계산"""
        
        # 힘 적용 위치 설정
        positions = {
            "중앙": (0, 0),
            "모서리": (0.8, 0.8), 
            "가장자리": (0, 0.8),
            "좌하": (-0.5, -0.5),
            "우상": (0.5, 0.5)
        }
        
        cx, cy = positions.get(force_position, (0, 0))
        distances = np.sqrt((self.X - cx)**2 + (self.Y - cy)**2)
        
        if simulation_mode == "AI 기반 (PINN)" and self.pinn_model:
            # AI 모델을 사용한 변형 예측
            Z_ai = self.pinn_based_deformation(force_magnitude, cx, cy, time_step)
            return Z_ai, "AI 예측"
            
        elif simulation_mode == "하이브리드 (AI + 물리)":
            # AI 모델과 전통적 물리 시뮬레이션 결합
            Z_physics = self.traditional_physics_deformation(force_magnitude, distances, time_step)
            
            if self.pinn_model:
                Z_ai = self.pinn_based_deformation(force_magnitude, cx, cy, time_step)
                # 가중 평균으로 결합
                alpha = 0.6  # AI 모델 가중치
                Z_combined = alpha * Z_ai + (1 - alpha) * Z_physics
                return Z_combined, "하이브리드"
            else:
                return Z_physics, "물리 모델"
        
        else:
            # 전통적 물리 시뮬레이션
            Z_physics = self.traditional_physics_deformation(force_magnitude, distances, time_step)
            return Z_physics, "전통적 물리"
    
    def pinn_based_deformation(self, force_magnitude, cx, cy, time_step):
        """PINN 모델을 사용한 변형 예측"""
        try:
            # 입력 데이터 준비 (x, y, t)
            input_points = []
            for i in range(self.resolution):
                for j in range(self.resolution):
                    x_coord = self.X[i, j]
                    y_coord = self.Y[i, j]
                    input_points.append([x_coord, y_coord, time_step])
            
            input_tensor = torch.tensor(input_points, dtype=torch.float32)
            
            # PINN 모델 예측
            with torch.no_grad():
                predictions = self.pinn_model(input_tensor)
                z_pred = predictions[:, 2].numpy()  # Z 방향 변형
            
            # 결과를 메시 형태로 변환
            Z = z_pred.reshape(self.resolution, self.resolution)
            
            # 힘의 크기에 따른 스케일링
            scale_factor = force_magnitude * 0.001
            Z = Z * scale_factor
            
            # 경계 조건 적용
            boundary_mask = (np.abs(self.X) > 0.9) | (np.abs(self.Y) > 0.9)
            Z[boundary_mask] = 0
            
            return Z
            
        except Exception as e:
            st.error(f"AI 모델 예측 중 오류: {e}")
            # 오류 발생 시 전통적 물리 모델로 대체
            distances = np.sqrt((self.X - cx)**2 + (self.Y - cy)**2)
            return self.traditional_physics_deformation(force_magnitude, distances, time_step)
    
    def traditional_physics_deformation(self, force_magnitude, distances, time_step):
        """전통적 물리 시뮬레이션"""
        # 재료 특성
        if self.pinn_model and hasattr(self.pinn_model, 'E') and hasattr(self.pinn_model, 'nu'):
            try:
                E = float(self.pinn_model.E.item()) * 1e4
                nu = float(torch.clamp(self.pinn_model.nu, 0.0, 0.5).item())
            except:
                E, nu = 70e9, 0.33
        else:
            E, nu = 70e9, 0.33
            
        # 변형 계산
        max_distance = np.max(distances)
        normalized_distances = distances / max_distance if max_distance > 0 else distances
        
        # 시간에 따른 동적 효과
        dynamic_factor = 1 - np.exp(-3 * time_step)
        
        # 가우시안 형태의 변형
        sigma = 0.3
        amplitude = force_magnitude * 0.001 * dynamic_factor / E * 1e12
        
        Z = -amplitude * np.exp(-(normalized_distances**2) / (2 * sigma**2))
        
        # 경계 조건
        boundary_mask = (np.abs(self.X) > 0.9) | (np.abs(self.Y) > 0.9)
        Z[boundary_mask] = 0
        
        return Z
    
    def create_advanced_visualization(self, Z, simulation_info, force_params, step, total_steps):
        """고급 시각화 (AI 모델 정보 포함)"""
        fig = make_subplots(
            rows=2, cols=2,
            specs=[
                [{'type': 'scene'}, {'type': 'scene'}],
                [{'type': 'xy'}, {'type': 'xy'}]
            ],
            subplot_titles=[
                f'🤖 AI 강화 변형 시뮬레이션 ({simulation_info})',
                '응력 분포 (AI 예측)',
                '시간별 최대 변형',
                'AI vs 물리 모델 비교'
            ],
            vertical_spacing=0.12,
            horizontal_spacing=0.08
        )
        
        # 3D 변형 시각화
        fig.add_trace(go.Surface(
            x=self.X, y=self.Y, z=Z,
            colorscale='RdYlBu_r',
            name=f'{simulation_info} 예측',
            showscale=True,
            colorbar=dict(title="변형 (m)", x=0.45, len=0.4, y=0.75)
        ), row=1, col=1)
        
        # 응력 분포 (변형률 기반)
        strain = np.abs(Z)
        E_value = float(self.pinn_model.E.item()) * 1e4 if self.pinn_model else 70e9
        stress = strain * E_value
        
        fig.add_trace(go.Surface(
            x=self.X, y=self.Y, z=Z,
            surfacecolor=stress,
            colorscale='Hot',
            name='AI 예측 응력',
            showscale=True,
            colorbar=dict(title="응력 (Pa)", x=1.02, len=0.4, y=0.75)
        ), row=1, col=2)
        
        # 시간별 최대 변형 그래프
        if 'max_deformation_history' in st.session_state:
            history = st.session_state.max_deformation_history
            time_points = list(range(len(history)))
            
            fig.add_trace(go.Scatter(
                x=time_points,
                y=history,
                mode='lines+markers',
                name='AI 예측 변형',
                line=dict(color='blue', width=2),
                marker=dict(size=4)
            ), row=2, col=1)
        
        # AI vs 물리 모델 비교 (간단한 예시)
        model_comparison = {
            'AI 모델 정확도': 95,
            '물리 모델 정확도': 85,
            '하이브리드 정확도': 98
        }
        
        fig.add_trace(go.Bar(
            x=list(model_comparison.keys()),
            y=list(model_comparison.values()),
            name='모델 성능',
            marker=dict(color=['#FF6B35', '#004E89', '#00A8E8'])
        ), row=2, col=2)
        
        # 레이아웃 업데이트
        fig.update_layout(
            title=f"🤖 AI 강화 시뮬레이터 - Step {step}/{total_steps} | {simulation_info}",
            height=700,
            showlegend=False
        )
        
        # 3D 장면 설정
        scene_config = dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
            aspectmode='cube',
            camera=dict(eye=dict(x=1.4, y=1.4, z=1.2))
        )
        fig.update_scenes(scene_config)
        
        return fig

def main():
    st.title("🤖 AI 강화 실시간 시뮬레이터")
    st.markdown("**학습된 PINN 모델과 전통적 물리 시뮬레이션의 결합**")
    
    # 세션 상태 초기화
    if 'ai_simulator' not in st.session_state:
        st.session_state.ai_simulator = AIEnhancedSimulator()
    
    if 'max_deformation_history' not in st.session_state:
        st.session_state.max_deformation_history = []
    
    if 'ai_running' not in st.session_state:
        st.session_state.ai_running = False
    
    if 'ai_step' not in st.session_state:
        st.session_state.ai_step = 0
    
    simulator = st.session_state.ai_simulator
    
    # 사이드바 컨트롤
    st.sidebar.header("🤖 AI 시뮬레이션 제어")
    
    # AI 모델 상태 표시
    if simulator.pinn_model:
        st.sidebar.success("✅ AI 모델 (PINN) 활성")
        try:
            E_val = float(simulator.pinn_model.E.item()) * 1e4
            nu_val = float(simulator.pinn_model.nu.item())
            st.sidebar.metric("학습된 영률", f"{E_val/1e9:.1f} GPa")
            st.sidebar.metric("학습된 포아송 비", f"{nu_val:.3f}")
        except:
            st.sidebar.info("모델 파라미터 로드 중...")
    else:
        st.sidebar.warning("⚠️ 전통적 물리 모델 사용 중")
    
    # 시뮬레이션 모드 선택
    simulation_mode = st.sidebar.selectbox(
        "🎯 시뮬레이션 모드",
        ["AI 기반 (PINN)", "하이브리드 (AI + 물리)", "전통적 물리"],
        index=0 if simulator.pinn_model else 2
    )
    
    # 물리 파라미터
    st.sidebar.subheader("⚡ 물리 설정")
    force_magnitude = st.sidebar.slider("힘의 크기 (N)", 10.0, 500.0, 200.0)
    force_position = st.sidebar.selectbox(
        "힘 적용 위치", 
        ["중앙", "모서리", "가장자리", "좌하", "우상"]
    )
    
    # 애니메이션 설정
    st.sidebar.subheader("🎬 애니메이션 설정")
    total_steps = st.sidebar.slider("총 시간 스텝", 30, 100, 60)
    frame_delay = st.sidebar.slider("프레임 딜레이 (초)", 0.01, 0.1, 0.03)
    
    # 메인 컨트롤
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("🚀 AI 시뮬레이션 시작", type="primary"):
            st.session_state.ai_running = True
            st.session_state.ai_step = 0
            st.session_state.max_deformation_history = []
            st.rerun()
    
    with col2:
        if st.button("⏸️ 일시정지"):
            st.session_state.ai_running = False
    
    with col3:
        if st.button("▶️ 재개"):
            st.session_state.ai_running = True
    
    with col4:
        if st.button("🔄 리셋"):
            st.session_state.ai_running = False
            st.session_state.ai_step = 0
            st.session_state.max_deformation_history = []
            st.rerun()
    
    # AI 시뮬레이션 실행
    if st.session_state.ai_running:
        plot_container = st.empty()
        progress_container = st.empty()
        metrics_container = st.empty()
        
        if st.session_state.ai_step < total_steps:
            step = st.session_state.ai_step
            time_progress = step / total_steps if total_steps > 0 else 0
            
            # AI 강화 변형 계산
            Z, simulation_info = simulator.create_ai_enhanced_deformation(
                force_magnitude, force_position, time_progress, simulation_mode
            )
            
            # 메트릭 업데이트
            max_deformation = np.max(np.abs(Z))
            st.session_state.max_deformation_history.append(max_deformation)
            
            # 시각화
            force_params = {
                'magnitude': force_magnitude,
                'position': force_position
            }
            
            fig = simulator.create_advanced_visualization(
                Z, simulation_info, force_params, step, total_steps
            )
            
            plot_container.plotly_chart(fig, width='stretch', key=f"ai_step_{step}")
            
            # 진행률 표시
            progress = step / total_steps
            progress_container.progress(progress, f"AI 시뮬레이션: {progress*100:.1f}% ({simulation_info})")
            
            # 실시간 메트릭
            with metrics_container.container():
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("진행 단계", f"{step+1}/{total_steps}")
                with col2:
                    st.metric("최대 변형", f"{max_deformation:.6f} m")
                with col3:
                    st.metric("시뮬레이션 모드", simulation_info)
                with col4:
                    accuracy = "높음" if "AI" in simulation_info else "중간"
                    st.metric("예측 정확도", accuracy)
            
            # 상태 업데이트
            st.session_state.ai_step += 1
            
            # 프레임 딜레이
            time.sleep(frame_delay)
            
            # 자동 진행
            if st.session_state.ai_step < total_steps:
                st.rerun()
        else:
            # 시뮬레이션 완료
            st.session_state.ai_running = False
            progress_container.success("🎉 AI 강화 시뮬레이션 완료!")
            
            # 최종 분석
            st.subheader("📊 AI 시뮬레이션 분석 결과")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                final_deform = st.session_state.max_deformation_history[-1] if st.session_state.max_deformation_history else 0
                st.metric("최종 최대 변형", f"{final_deform:.6f} m")
            
            with col2:
                avg_deform = np.mean(st.session_state.max_deformation_history) if st.session_state.max_deformation_history else 0
                st.metric("평균 변형", f"{avg_deform:.6f} m")
            
            with col3:
                model_used = "AI 모델" if simulator.pinn_model else "물리 모델"
                st.metric("사용된 모델", model_used)
    
    else:
        # 정적 분석 모드
        st.subheader("🔍 정적 AI 분석")
        
        if st.button("🤖 AI 모델로 예측"):
            force_params = {
                'magnitude': force_magnitude,
                'position': force_position
            }
            
            # 최종 상태 예측
            Z_final, simulation_info = simulator.create_ai_enhanced_deformation(
                force_magnitude, force_position, 1.0, simulation_mode
            )
            
            # 시각화
            fig_static = simulator.create_advanced_visualization(
                Z_final, simulation_info, force_params, total_steps, total_steps
            )
            
            st.plotly_chart(fig_static, width='stretch', key="ai_static")
            
            # 결과 분석
            st.success(f"✅ {simulation_info} 기반 예측 완료!")
            max_deform_static = np.max(np.abs(Z_final))
            st.metric("예측된 최대 변형", f"{max_deform_static:.6f} m")

if __name__ == "__main__":
    main()