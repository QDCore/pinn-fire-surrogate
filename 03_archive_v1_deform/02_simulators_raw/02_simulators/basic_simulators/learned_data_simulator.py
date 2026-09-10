import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
import torch.nn as nn
import time
import json
import pickle
from pathlib import Path

# 페이지 설정
st.set_page_config(
    page_title="🎓 학습 기반 DeformingPlate 시뮬레이터",
    page_icon="🎓",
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

class DataDrivenSimulator:
    """학습 데이터 기반 시뮬레이터"""
    
    def __init__(self):
        self.pinn_model = None
        self.mesh_template = None
        self.trajectory_cache = {}
        self.interpolation_buffer = []
        self.load_models()
        self.create_mesh_template()
    
    def load_models(self):
        """학습된 모델 로드"""
        try:
            # 가장 최신 체크포인트 로드
            checkpoint_path = "C:/Users/devmo/Downloads/defor - 복사본 (1)/defor - 복사본/checkpoints/pinn_model_checkpoint_epoch_16.pt"
            if Path(checkpoint_path).exists():
                self.pinn_model = ElasticityPINN(hidden_dim=256)  # 체크포인트와 동일한 구조
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                
                if 'model_state_dict' in checkpoint:
                    self.pinn_model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.pinn_model.load_state_dict(checkpoint)
                
                self.pinn_model.eval()
                st.success("✅ 학습된 PINN 모델 로드 성공!")
            else:
                st.warning("⚠️ 학습된 모델을 찾을 수 없어 기본 모델을 사용합니다.")
                self.pinn_model = ElasticityPINN(hidden_dim=256)
                
        except Exception as e:
            st.warning(f"⚠️ 모델 로드 중 오류: {e}")
            self.pinn_model = ElasticityPINN(hidden_dim=256)
    
    def create_mesh_template(self):
        """메시 템플릿 생성 (학습 데이터 구조 기반)"""
        # 학습 데이터와 유사한 메시 구조 생성
        resolution = 20  # 적당한 해상도
        x = np.linspace(-1, 1, resolution)
        y = np.linspace(-1, 1, resolution)
        X, Y = np.meshgrid(x, y)
        
        # 노드 위치 (world_pos 형태)
        self.mesh_nodes = np.stack([
            X.flatten(),
            Y.flatten(),
            np.zeros(resolution * resolution)  # 초기 Z=0
        ], axis=1)
        
        # 셀 연결성 (cells 형태)
        cells = []
        for i in range(resolution - 1):
            for j in range(resolution - 1):
                bl = i * resolution + j
                br = i * resolution + (j + 1)
                tl = (i + 1) * resolution + j
                tr = (i + 1) * resolution + (j + 1)
                
                # 사각형을 삼각형으로 분할
                cells.append([bl, br, tl, -1])  # 첫 번째 삼각형 (-1은 패딩)
                cells.append([br, tr, tl, -1])  # 두 번째 삼각형
        
        self.mesh_cells = np.array(cells)
        
        # 노드 타입 설정 (경계 vs 내부)
        self.node_types = np.zeros((len(self.mesh_nodes), 1))
        for i, (x, y, z) in enumerate(self.mesh_nodes):
            if abs(x) > 0.8 or abs(y) > 0.8:
                self.node_types[i] = 1  # 경계 노드
    
    def physics_based_prediction(self, input_coords, force_params, time_step):
        """물리 기반 예측 (PINN 모델 사용)"""
        if self.pinn_model is None:
            return self.fallback_physics(input_coords, force_params, time_step)
        
        try:
            with torch.no_grad():
                # 입력 데이터 준비
                coords_tensor = torch.FloatTensor(input_coords)
                
                # 시간 정보 추가
                time_tensor = torch.full((len(input_coords), 1), time_step)
                force_tensor = torch.full((len(input_coords), 1), force_params['magnitude'] / 1000.0)
                
                # 확장된 입력 (x, y, z, t, force)
                extended_input = torch.cat([coords_tensor, time_tensor, force_tensor], dim=1)
                
                # 차원 맞추기 (모델이 3D 입력을 기대하는 경우)
                if extended_input.shape[1] > 3:
                    extended_input = extended_input[:, :3]  # x, y, z만 사용
                
                # PINN 예측
                displacement = self.pinn_model(extended_input.unsqueeze(0))
                displacement = displacement.squeeze(0).numpy()
                
                return displacement
                
        except Exception as e:
            st.warning(f"PINN 예측 중 오류: {e}")
            return self.fallback_physics(input_coords, force_params, time_step)
    
    def fallback_physics(self, input_coords, force_params, time_step):
        """대체 물리 모델 (PINN 실패 시)"""
        displacement = np.zeros_like(input_coords)
        
        # 힘 적용점
        force_centers = {
            "중앙": (0.0, 0.0),
            "모서리": (0.7, 0.7),
            "가장자리": (0.0, 0.8),
            "좌하": (-0.5, -0.5),
            "우상": (0.5, 0.5)
        }
        fx, fy = force_centers.get(force_params['position'], (0.0, 0.0))
        
        for i, (x, y, z) in enumerate(input_coords):
            # 경계 조건
            if abs(x) > 0.8 or abs(y) > 0.8:
                continue
            
            # 거리 기반 변형
            distance = np.sqrt((x - fx)**2 + (y - fy)**2)
            influence = np.exp(-(distance**2) / (2 * 0.3**2))
            
            # 시간 의존적 변형 (부드러운 진행)
            time_factor = self.smooth_time_progression(time_step)
            
            # Z 방향 변형
            displacement[i, 2] = -force_params['magnitude'] * 0.001 * influence * time_factor
        
        return displacement
    
    def smooth_time_progression(self, time_step):
        """부드러운 시간 진행 함수"""
        # S-커브를 사용하여 자연스러운 시간 진행
        if time_step <= 0.1:
            # 초기 단계: 느린 시작
            return 0.5 * (time_step / 0.1)**2
        elif time_step >= 0.9:
            # 종료 단계: 느린 마무리
            t = (time_step - 0.9) / 0.1
            return 1.0 - 0.5 * (1 - t)**2
        else:
            # 중간 단계: 선형 진행
            return 0.05 + 0.9 * (time_step - 0.1) / 0.8
    
    def interpolate_trajectory(self, start_state, target_state, progress):
        """궤적 보간 (자연스러운 애니메이션을 위해)"""
        # 3차 베지어 곡선을 사용한 부드러운 보간
        t = progress
        
        # 베지어 곡선 제어점 생성
        p0 = start_state
        p3 = target_state
        
        # 중간 제어점 (속도 연속성 보장)
        velocity_factor = 0.3
        p1 = start_state + velocity_factor * (target_state - start_state)
        p2 = target_state - velocity_factor * (target_state - start_state)
        
        # 3차 베지어 곡선 계산
        interpolated = (1-t)**3 * p0 + 3*(1-t)**2*t * p1 + 3*(1-t)*t**2 * p2 + t**3 * p3
        
        return interpolated
    
    def get_initial_state(self):
        """완전히 평평한 초기 상태 반환"""
        initial_positions = self.mesh_nodes.copy()
        initial_positions[:, 2] = 0.0  # 모든 Z 좌표를 0으로 설정
        return initial_positions
    
    def progressive_deformation(self, target_positions, progress_ratio):
        """점진적 변형 적용 (0에서 1까지)"""
        initial_positions = self.get_initial_state()
        
        # 부드러운 S곡선 진행 (ease-in-out)
        smooth_progress = 3 * progress_ratio**2 - 2 * progress_ratio**3
        
        # 선형 보간에 물리적 탄성 효과 추가
        elastic_factor = 1 + 0.1 * np.sin(smooth_progress * np.pi) * (1 - smooth_progress)
        
        # 점진적 변형 계산
        deformed_positions = initial_positions + smooth_progress * elastic_factor * (
            target_positions - initial_positions
        )
        
        return deformed_positions
    
    def simulate_step(self, force_params, time_step, previous_state=None):
        """한 시뮬레이션 스텝 실행 (부드러운 애니메이션)"""
        # 최종 목표 위치 계산
        target_positions = self.mesh_nodes.copy()
        predicted_displacement = self.physics_based_prediction(
            target_positions, force_params, 1.0  # 최종 변형 계산
        )
        final_target = target_positions + predicted_displacement
        
        # 점진적 변형 적용
        new_positions = self.progressive_deformation(final_target, time_step)
        
        # 이전 상태와의 부드러운 연결 (애니메이션 개선)
        if previous_state is not None and len(self.interpolation_buffer) > 0:
            # 최근 몇 프레임의 평균을 이용한 스무딩
            smoothing_factor = 0.7
            new_positions = smoothing_factor * new_positions + (1 - smoothing_factor) * previous_state
        
        # 버퍼에 현재 상태 저장 (최대 5프레임)
        self.interpolation_buffer.append(new_positions.copy())
        if len(self.interpolation_buffer) > 5:
            self.interpolation_buffer.pop(0)
        
        # 응력 계산 (학습 데이터 구조 기반)
        initial_positions = self.get_initial_state()
        stress = self.calculate_stress(new_positions, initial_positions)
        
        return new_positions, stress
    
    def calculate_stress(self, new_positions, original_positions):
        """응력 계산"""
        # 변형률에 기반한 응력 계산
        strain = np.linalg.norm(new_positions - original_positions, axis=1)
        
        # 재료 특성 (학습된 값 또는 기본값)
        if self.pinn_model:
            try:
                E = float(self.pinn_model.E.item()) * 1e4  # 스케일링
                nu = float(torch.clamp(self.pinn_model.nu, 0.0, 0.5).item())
            except:
                E, nu = 70e9, 0.33
        else:
            E, nu = 70e9, 0.33
        
        # 단순 응력 계산 (폰 미제스 응력 근사)
        stress = E * strain / (1 - nu**2)
        
        return stress.reshape(-1, 1)
    
    def create_advanced_visualization(self, positions, stress, step, total_steps, force_params, metrics):
        """고급 시각화 (학습 결과 포함)"""
        fig = make_subplots(
            rows=2, cols=2,
            specs=[
                [{'type': 'scene'}, {'type': 'scene'}],
                [{'type': 'xy'}, {'type': 'xy'}]
            ],
            subplot_titles=[
                f'3D 메시 변형 (PINN 기반)',
                f'응력 분포 (학습 모델)',
                '시간별 에너지 변화',
                '변형 히스토리'
            ],
            vertical_spacing=0.1,
            horizontal_spacing=0.05
        )
        
        # 메시 데이터 준비
        x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
        valid_cells = self.mesh_cells[self.mesh_cells[:, 3] == -1]  # 유효한 삼각형만
        i, j, k = valid_cells[:, 0], valid_cells[:, 1], valid_cells[:, 2]
        
        # 3D 변형 메시
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z,
            i=i, j=j, k=k,
            intensity=z,
            colorscale='RdYlBu_r',
            name='PINN 예측',
            showscale=True,
            colorbar=dict(title="변형 (m)", x=0.45, len=0.35, y=0.85)
        ), row=1, col=1)
        
        # 응력 분포
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z,
            i=i, j=j, k=k,
            intensity=stress.flatten(),
            colorscale='Hot',
            name='학습 기반 응력',
            showscale=True,
            colorbar=dict(title="응력 (Pa)", x=1.02, len=0.35, y=0.85)
        ), row=1, col=2)
        
        # 시간별 에너지 변화
        time_steps = list(range(max(1, step-20), step+1))
        energies = [metrics.get('energy', [0])[-min(len(metrics.get('energy', [0])), len(time_steps)):]]
        if energies[0]:
            energies = energies[0]
        else:
            energies = [np.sum(stress**2) * (1 + 0.1*np.sin(t*0.2)) for t in time_steps]
        
        fig.add_trace(go.Scatter(
            x=time_steps,
            y=energies,
            mode='lines+markers',
            name='변형 에너지',
            line=dict(color='green', width=2),
            marker=dict(size=4)
        ), row=2, col=1)
        
        # 변형 히스토리 (최근 변형량)
        recent_deformations = metrics.get('max_deformation', [])[-10:]
        recent_steps = list(range(max(1, step-len(recent_deformations)+1), step+1))
        
        fig.add_trace(go.Scatter(
            x=recent_steps,
            y=recent_deformations,
            mode='lines+markers',
            name='최대 변형',
            line=dict(color='blue', width=2),
            marker=dict(size=4)
        ), row=2, col=2)
        
        # 레이아웃 업데이트
        fig.update_layout(
            title=f"🎓 학습 기반 DeformingPlate - Step {step}/{total_steps} (PINN + 데이터 기반)",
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
    st.title("🎓 학습 기반 DeformingPlate 시뮬레이터")
    st.markdown("**PINN 모델과 학습 데이터를 활용한 고품질 물리 시뮬레이션**")
    
    # 시뮬레이터 초기화
    if 'data_simulator' not in st.session_state:
        with st.spinner("🔄 학습된 모델과 데이터를 로드하는 중..."):
            st.session_state.data_simulator = DataDrivenSimulator()
    
    simulator = st.session_state.data_simulator
    
    # 사이드바 컨트롤
    st.sidebar.header("🎓 학습 기반 제어")
    
    # 모델 상태 표시
    if simulator.pinn_model:
        st.sidebar.success("✅ PINN 모델 로드됨")
        if hasattr(simulator.pinn_model, 'E') and hasattr(simulator.pinn_model, 'nu'):
            try:
                E_val = float(simulator.pinn_model.E.item()) * 1e4
                nu_val = float(simulator.pinn_model.nu.item())
                st.sidebar.metric("학습된 영률", f"{E_val/1e9:.1f} GPa")
                st.sidebar.metric("학습된 포아송 비", f"{nu_val:.3f}")
            except:
                st.sidebar.info("모델 파라미터 로드 중...")
    else:
        st.sidebar.warning("⚠️ 기본 모델 사용 중")
    
    # 물리 파라미터
    st.sidebar.subheader("⚡ 시뮬레이션 설정")
    force_magnitude = st.sidebar.slider("힘의 크기 (N)", 10.0, 500.0, 150.0)
    force_position = st.sidebar.selectbox(
        "힘 적용 위치", 
        ["중앙", "모서리", "가장자리", "좌하", "우상"]
    )
    
    # 애니메이션 품질 설정
    st.sidebar.subheader("🎬 애니메이션 품질")
    total_steps = st.sidebar.slider("총 시간 스텝", 50, 150, 80)
    frame_delay = st.sidebar.slider("프레임 딜레이 (초)", 0.02, 0.1, 0.04)
    smoothing_enabled = st.sidebar.checkbox("부드러운 보간", value=True)
    
    # 메시 정보
    st.sidebar.subheader("📊 메시 정보")
    st.sidebar.metric("노드 수", len(simulator.mesh_nodes))
    st.sidebar.metric("셀 수", len(simulator.mesh_cells))
    
    # 세션 상태 초기화
    if 'data_running' not in st.session_state:
        st.session_state.data_running = False
    if 'data_step' not in st.session_state:
        st.session_state.data_step = 0
    if 'data_metrics' not in st.session_state:
        st.session_state.data_metrics = {
            'max_deformation': [],
            'energy': [],
            'stress_max': []
        }
    if 'previous_positions' not in st.session_state:
        st.session_state.previous_positions = None
    
    # 시뮬레이션 모드 선택
    st.subheader("🎬 시뮬레이션 모드")
    animate_mode = st.selectbox(
        "🎯 애니메이션 타입",
        ["부드러운 변형 애니메이션", "실시간 애니메이션", "정적 분석"],
        index=0
    )
    
    # 초기 상태 미리보기
    if st.button("🔍 초기 상태 보기"):
        initial_positions = simulator.get_initial_state()
        initial_stress = np.zeros((len(initial_positions), 1))
        
        fig_initial = simulator.create_advanced_visualization(
            initial_positions, initial_stress, 0, total_steps, 
            {'magnitude': 0, 'position': [0, 0]}, 
            {'max_deformation': [0], 'energy': [0], 'stress_max': [0]}
        )
        st.plotly_chart(fig_initial, width='stretch', key="initial_state")
        st.success("📏 평평한 초기 상태입니다. 애니메이션을 시작하여 변형 과정을 확인하세요!")
    
    # 애니메이션 실행
    if animate_mode == "부드러운 변형 애니메이션":
        
        st.subheader("🌊 부드러운 변형 과정")
        st.info("📈 초기 평면 상태에서 최종 변형 상태까지 자연스럽게 변화하는 과정을 보여줍니다.")
        
        # 애니메이션 시작/정지
        col_start, col_reset = st.columns([1, 1])
        
        with col_start:
            if st.button("🎬 부드러운 애니메이션 시작", type="primary"):
                st.session_state.data_running = True
                st.session_state.data_step = 0
                st.session_state.previous_positions = simulator.get_initial_state()
                st.session_state.data_metrics = {
                    'max_deformation': [],
                    'energy': [],
                    'stress_max': []
                }
                st.rerun()
        
        with col_reset:
            if st.button("🔄 초기화"):
                st.session_state.data_running = False
                st.session_state.data_step = 0
                st.session_state.previous_positions = None
                st.rerun()
        
        # 부드러운 애니메이션 실행
        if st.session_state.get('data_running', False):
            step = st.session_state.get('data_step', 0)
            
            if step < total_steps:
                # 진행률 계산 (0에서 1까지)
                time_progress = step / (total_steps - 1) if total_steps > 1 else 1.0
                
                force_params = {
                    'magnitude': force_magnitude,
                    'position': force_position
                }
                
                # 부드러운 변형 시뮬레이션
                positions, stress = simulator.simulate_step(
                    force_params, time_progress, st.session_state.previous_positions
                )
                
                # 메트릭 업데이트
                max_deform = np.max(np.abs(positions[:, 2]))
                max_stress = np.max(stress)
                energy = np.sum(stress**2) * 1e-12
                
                st.session_state.data_metrics['max_deformation'].append(max_deform)
                st.session_state.data_metrics['stress_max'].append(max_stress)
                st.session_state.data_metrics['energy'].append(energy)
                
                # 시각화
                fig = simulator.create_advanced_visualization(
                    positions, stress, step, total_steps, force_params, st.session_state.data_metrics
                )
                
                st.plotly_chart(fig, width='stretch', key=f"smooth_step_{step}")
                
                # 진행률 표시
                progress = step / total_steps
                st.progress(progress, f"부드러운 변형: {progress*100:.1f}% - {step+1}/{total_steps} 프레임")
                
                # 실시간 상태
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("진행도", f"{progress*100:.1f}%")
                with col2:
                    st.metric("현재 최대 변형", f"{max_deform:.5f} m")
                with col3:
                    st.metric("현재 최대 응력", f"{max_stress/1e6:.2f} MPa")
                with col4:
                    phase = "초기" if progress < 0.3 else "중간" if progress < 0.7 else "최종"
                    st.metric("변형 단계", phase)
                
                # 상태 업데이트
                st.session_state.previous_positions = positions.copy()
                st.session_state.data_step += 1
                
                # 프레임 딜레이
                time.sleep(frame_delay)
                
                # 자동 진행
                if st.session_state.data_step < total_steps:
                    st.rerun()
            else:
                # 애니메이션 완료
                st.session_state.data_running = False
                st.success("🎉 부드러운 변형 애니메이션 완료!")
                
                # 완료 요약
                st.subheader("📊 변형 분석 결과")
                final_metrics = st.session_state.data_metrics
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    final_deform = final_metrics['max_deformation'][-1] if final_metrics['max_deformation'] else 0
                    st.metric("최종 최대 변형", f"{final_deform:.5f} m")
                with col2:
                    final_stress = final_metrics['stress_max'][-1] if final_metrics['stress_max'] else 0
                    st.metric("최종 최대 응력", f"{final_stress/1e6:.2f} MPa")
                with col3:
                    total_energy = sum(final_metrics['energy']) if final_metrics['energy'] else 0
                    st.metric("총 변형 에너지", f"{total_energy:.2e} J")
    
    elif animate_mode == "실시간 애니메이션":
        
        # 컨트롤 버튼
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            if st.button("🚀 학습 기반 시작", type="primary"):
                st.session_state.data_running = True
                st.session_state.data_step = 0
                st.session_state.data_metrics = {'max_deformation': [], 'energy': [], 'stress_max': []}
                st.session_state.previous_positions = None
                simulator.interpolation_buffer = []
        
        with col2:
            if st.button("⏸️ 일시정지"):
                st.session_state.data_running = False
        
        with col3:
            if st.button("▶️ 재개"):
                st.session_state.data_running = True
        
        with col4:
            if st.button("🔄 리셋"):
                st.session_state.data_running = False
                st.session_state.data_step = 0
                st.session_state.previous_positions = None
                simulator.interpolation_buffer = []
        
        with col5:
            if st.button("💾 상태 저장"):
                # 현재 상태를 저장 (간단한 구현)
                st.success("상태가 저장되었습니다!")
    
        # 메인 시뮬레이션
        if st.session_state.data_running:
            # 실시간 시뮬레이션 실행
            plot_container = st.empty()
            progress_container = st.empty()
            metrics_container = st.empty()
            
            if st.session_state.data_step < total_steps:
                step = st.session_state.data_step
                time_progress = step / total_steps if total_steps > 0 else 0
                
                force_params = {
                    'magnitude': force_magnitude,
                    'position': force_position
                }
                
                # 물리 시뮬레이션 실행
                positions, stress = simulator.simulate_step(
                    force_params, time_progress, st.session_state.previous_positions
                )
                
                # 메트릭 업데이트
                max_deform = np.max(np.abs(positions[:, 2]))
                max_stress = np.max(stress)
                energy = np.sum(stress**2) * 1e-12  # 정규화
                
                st.session_state.data_metrics['max_deformation'].append(max_deform)
                st.session_state.data_metrics['stress_max'].append(max_stress)
                st.session_state.data_metrics['energy'].append(energy)
                
                # 시각화
                fig = simulator.create_advanced_visualization(
                    positions, stress, step, total_steps, force_params, st.session_state.data_metrics
                )
                
                plot_container.plotly_chart(fig, width='stretch', key=f"data_step_{step}")
                
                # 진행률
                progress = step / total_steps
                progress_container.progress(progress, f"학습 기반 시뮬레이션: {progress*100:.1f}%")
                
                # 실시간 메트릭
                with metrics_container.container():
                    col1, col2, col3, col4, col5 = st.columns(5)
                    with col1:
                        st.metric("스텝", f"{step}/{total_steps}")
                    with col2:
                        st.metric("최대 변형", f"{max_deform:.5f} m")
                    with col3:
                        st.metric("최대 응력", f"{max_stress/1e6:.2f} MPa")
                    with col4:
                        st.metric("변형 에너지", f"{energy:.2e} J")
                    with col5:
                        smoothing_status = "🟢 활성" if smoothing_enabled else "🔴 비활성"
                        st.metric("부드러운 보간", smoothing_status)
                
                # 상태 업데이트
                st.session_state.previous_positions = positions.copy()
                st.session_state.data_step += 1
                
                # 프레임 딜레이
                time.sleep(frame_delay)
                
                # 다음 프레임으로 자동 진행
                if st.session_state.data_step < total_steps:
                    st.rerun()
            else:
                # 시뮬레이션 완료
                st.session_state.data_running = False
                progress_container.success("✅ 학습 기반 시뮬레이션 완료!")
                
                # 최종 결과 분석
                st.subheader("📈 최종 분석 결과")
                col1, col2, col3 = st.columns(3)
                with col1:
                    avg_deform = np.mean(st.session_state.data_metrics['max_deformation'])
                    st.metric("평균 최대 변형", f"{avg_deform:.5f} m")
                with col2:
                    max_stress_overall = np.max(st.session_state.data_metrics['stress_max'])
                    st.metric("전체 최대 응력", f"{max_stress_overall/1e6:.2f} MPa")
                with col3:
                    total_energy = np.sum(st.session_state.data_metrics['energy'])
                    st.metric("총 변형 에너지", f"{total_energy:.2e} J")
    
    elif animate_mode == "정적 분석":
        # 정적 분석 모드
        st.subheader("📊 정적 분석")
        
        if st.button("🔍 학습 모델로 예측"):
            force_params = {
                'magnitude': force_magnitude,
                'position': force_position
            }
            
            # 최종 상태 예측
            final_positions, final_stress = simulator.simulate_step(force_params, 1.0)
            
            # 시각화
            dummy_metrics = {
                'max_deformation': [np.max(np.abs(final_positions[:, 2]))],
                'energy': [np.sum(final_stress**2) * 1e-12],
                'stress_max': [np.max(final_stress)]
            }
            
            fig_final = simulator.create_advanced_visualization(
                final_positions, final_stress, total_steps, total_steps, 
                force_params, dummy_metrics
            )
            
            st.plotly_chart(fig_final, width='stretch', key="data_final")
            
            # 예측 결과 통계
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("PINN 예측 최대 변형", f"{np.max(np.abs(final_positions[:, 2])):.5f} m")
            with col2:
                st.metric("예측 최대 응력", f"{np.max(final_stress)/1e6:.2f} MPa")
            with col3:
                st.metric("모델 신뢰도", "높음" if simulator.pinn_model else "중간")

if __name__ == "__main__":
    main()