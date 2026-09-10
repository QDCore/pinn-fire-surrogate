import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import math

# 페이지 설정
st.set_page_config(
    page_title="🌐 순수 Python MeshGraphNets",
    page_icon="🌐",
    layout="wide"
)

class PurePythonMeshSimulator:
    """순수 Python으로 구현된 MeshGraphNets 스타일 시뮬레이터"""
    
    def __init__(self, mesh_resolution=15):
        self.mesh_resolution = mesh_resolution
        self.nodes = None
        self.cells = None
        self.node_types = None
        self.initialize_mesh()
    
    def initialize_mesh(self):
        """메시 초기화"""
        nx, ny = self.mesh_resolution, self.mesh_resolution
        
        # 노드 생성 (판 형태)
        x = np.linspace(-1, 1, nx)
        y = np.linspace(-1, 1, ny)
        X, Y = np.meshgrid(x, y)
        
        # 3D 노드 위치 (초기에는 평평한 판)
        self.nodes = np.zeros((nx * ny, 3))
        self.nodes[:, 0] = X.flatten()  # X 좌표
        self.nodes[:, 1] = Y.flatten()  # Y 좌표
        self.nodes[:, 2] = 0.0          # Z 좌표 (초기값)
        
        # 노드 타입 (경계/내부 구분)
        self.node_types = np.zeros(len(self.nodes), dtype=int)
        for i in range(len(self.nodes)):
            x_pos, y_pos = self.nodes[i, 0], self.nodes[i, 1]
            # 경계 노드 (가장자리)
            if abs(x_pos) > 0.8 or abs(y_pos) > 0.8:
                self.node_types[i] = 1  # 경계 노드
            else:
                self.node_types[i] = 0  # 내부 노드
        
        # 셀 생성 (삼각형)
        self.cells = []
        for i in range(nx - 1):
            for j in range(ny - 1):
                # 사각형 영역의 네 모서리
                bottom_left = i * ny + j
                bottom_right = i * ny + (j + 1)
                top_left = (i + 1) * ny + j
                top_right = (i + 1) * ny + (j + 1)
                
                # 두 개의 삼각형으로 분할
                self.cells.append([bottom_left, bottom_right, top_left])
                self.cells.append([bottom_right, top_right, top_left])
        
        self.cells = np.array(self.cells)
    
    def apply_force(self, force_params, time_step):
        """힘 적용 및 변형 계산"""
        force_magnitude = force_params['magnitude']
        force_position = force_params['position']
        frequency = force_params.get('frequency', 1.0)
        
        # 힘 적용점 설정
        force_centers = {
            "중앙": (0.0, 0.0),
            "모서리": (0.6, 0.6),
            "가장자리": (0.0, 0.7),
            "좌하": (-0.5, -0.5),
            "우상": (0.5, 0.5)
        }
        
        fx, fy = force_centers.get(force_position, (0.0, 0.0))
        
        # 새로운 노드 위치 계산
        new_positions = self.nodes.copy()
        
        for i, node in enumerate(self.nodes):
            x, y, z = node
            
            # 경계 노드는 고정
            if self.node_types[i] == 1:
                new_positions[i, 2] = 0.0
                continue
            
            # 힘 적용점으로부터의 거리
            distance = math.sqrt((x - fx)**2 + (y - fy)**2)
            
            # 시간에 따른 힘의 변화 (진동 효과)
            time_factor = math.sin(time_step * frequency * 2 * math.pi) * 0.3 + 0.7
            
            # 가우시안 영향 함수
            sigma = 0.4
            influence = math.exp(-(distance**2) / (2 * sigma**2))
            
            # Z 방향 변형 계산
            base_deformation = -force_magnitude * 0.001 * influence * time_factor
            
            # 진동 효과 추가
            vibration = 0.0002 * math.sin(time_step * 5 * math.pi) * influence
            
            new_positions[i, 2] = base_deformation + vibration
        
        return new_positions
    
    def calculate_stress(self, positions):
        """응력 계산 (간단한 근사)"""
        stress = np.zeros(len(positions))
        
        # 영률과 포아송 비 (알루미늄 근사)
        E = 70e9  # Pa
        nu = 0.33
        
        for i, pos in enumerate(positions):
            if self.node_types[i] == 1:  # 경계 노드
                stress[i] = 0.0
            else:
                # 변형량에 비례한 응력 (간단한 근사)
                deformation = abs(pos[2])
                stress[i] = E * deformation / (1 - nu**2)
        
        return stress
    
    def create_advanced_visualization(self, positions, stress, step, total_steps, force_params):
        """고급 시각화"""
        fig = make_subplots(
            rows=2, cols=2,
            specs=[
                [{'type': 'scene'}, {'type': 'scene'}],
                [{'type': 'xy'}, {'type': 'scatter'}]
            ],
            subplot_titles=[
                '3D 메시 변형',
                '응력 분포',
                '시간별 최대 변형',
                '노드별 변형 히스토그램'
            ],
            vertical_spacing=0.08,
            horizontal_spacing=0.05
        )
        
        # 3D 메시 변형
        x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
        i, j, k = self.cells[:, 0], self.cells[:, 1], self.cells[:, 2]
        
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z,
            i=i, j=j, k=k,
            intensity=z,
            colorscale='RdYlBu_r',
            name='변형 메시',
            showscale=True,
            colorbar=dict(title="변형 (m)", x=0.45, len=0.4, y=0.8)
        ), row=1, col=1)
        
        # 응력 분포
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z,
            i=i, j=j, k=k,
            intensity=stress,
            colorscale='Hot',
            name='응력 분포',
            showscale=True,
            colorbar=dict(title="응력 (Pa)", x=1.02, len=0.4, y=0.8)
        ), row=1, col=2)
        
        # 힘 적용점 표시
        force_centers = {
            "중앙": (0.0, 0.0),
            "모서리": (0.6, 0.6),
            "가장자리": (0.0, 0.7),
            "좌하": (-0.5, -0.5),
            "우상": (0.5, 0.5)
        }
        fx, fy = force_centers.get(force_params['position'], (0.0, 0.0))
        
        fig.add_trace(go.Scatter3d(
            x=[fx], y=[fy], z=[0.005],
            mode='markers',
            marker=dict(size=8, color='red', symbol='diamond'),
            name='힘 적용점',
            showlegend=False
        ), row=1, col=1)
        
        # 시간별 최대 변형 (더미 데이터)
        time_steps = list(range(max(1, step-20), step+1))
        max_deformations = [abs(np.max(z)) * (1 + 0.1*np.sin(t*0.3)) for t in time_steps]
        
        fig.add_trace(go.Scatter(
            x=time_steps,
            y=max_deformations,
            mode='lines+markers',
            name='최대 변형',
            line=dict(color='blue', width=2)
        ), row=2, col=1)
        
        # 변형 히스토그램
        fig.add_trace(go.Histogram(
            x=abs(z),
            nbinsx=20,
            name='변형 분포',
            marker_color='lightblue'
        ), row=2, col=2)
        
        # 레이아웃 업데이트
        fig.update_layout(
            title=f"🌐 MeshGraphNets DeformingPlate - Step {step}/{total_steps}",
            height=800,
            showlegend=False
        )
        
        # 개별 서브플롯 축 설정
        fig.update_scenes(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
            aspectmode='cube',
            camera=dict(eye=dict(x=1.3, y=1.3, z=1.1))
        )
        
        return fig

def main():
    st.title("🌐 순수 Python MeshGraphNets DeformingPlate")
    st.markdown("**TensorFlow 없이 순수 Python으로 구현된 메시 기반 물리 시뮬레이션**")
    
    # 시뮬레이터 초기화
    if 'pure_simulator' not in st.session_state:
        st.session_state.pure_simulator = PurePythonMeshSimulator(mesh_resolution=15)
    
    simulator = st.session_state.pure_simulator
    
    # 사이드바 컨트롤
    st.sidebar.header("🎛️ 물리 시뮬레이션 제어")
    
    # 물리 파라미터
    force_magnitude = st.sidebar.slider("힘의 크기 (N)", 1.0, 100.0, 20.0)
    force_position = st.sidebar.selectbox(
        "힘 적용 위치", 
        ["중앙", "모서리", "가장자리", "좌하", "우상"]
    )
    frequency = st.sidebar.slider("진동 주파수", 0.1, 3.0, 1.0)
    
    # 시뮬레이션 설정
    total_steps = st.sidebar.slider("총 시간 스텝", 50, 200, 100)
    frame_delay = st.sidebar.slider("프레임 딜레이 (초)", 0.01, 0.1, 0.03)
    
    # 메시 정보
    st.sidebar.subheader("📊 메시 정보")
    st.sidebar.metric("노드 수", len(simulator.nodes))
    st.sidebar.metric("셀 수", len(simulator.cells))
    st.sidebar.metric("경계 노드", np.sum(simulator.node_types == 1))
    st.sidebar.metric("내부 노드", np.sum(simulator.node_types == 0))
    
    # 세션 상태
    if 'pure_running' not in st.session_state:
        st.session_state.pure_running = False
    if 'pure_step' not in st.session_state:
        st.session_state.pure_step = 0
    
    # 컨트롤 버튼
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("🚀 시뮬레이션 시작", type="primary"):
            st.session_state.pure_running = True
            st.session_state.pure_step = 0
    
    with col2:
        if st.button("⏸️ 일시정지"):
            st.session_state.pure_running = False
    
    with col3:
        if st.button("▶️ 재개"):
            st.session_state.pure_running = True
    
    with col4:
        if st.button("🔄 리셋"):
            st.session_state.pure_running = False
            st.session_state.pure_step = 0
    
    # 메인 시뮬레이션
    if st.session_state.pure_running:
        # 애니메이션 실행
        plot_container = st.empty()
        progress_container = st.empty()
        metrics_container = st.empty()
        
        force_params = {
            'magnitude': force_magnitude,
            'position': force_position,
            'frequency': frequency
        }
        
        for step in range(st.session_state.pure_step, total_steps + 1):
            if not st.session_state.pure_running:
                break
            
            # 시간 스텝 (0에서 1로 정규화)
            time_step = step / total_steps
            
            # 물리 시뮬레이션
            new_positions = simulator.apply_force(force_params, time_step)
            stress = simulator.calculate_stress(new_positions)
            
            # 시각화
            fig = simulator.create_advanced_visualization(
                new_positions, stress, step, total_steps, force_params
            )
            
            plot_container.plotly_chart(fig, width='stretch', key=f"pure_step_{step}")
            
            # 진행률
            progress = step / total_steps
            progress_container.progress(progress, f"시뮬레이션 진행: {progress*100:.1f}%")
            
            # 실시간 메트릭
            with metrics_container.container():
                col1, col2, col3, col4, col5 = st.columns(5)
                with col1:
                    st.metric("스텝", f"{step}/{total_steps}")
                with col2:
                    st.metric("최대 변형", f"{np.max(np.abs(new_positions[:, 2])):.5f} m")
                with col3:
                    st.metric("평균 변형", f"{np.mean(np.abs(new_positions[:, 2])):.5f} m")
                with col4:
                    st.metric("최대 응력", f"{np.max(stress)/1e6:.2f} MPa")
                with col5:
                    st.metric("평균 응력", f"{np.mean(stress)/1e6:.2f} MPa")
            
            st.session_state.pure_step = step
            time.sleep(frame_delay)
        
        # 완료 처리
        if st.session_state.pure_step >= total_steps:
            st.session_state.pure_running = False
            progress_container.success("✅ 순수 Python 시뮬레이션 완료!")
    
    else:
        # 정적 결과
        st.subheader("📊 정적 분석")
        if st.button("🔍 스냅샷 보기"):
            force_params = {
                'magnitude': force_magnitude,
                'position': force_position,
                'frequency': frequency
            }
            
            final_positions = simulator.apply_force(force_params, 1.0)
            final_stress = simulator.calculate_stress(final_positions)
            
            fig_final = simulator.create_advanced_visualization(
                final_positions, final_stress, total_steps, total_steps, force_params
            )
            
            st.plotly_chart(fig_final, width='stretch', key="pure_final")

if __name__ == "__main__":
    main()