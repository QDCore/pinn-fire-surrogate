import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time

# 페이지 설정
st.set_page_config(
    page_title="🌐 안정적인 MeshGraphNets",
    page_icon="🌐",
    layout="wide"
)

class StableMeshSimulator:
    """안정적인 MeshGraphNets 스타일 시뮬레이터"""
    
    def __init__(self, resolution=12):
        self.resolution = resolution
        self.nodes = None
        self.cells = None
        self.initialize_mesh()
    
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
        
        # 셀 생성 (삼각형)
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
    
    def compute_deformation(self, force_params, time_progress):
        """변형 계산"""
        force_magnitude = force_params['magnitude']
        force_position = force_params['position']
        
        # 힘 적용점
        force_centers = {
            "중앙": (0.0, 0.0),
            "모서리": (0.7, 0.7),
            "가장자리": (0.0, 0.8)
        }
        fx, fy = force_centers.get(force_position, (0.0, 0.0))
        
        # 새로운 위치 계산
        new_positions = self.nodes.copy()
        
        for i, (x, y, z) in enumerate(self.nodes):
            # 경계 조건 (가장자리 고정)
            if abs(x) > 0.85 or abs(y) > 0.85:
                new_positions[i, 2] = 0.0
                continue
            
            # 거리 및 영향 계산
            distance = np.sqrt((x - fx)**2 + (y - fy)**2)
            influence = np.exp(-(distance**2) / (2 * 0.3**2))
            
            # 시간에 따른 변형 (진동 효과)
            time_effect = np.sin(time_progress * 4 * np.pi) * 0.3 + 0.7
            vibration = 0.1 * np.sin(time_progress * 12 * np.pi) * influence
            
            # Z 방향 변형
            deformation = -force_magnitude * 0.002 * influence * time_effect
            new_positions[i, 2] = deformation + vibration
        
        # 응력 계산
        stress = np.abs(new_positions[:, 2]) * 70e9 / (1 - 0.33**2)
        
        return new_positions, stress
    
    def create_visualization(self, positions, stress, step, total_steps, force_params):
        """시각화 생성"""
        fig = make_subplots(
            rows=1, cols=2,
            specs=[[{'type': 'scene'}, {'type': 'scene'}]],
            subplot_titles=('메시 변형', '응력 분포'),
            horizontal_spacing=0.05
        )
        
        x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
        i, j, k = self.cells[:, 0], self.cells[:, 1], self.cells[:, 2]
        
        # 변형 메시
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z,
            i=i, j=j, k=k,
            intensity=z,
            colorscale='RdYlBu_r',
            name='변형',
            showscale=True,
            colorbar=dict(title="변형 (m)", x=0.45, len=0.8)
        ), row=1, col=1)
        
        # 응력 메시
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z,
            i=i, j=j, k=k,
            intensity=stress,
            colorscale='Hot',
            name='응력',
            showscale=True,
            colorbar=dict(title="응력 (Pa)", x=1.02, len=0.8)
        ), row=1, col=2)
        
        # 힘 적용점 표시
        force_centers = {
            "중앙": (0.0, 0.0),
            "모서리": (0.7, 0.7),
            "가장자리": (0.0, 0.8)
        }
        fx, fy = force_centers.get(force_params['position'], (0.0, 0.0))
        
        fig.add_trace(go.Scatter3d(
            x=[fx], y=[fy], z=[0.01],
            mode='markers',
            marker=dict(size=8, color='red', symbol='diamond'),
            name='힘점',
            showlegend=False
        ), row=1, col=1)
        
        # 레이아웃
        fig.update_layout(
            title=f"🌐 MeshGraphNets - Step {step}/{total_steps}",
            height=500,
            scene=dict(
                xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
                aspectmode='cube',
                camera=dict(eye=dict(x=1.3, y=1.3, z=1.1))
            ),
            scene2=dict(
                xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
                aspectmode='cube',
                camera=dict(eye=dict(x=1.3, y=1.3, z=1.1))
            )
        )
        
        return fig

def main():
    st.title("🌐 안정적인 MeshGraphNets 시뮬레이터")
    st.markdown("**완전히 안정적인 메시 기반 물리 시뮬레이션**")
    
    # 시뮬레이터 초기화
    if 'stable_simulator' not in st.session_state:
        st.session_state.stable_simulator = StableMeshSimulator()
    
    simulator = st.session_state.stable_simulator
    
    # 컨트롤
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("🎛️ 제어")
        
        # 파라미터
        force_magnitude = st.slider("힘 크기 (N)", 10, 500, 100)
        force_position = st.selectbox("위치", ["중앙", "모서리", "가장자리"])
        total_steps = st.slider("총 스텝", 30, 100, 50)
        
        # 세션 상태 초기화
        if 'stable_running' not in st.session_state:
            st.session_state.stable_running = False
        if 'stable_step' not in st.session_state:
            st.session_state.stable_step = 0
        
        # 컨트롤 버튼
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🚀 시작", type="primary"):
                st.session_state.stable_running = True
                st.session_state.stable_step = 0
        
        with col_b:
            if st.button("⏹️ 정지"):
                st.session_state.stable_running = False
        
        # 메시 정보
        st.subheader("📊 메시 정보")
        st.metric("노드 수", len(simulator.nodes))
        st.metric("셀 수", len(simulator.cells))
        
        # 현재 상태
        if st.session_state.stable_running:
            st.success(f"▶️ 실행 중 ({st.session_state.stable_step}/{total_steps})")
        else:
            st.info("⏸️ 정지됨")
    
    with col2:
        st.subheader("📊 시뮬레이션")
        
        # 애니메이션 실행
        if st.session_state.stable_running and st.session_state.stable_step < total_steps:
            # 현재 스텝 실행
            step = st.session_state.stable_step
            time_progress = step / total_steps if total_steps > 0 else 0
            
            force_params = {
                'magnitude': force_magnitude,
                'position': force_position
            }
            
            # 물리 계산
            positions, stress = simulator.compute_deformation(force_params, time_progress)
            
            # 시각화
            fig = simulator.create_visualization(
                positions, stress, step, total_steps, force_params
            )
            
            st.plotly_chart(fig, width='stretch', key=f"stable_{step}")
            
            # 메트릭
            col_1, col_2, col_3 = st.columns(3)
            with col_1:
                st.metric("진행률", f"{time_progress*100:.1f}%")
            with col_2:
                st.metric("최대 변형", f"{np.max(np.abs(positions[:, 2])):.4f} m")
            with col_3:
                st.metric("최대 응력", f"{np.max(stress)/1e6:.1f} MPa")
            
            # 다음 스텝으로 진행
            time.sleep(0.1)  # 애니메이션 속도
            st.session_state.stable_step += 1
            
            # 자동 리런 (Streamlit의 안정적인 방법)
            if st.session_state.stable_step < total_steps:
                st.rerun()
            else:
                st.session_state.stable_running = False
                st.success("✅ 시뮬레이션 완료!")
        
        elif not st.session_state.stable_running:
            # 정적 결과 또는 대기 상태
            if st.button("📷 스냅샷 보기"):
                force_params = {
                    'magnitude': force_magnitude,
                    'position': force_position
                }
                
                final_positions, final_stress = simulator.compute_deformation(force_params, 1.0)
                fig_final = simulator.create_visualization(
                    final_positions, final_stress, total_steps, total_steps, force_params
                )
                
                st.plotly_chart(fig_final, width='stretch', key="stable_final")
                
                # 통계
                col_1, col_2, col_3 = st.columns(3)
                with col_1:
                    st.metric("최대 변형", f"{np.max(np.abs(final_positions[:, 2])):.4f} m")
                with col_2:
                    st.metric("평균 변형", f"{np.mean(np.abs(final_positions[:, 2])):.4f} m")
                with col_3:
                    st.metric("최대 응력", f"{np.max(final_stress)/1e6:.1f} MPa")
        
        else:
            st.info("시뮬레이션 완료! 🎉")

if __name__ == "__main__":
    main()