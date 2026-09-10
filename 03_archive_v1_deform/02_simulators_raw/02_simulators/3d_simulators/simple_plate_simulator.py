import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import os

# 페이지 설정
st.set_page_config(
    page_title="PINN Deforming Plate Simulator",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

def generate_mesh_points(nx=20, ny=20):
    """판 메시 포인트를 생성합니다."""
    x = np.linspace(-1, 1, nx)
    y = np.linspace(-1, 1, ny)
    X, Y = np.meshgrid(x, y)
    
    # 초기 Z 값 (평평한 판)
    Z = np.zeros_like(X)
    
    # 3D 포인트로 변환
    points = np.stack([X.flatten(), Y.flatten(), Z.flatten()], axis=1)
    return points, X, Y, Z

def simulate_plate_deformation(mesh_points, force_magnitude, force_position):
    """물리 기반 판 변형 시뮬레이션"""
    deformed_points = mesh_points.copy()
    
    # 힘 적용 중심점 설정
    if force_position == "Center":
        center_x, center_y = 0.0, 0.0
    elif force_position == "Corner":
        center_x, center_y = 0.8, 0.8
    elif force_position == "Edge":
        center_x, center_y = 0.0, 0.8
    else:
        center_x, center_y = 0.0, 0.0
    
    # 각 점에서 힘 적용점까지의 거리 계산
    distances = np.sqrt((mesh_points[:, 0] - center_x)**2 + (mesh_points[:, 1] - center_y)**2)
    
    # 거리에 따른 변형 계산 (가우시안 분포 + 물리적 감쇠)
    max_distance = np.max(distances)
    normalized_distances = distances / max_distance if max_distance > 0 else distances
    
    # 물리 기반 변형 공식
    # - 중심에서 최대 변형
    # - 거리에 따라 지수적 감소
    # - 경계에서 고정 (실제 고정단 조건)
    
    # 경계 조건: 가장자리는 고정
    boundary_mask = (np.abs(mesh_points[:, 0]) < 0.95) & (np.abs(mesh_points[:, 1]) < 0.95)
    
    # Z 방향 변형 (아래쪽으로)
    deformation_z = np.zeros_like(distances)
    deformation_z[boundary_mask] = -force_magnitude * 0.002 * np.exp(-normalized_distances[boundary_mask] * 2.5)
    
    # X, Y 방향 변형 (힘 방향으로 약간 이동)
    force_direction_x = (mesh_points[:, 0] - center_x) / (distances + 1e-6)
    force_direction_y = (mesh_points[:, 1] - center_y) / (distances + 1e-6)
    
    deformation_x = force_direction_x * force_magnitude * 0.0005 * np.exp(-normalized_distances * 3)
    deformation_y = force_direction_y * force_magnitude * 0.0005 * np.exp(-normalized_distances * 3)
    
    # 경계에서는 X, Y 변형도 제한
    deformation_x[~boundary_mask] *= 0.1
    deformation_y[~boundary_mask] *= 0.1
    
    # 변형 적용
    deformed_points[:, 0] = mesh_points[:, 0] + deformation_x
    deformed_points[:, 1] = mesh_points[:, 1] + deformation_y
    deformed_points[:, 2] = mesh_points[:, 2] + deformation_z
    
    return deformed_points

def create_3d_visualization(original_points, deformed_points, X, Y, force_position):
    """3D 시각화를 생성합니다."""
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'scene'}, {'type': 'scene'}]],
        subplot_titles=('원본 판', '변형된 판'),
        horizontal_spacing=0.1
    )
    
    # 원본 메시
    Z_orig = original_points[:, 2].reshape(X.shape)
    fig.add_trace(
        go.Surface(
            x=X, y=Y, z=Z_orig,
            colorscale='Blues',
            name='Original',
            showscale=False,
            opacity=0.8
        ),
        row=1, col=1
    )
    
    # 변형된 메시
    X_def = deformed_points[:, 0].reshape(X.shape)
    Y_def = deformed_points[:, 1].reshape(X.shape)
    Z_def = deformed_points[:, 2].reshape(X.shape)
    
    fig.add_trace(
        go.Surface(
            x=X_def, y=Y_def, z=Z_def,
            colorscale='Reds',
            name='Deformed',
            colorbar=dict(title="변형량 (m)", x=1.1)
        ),
        row=1, col=2
    )
    
    # 힘 적용점 표시
    force_positions = {
        "Center": (0.0, 0.0, 0.01),
        "Corner": (0.8, 0.8, 0.01),
        "Edge": (0.0, 0.8, 0.01)
    }
    
    if force_position in force_positions:
        fx, fy, fz = force_positions[force_position]
        
        # 원본에 힘 적용점 표시
        fig.add_trace(
            go.Scatter3d(
                x=[fx], y=[fy], z=[fz],
                mode='markers',
                marker=dict(size=10, color='red', symbol='diamond'),
                name='Force Point',
                showlegend=False
            ),
            row=1, col=1
        )
        
        # 변형된 메시에도 힘 적용점 표시
        fig.add_trace(
            go.Scatter3d(
                x=[fx], y=[fy], z=[fz],
                mode='markers',
                marker=dict(size=10, color='red', symbol='diamond'),
                name='Force Point',
                showlegend=False
            ),
            row=1, col=2
        )
    
    # 레이아웃 설정
    fig.update_layout(
        title="물리 기반 판 변형 시뮬레이션",
        scene=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)",
            zaxis_title="Z (m)",
            aspectmode='cube',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
        ),
        scene2=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)", 
            zaxis_title="Z (m)",
            aspectmode='cube',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
        ),
        height=600,
        showlegend=True
    )
    
    return fig

def create_deformation_analysis(deformed_points, X, Y):
    """변형 분석 차트들을 생성합니다."""
    Z_deformation = deformed_points[:, 2].reshape(X.shape)
    
    # 히트맵
    fig_heatmap = go.Figure(data=go.Heatmap(
        z=Z_deformation,
        x=X[0, :],
        y=Y[:, 0],
        colorscale='RdBu',
        colorbar=dict(title="Z 변형량 (m)")
    ))
    
    fig_heatmap.update_layout(
        title="Z 방향 변형량 분포",
        xaxis_title="X 위치 (m)",
        yaxis_title="Y 위치 (m)",
        height=400
    )
    
    # 3D 변형 벡터 크기
    deformation_magnitude = np.sqrt(
        np.sum((deformed_points - np.column_stack([X.flatten(), Y.flatten(), np.zeros(X.size)]))**2, axis=1)
    )
    
    # 변형 히스토그램
    fig_hist = go.Figure(data=[go.Histogram(
        x=deformation_magnitude,
        nbinsx=30,
        name="변형 분포"
    )])
    
    fig_hist.update_layout(
        title="변형량 분포 히스토그램",
        xaxis_title="변형량 (m)",
        yaxis_title="빈도",
        height=300
    )
    
    return fig_heatmap, fig_hist

def main():
    # 제목
    st.title("🔬 물리 기반 판 변형 시뮬레이터")
    st.markdown("---")
    
    # 시뮬레이터 정보
    st.info("📌 이 시뮬레이터는 물리 기반 모델을 사용하여 판의 변형을 실시간으로 시뮬레이션합니다.")
    
    # 사이드바 - 시뮬레이션 파라미터
    st.sidebar.header("🎛️ 시뮬레이션 설정")
    
    # 힘 설정
    force_magnitude = st.sidebar.slider(
        "적용 힘 크기 (N)",
        min_value=0.0,
        max_value=100.0,
        value=50.0,
        step=1.0,
        help="판에 적용할 힘의 크기를 설정합니다."
    )
    
    force_position = st.sidebar.selectbox(
        "힘 적용 위치",
        ["Center", "Corner", "Edge"],
        help="힘을 적용할 위치를 선택합니다."
    )
    
    # 메시 해상도
    mesh_resolution = st.sidebar.slider(
        "메시 해상도",
        min_value=10,
        max_value=40,
        value=20,
        step=5,
        help="메시의 해상도를 설정합니다. 높을수록 정밀하지만 느려집니다."
    )
    
    # 실시간 업데이트 옵션
    auto_update = st.sidebar.checkbox("실시간 업데이트", value=True)
    
    # 시뮬레이션 실행
    run_simulation = auto_update or st.sidebar.button("🚀 시뮬레이션 실행", type="primary")
    
    if run_simulation:
        with st.spinner("시뮬레이션 진행 중..."):
            # 메시 생성
            mesh_points, X, Y, Z = generate_mesh_points(mesh_resolution, mesh_resolution)
            
            # 변형 시뮬레이션
            deformed_points = simulate_plate_deformation(
                mesh_points, force_magnitude, force_position
            )
            
            # 3D 시각화 생성
            fig_3d = create_3d_visualization(mesh_points, deformed_points, X, Y, force_position)
            st.plotly_chart(fig, width='stretch')
            
            # 결과 요약
            st.subheader("📊 시뮬레이션 결과")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                max_deformation = np.max(np.abs(deformed_points[:, 2]))
                st.metric("최대 Z 변형", f"{max_deformation:.6f} m")
            
            with col2:
                avg_deformation = np.mean(np.abs(deformed_points[:, 2]))
                st.metric("평균 Z 변형", f"{avg_deformation:.6f} m")
            
            with col3:
                total_deformation = np.sqrt(np.sum((deformed_points - mesh_points)**2, axis=1))
                max_total_def = np.max(total_deformation)
                st.metric("최대 총 변형", f"{max_total_def:.6f} m")
            
            with col4:
                st.metric("적용된 힘", f"{force_magnitude} N")
            
            # 상세 분석
            st.subheader("🔍 상세 분석")
            
            col_left, col_right = st.columns(2)
            
            with col_left:
                fig_heatmap, fig_hist = create_deformation_analysis(deformed_points, X, Y)
                st.plotly_chart(fig_heatmap, use_container_width=True)
            
            with col_right:
                st.plotly_chart(fig_hist, use_container_width=True)
                
                # 변형 통계
                st.markdown("**변형 통계:**")
                st.text(f"표준편차: {np.std(deformed_points[:, 2]):.6f} m")
                st.text(f"최소값: {np.min(deformed_points[:, 2]):.6f} m")
                st.text(f"최대값: {np.max(deformed_points[:, 2]):.6f} m")
    
    # 정보 섹션
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ℹ️ 사용법")
    st.sidebar.markdown("""
    **단계별 사용법:**
    1. 힘의 크기 설정 (0-100N)
    2. 힘 적용 위치 선택
    3. 메시 해상도 조정
    4. 실시간 업데이트 활성화 또는 수동 실행
    
    **힘 적용 위치:**
    - **Center**: 판 중앙
    - **Corner**: 판 모서리
    - **Edge**: 판 가장자리 중앙
    
    **결과 해석:**
    - 빨간색: 변형된 판
    - 파란색: 원본 판  
    - 빨간 다이아몬드: 힘 적용점
    """)
    
    st.sidebar.markdown("### 🔧 기술 정보")
    st.sidebar.markdown("""
    - **물리 모델**: 탄성 변형 이론
    - **경계 조건**: 가장자리 고정
    - **변형 함수**: 가우시안 감쇠
    - **시각화**: Plotly 3D
    """)

if __name__ == "__main__":
    main()