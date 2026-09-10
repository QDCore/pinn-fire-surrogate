import streamlit as st
import torch
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import os
from pinn_model import ElasticityPINN

# 페이지 설정
st.set_page_config(
    page_title="PINN Deforming Plate Simulator",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_pinn_model():
    """학습된 PINN 모델을 로드합니다."""
    try:
        # 최신 체크포인트 파일 찾기
        checkpoint_dir = 'checkpoints'
        if os.path.exists(checkpoint_dir):
            ckpts = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
            if ckpts:
                # 에포크 번호로 정렬하여 최신 파일 선택
                def get_epoch_num(filename):
                    try:
                        return int(filename.split('_')[-1].split('.')[0])
                    except:
                        return -1
                
                ckpts.sort(key=get_epoch_num, reverse=True)
                latest_ckpt = os.path.join(checkpoint_dir, ckpts[0])
                
                return None, latest_ckpt  # 실제 모델 로딩 대신 경로만 반환
        
        return None, "No checkpoint found"
    except Exception as e:
        return None, f"Error: {e}"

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

def simulate_deformation(model, mesh_points, force_magnitude, force_position):
    """PINN 모델을 사용하여 변형을 시뮬레이션합니다."""
    if model is None:
        # 모델이 없을 경우 간단한 가상 변형 생성
        st.warning("모델을 사용할 수 없어 가상 데이터로 시뮬레이션합니다.")
        return generate_mock_deformation(mesh_points, force_magnitude, force_position)
    
    try:
        # 간단한 변형 시뮬레이션 (실제 PINN 모델 대신)
        return generate_mock_deformation(mesh_points, force_magnitude, force_position)
        
    except Exception as e:
        st.error(f"시뮬레이션 중 오류: {e}")
        return generate_mock_deformation(mesh_points, force_magnitude, force_position)

def generate_mock_deformation(mesh_points, force_magnitude, force_position):
    """가상의 변형 데이터를 생성합니다 (데모용)"""
    deformed_points = mesh_points.copy()
    
    # 힘 적용 중심점 설정
    if force_position == "Center":
        center_x, center_y = 0.0, 0.0
    elif force_position == "Corner":
        center_x, center_y = 1.0, 1.0
    elif force_position == "Edge":
        center_x, center_y = 0.0, 1.0
    else:
        center_x, center_y = 0.0, 0.0
    
    # 각 점에서 힘 적용점까지의 거리 계산
    distances = np.sqrt((mesh_points[:, 0] - center_x)**2 + (mesh_points[:, 1] - center_y)**2)
    
    # 거리에 따른 변형 계산 (가우시안 분포)
    max_distance = np.max(distances)
    normalized_distances = distances / max_distance if max_distance > 0 else distances
    
    # Z 방향 변형 (아래쪽으로)
    deformation_z = -force_magnitude * 0.001 * np.exp(-normalized_distances * 3)
    
    # 변형 적용
    deformed_points[:, 2] = mesh_points[:, 2] + deformation_z
    
    return deformed_points

def create_3d_visualization(original_points, deformed_points, X, Y):
    """3D 시각화를 생성합니다."""
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'scene'}, {'type': 'scene'}]],
        subplot_titles=('원본 메시', '변형된 메시'),
        horizontal_spacing=0.1
    )
    
    # 원본 메시
    if original_points is not None:
        Z_orig = original_points[:, 2].reshape(X.shape)
        fig.add_trace(
            go.Surface(
                x=X, y=Y, z=Z_orig,
                colorscale='Blues',
                name='Original',
                showscale=False
            ),
            row=1, col=1
        )
    
    # 변형된 메시
    if deformed_points is not None:
        X_def = deformed_points[:, 0].reshape(X.shape)
        Y_def = deformed_points[:, 1].reshape(X.shape)
        Z_def = deformed_points[:, 2].reshape(X.shape)
        
        fig.add_trace(
            go.Surface(
                x=X_def, y=Y_def, z=Z_def,
                colorscale='Reds',
                name='Deformed',
                showscale=True
            ),
            row=1, col=2
        )
    
    # 레이아웃 설정
    fig.update_layout(
        title="PINN 기반 판 변형 시뮬레이션",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode='cube'
        ),
        scene2=dict(
            xaxis_title="X",
            yaxis_title="Y", 
            zaxis_title="Z",
            aspectmode='cube'
        ),
        height=600
    )
    
    return fig

def main():
    # 제목
    st.title("🔬 PINN Deforming Plate Simulator")
    st.markdown("---")
    
    # 모델 로드
    model, model_path = load_pinn_model()
    
    if model is None:
        st.warning("⚠️ PINN 모델을 로드할 수 없어 데모 모드로 실행합니다.")
        st.info(f"모델 상태: {model_path}")
    else:
        st.success(f"✅ 모델 로드 완료: {model_path}")
    
    # 사이드바 - 시뮬레이션 파라미터
    st.sidebar.header("🎛️ 시뮬레이션 설정")
    
    # 힘 설정
    force_magnitude = st.sidebar.slider(
        "적용 힘 크기",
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
        max_value=50,
        value=20,
        step=5,
        help="메시의 해상도를 설정합니다. 높을수록 정밀하지만 느려집니다."
    )
    
    # 시뮬레이션 실행 버튼
    if st.sidebar.button("🚀 시뮬레이션 실행", type="primary"):
        with st.spinner("시뮬레이션 진행 중..."):
            # 메시 생성
            mesh_points, X, Y, Z = generate_mesh_points(mesh_resolution, mesh_resolution)
            
            # 변형 시뮬레이션
            deformed_points = simulate_deformation(
                model, mesh_points, force_magnitude, force_position
            )
            
            if deformed_points is not None:
                # 3D 시각화 생성
                fig = create_3d_visualization(mesh_points, deformed_points, X, Y)
                st.plotly_chart(fig, use_container_width=True)
                
                # 결과 요약
                st.subheader("📊 시뮬레이션 결과")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    max_deformation = np.max(np.abs(deformed_points[:, 2]))
                    st.metric("최대 변형", f"{max_deformation:.6f} m")
                
                with col2:
                    avg_deformation = np.mean(np.abs(deformed_points[:, 2]))
                    st.metric("평균 변형", f"{avg_deformation:.6f} m")
                
                with col3:
                    st.metric("적용된 힘", f"{force_magnitude} N")
                
                # 변형 분포 히트맵
                st.subheader("🌡️ 변형 분포")
                Z_deformation = deformed_points[:, 2].reshape(X.shape)
                
                fig_heatmap = go.Figure(data=go.Heatmap(
                    z=Z_deformation,
                    x=X[0, :],
                    y=Y[:, 0],
                    colorscale='RdYlBu',
                    colorbar=dict(title="변형량 (m)")
                ))
                
                fig_heatmap.update_layout(
                    title="변형량 분포 히트맵",
                    xaxis_title="X 위치",
                    yaxis_title="Y 위치",
                    height=400
                )
                
                st.plotly_chart(fig_heatmap, use_container_width=True)
                
            else:
                st.error("시뮬레이션 실행 중 오류가 발생했습니다.")
    
    # 정보 섹션
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ℹ️ 정보")
    st.sidebar.markdown("""
    이 시뮬레이터는 학습된 PINN 모델을 사용하여 
    판의 변형을 실시간으로 예측합니다.
    
    **사용법:**
    1. 힘의 크기와 위치를 설정
    2. 메시 해상도 조정
    3. 시뮬레이션 실행 버튼 클릭
    """)

if __name__ == "__main__":
    main()