import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import time
import threading

# 페이지 설정
st.set_page_config(
    page_title="실시간 판 변형 시뮬레이터",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

def calculate_deformation_step(X, Y, force_magnitude, force_position, material_props, time_factor=1.0):
    """특정 시간 단계에서의 변형을 계산합니다."""
    
    # 힘 적용 위치 설정
    if force_position == "중앙":
        cx, cy = 0, 0
    elif force_position == "모서리":
        cx, cy = 0.8, 0.8
    elif force_position == "가장자리":
        cx, cy = 0, 0.8
    else:  # 사용자 정의
        cx, cy = 0.3, 0.3
    
    # 거리 계산
    distances = np.sqrt((X - cx)**2 + (Y - cy)**2)
    
    # 시간에 따른 힘의 점진적 적용 (0에서 최대값까지)
    current_force = force_magnitude * time_factor
    
    # 가우시안 변형 (점진적 적용)
    sigma = 0.3
    Z = -current_force * material_props['flexibility'] * np.exp(-(distances**2) / (2 * sigma**2))
    
    # 경계 조건 적용 (가장자리 고정)
    boundary_mask = (np.abs(X) > 0.9) | (np.abs(Y) > 0.9)
    Z[boundary_mask] = 0
    
    # 응력 계산 (간단한 근사)
    stress = np.abs(Z) * material_props['young_modulus'] / (1 - material_props['poisson_ratio']**2)
    
    return Z, stress

def create_animated_plot(X, Y, Z, stress, step, total_steps, force, max_force, color_scale):
    """애니메이션용 3D 플롯을 생성합니다."""
    
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'scene'}, {'type': 'scene'}]],
        subplot_titles=(f'변형 진행도: {step/total_steps*100:.1f}%', f'응력 분포 (힘: {force:.1f}N)'),
        horizontal_spacing=0.05
    )
    
    # 변형 시각화
    fig.add_trace(
        go.Surface(
            x=X, y=Y, z=Z,
            colorscale=color_scale,
            name='변형',
            showscale=True,
            colorbar=dict(title="변형량 (m)", x=0.45, len=0.8)
        ),
        row=1, col=1
    )
    
    # 응력 시각화
    fig.add_trace(
        go.Surface(
            x=X, y=Y, z=Z,
            surfacecolor=stress,
            colorscale='Hot',
            name='응력',
            showscale=True,
            colorbar=dict(title="응력 (Pa)", x=1.02, len=0.8)
        ),
        row=1, col=2
    )
    
    # 레이아웃 설정
    fig.update_layout(
        title=f"실시간 변형 과정 - Step {step}/{total_steps} (진행률: {step/total_steps*100:.1f}%)",
        height=600,
        scene=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)", 
            zaxis_title="변형량 (m)",
            aspectmode='cube',
            camera=dict(eye=dict(x=1.2, y=1.2, z=1.2))
        ),
        scene2=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)",
            zaxis_title="변형량 (m)", 
            aspectmode='cube',
            camera=dict(eye=dict(x=1.2, y=1.2, z=1.2))
        )
    )
    
    return fig

def main():
    st.title("🎬 실시간 판 변형 시뮬레이터")
    st.markdown("시간에 따른 변형 과정을 실시간으로 관찰하세요!")
    
    # 사이드바 컨트롤
    st.sidebar.header("🎛️ 시뮬레이션 제어")
    
    # 기본 파라미터
    force_magnitude = st.sidebar.slider("힘의 크기 (N)", 1.0, 500.0, 100.0)
    force_position = st.sidebar.selectbox(
        "힘 적용 위치", 
        ["중앙", "모서리", "가장자리", "사용자 정의"]
    )
    
    # 재료 특성
    st.sidebar.subheader("🔧 재료 특성")
    young_modulus = st.sidebar.slider("영률 (GPa)", 1.0, 300.0, 70.0) * 1e9
    poisson_ratio = st.sidebar.slider("포아송 비", 0.1, 0.49, 0.33)
    flexibility = st.sidebar.slider("유연성", 0.0001, 0.01, 0.002)
    
    # 애니메이션 설정
    st.sidebar.subheader("🎬 애니메이션 설정")
    animation_steps = st.sidebar.slider("애니메이션 단계", 20, 200, 100)
    animation_speed = st.sidebar.slider("애니메이션 속도 (초)", 0.01, 0.5, 0.05)
    color_scale = st.sidebar.selectbox(
        "색상 테마", 
        ["Viridis", "Plasma", "Blues", "Reds", "RdYlBu", "Turbo"]
    )
    auto_repeat = st.sidebar.checkbox("자동 반복", value=True)
    
    # 메시 생성
    resolution = 40
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # 재료 특성 딕셔너리
    material_props = {
        'young_modulus': young_modulus,
        'poisson_ratio': poisson_ratio,
        'flexibility': flexibility
    }
    
    # 컨트롤 버튼
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        start_animation = st.button("▶️ 애니메이션 시작", type="primary")
    with col2:
        stop_animation = st.button("⏹️ 정지")
    with col3:
        single_step = st.button("📊 단일 결과 보기")
    with col4:
        reset_animation = st.button("🔄 리셋")
    
    # 세션 상태 초기화
    if 'animation_running' not in st.session_state:
        st.session_state.animation_running = False
    if 'animation_step' not in st.session_state:
        st.session_state.animation_step = 0
    
    # 정지 버튼 처리
    if stop_animation:
        st.session_state.animation_running = False
    
    # 리셋 버튼 처리
    if reset_animation:
        st.session_state.animation_running = False
        st.session_state.animation_step = 0
    
    # 단일 결과 보기
    if single_step:
        st.subheader("📊 최종 변형 결과")
        Z_final, stress_final = calculate_deformation_step(
            X, Y, force_magnitude, force_position, material_props, 1.0
        )
        
        fig_final = create_animated_plot(
            X, Y, Z_final, stress_final, 
            animation_steps, animation_steps, 
            force_magnitude, force_magnitude, color_scale
        )
        
        st.plotly_chart(fig_final, width='stretch', key="final_result")
        
        # 통계 정보
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("최대 변형", f"{np.max(np.abs(Z_final)):.4f} m")
        with col2:
            st.metric("평균 변형", f"{np.mean(np.abs(Z_final)):.4f} m")
        with col3:
            st.metric("최대 응력", f"{np.max(stress_final)/1e6:.2f} MPa")
        with col4:
            st.metric("평균 응력", f"{np.mean(stress_final)/1e6:.2f} MPa")
    
    # 애니메이션 실행
    if start_animation or st.session_state.animation_running:
        st.session_state.animation_running = True
        st.subheader("🎬 실시간 변형 과정")
        
        # 애니메이션 컨테이너들
        animation_container = st.empty()
        progress_container = st.empty()
        status_container = st.empty()
        metrics_container = st.empty()
        
        # 진행률 표시
        progress_bar = progress_container.progress(0)
        
        # 애니메이션 루프 (단일 실행)
        if st.session_state.animation_running:
            for step in range(st.session_state.animation_step, animation_steps + 1):
                if not st.session_state.animation_running:
                    break
                
                # 시간 인수 계산 (0에서 1까지)
                time_factor = step / animation_steps if animation_steps > 0 else 0
                
                # 현재 단계의 변형 계산
                Z, stress = calculate_deformation_step(
                    X, Y, force_magnitude, force_position, material_props, time_factor
                )
                
                # 현재 힘 계산
                current_force = force_magnitude * time_factor
                
                # 플롯 생성 및 표시
                fig = create_animated_plot(
                    X, Y, Z, stress, step, animation_steps, 
                    current_force, force_magnitude, color_scale
                )
                
                animation_container.plotly_chart(fig, width='stretch', key=f"animation_step_{step}")
                
                # 진행률 업데이트
                progress = (step + 1) / (animation_steps + 1)
                progress_bar.progress(progress)
                
                # 상태 텍스트 업데이트
                status_container.text(
                    f"진행률: {progress*100:.1f}% | "
                    f"현재 힘: {current_force:.1f}N | "
                    f"단계: {step}/{animation_steps}"
                )
                
                # 실시간 메트릭 업데이트
                with metrics_container.container():
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("현재 최대 변형", f"{np.max(np.abs(Z)):.4f} m")
                    with col2:
                        st.metric("현재 평균 변형", f"{np.mean(np.abs(Z)):.4f} m")
                    with col3:
                        st.metric("현재 최대 응력", f"{np.max(stress)/1e6:.2f} MPa")
                    with col4:
                        st.metric("진행률", f"{progress*100:.1f}%")
                
                # 속도 조절 (더 빠른 응답을 위해 최대값 제한)
                time.sleep(min(animation_speed, 0.1))
                
                # 현재 단계 저장
                st.session_state.animation_step = step
            
            # 애니메이션 완료 처리
            if auto_repeat and st.session_state.animation_running:
                st.session_state.animation_step = 0  # 리셋
                status_container.text("🔄 자동 반복 활성화됨 - 다시 시작하려면 버튼을 클릭하세요")
                time.sleep(0.5)
            else:
                st.session_state.animation_running = False
                status_container.text("✅ 애니메이션 완료!")

if __name__ == "__main__":
    main()