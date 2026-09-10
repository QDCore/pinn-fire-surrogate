import streamlit as st
import numpy as np
import plotly.graph_objects as go
import time
import asyncio

# 페이지 설정
st.set_page_config(
    page_title="🎯 스마트 실시간 시뮬레이터",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

def calculate_progressive_deformation(X, Y, force_magnitude, force_position, progress_ratio, material_props):
    """진행률에 따른 점진적 변형을 계산합니다."""
    
    # 힘 적용 위치 설정
    positions = {
        "중앙": (0, 0),
        "모서리": (0.8, 0.8),
        "가장자리": (0, 0.8),
        "좌하": (-0.5, -0.5),
        "우상": (0.5, 0.5)
    }
    
    cx, cy = positions.get(force_position, (0, 0))
    
    # 거리 계산
    distances = np.sqrt((X - cx)**2 + (Y - cy)**2)
    
    # 진행률에 따른 힘의 점진적 적용 (S-커브 적용으로 자연스러운 변형)
    # S-커브: 처음엔 천천히, 중간엔 빠르게, 끝엔 다시 천천히
    smooth_progress = 0.5 * (1 + np.tanh(6 * (progress_ratio - 0.5)))
    current_force = force_magnitude * smooth_progress
    
    # 가우시안 변형 (더 현실적인 변형 패턴)
    sigma = material_props['spread_factor']
    base_deformation = np.exp(-(distances**2) / (2 * sigma**2))
    
    # 재료 특성을 반영한 변형
    flexibility_factor = material_props['flexibility']
    Z = -current_force * flexibility_factor * base_deformation
    
    # 경계 조건 (가장자리 고정)
    boundary_mask = (np.abs(X) > 0.9) | (np.abs(Y) > 0.9)
    Z[boundary_mask] = 0
    
    # 응력 계산
    stress = np.abs(Z) * material_props['young_modulus'] / (1 - material_props['poisson_ratio']**2)
    
    return Z, stress, current_force, smooth_progress

def create_smart_plot(X, Y, Z, stress, current_force, max_force, progress, step, total_steps, mode_info):
    """스마트하고 효율적인 3D 플롯을 생성합니다."""
    
    fig = go.Figure()
    
    # 메인 변형 시각화
    fig.add_trace(go.Surface(
        x=X, y=Y, z=Z,
        colorscale='RdYlBu_r',
        name='변형',
        showscale=True,
        colorbar=dict(
            title=dict(text="변형량 (m)", side="right", font=dict(size=12)),
            x=1.02,
            len=0.8
        ),
        hovertemplate="<b>위치</b><br>X: %{x:.3f}m<br>Y: %{y:.3f}m<br>Z: %{z:.6f}m<extra></extra>"
    ))
    
    # 힘 적용점 표시
    if mode_info['show_force_point']:
        fx, fy = mode_info['force_coords']
        fig.add_trace(go.Scatter3d(
            x=[fx], y=[fy], z=[0.01],
            mode='markers',
            marker=dict(
                size=12,
                color='red',
                symbol='diamond',
                line=dict(width=2, color='darkred')
            ),
            name='힘 적용점',
            hovertemplate=f"<b>힘 적용점</b><br>적용력: {current_force:.1f}N<extra></extra>"
        ))
    
    # 레이아웃 설정
    fig.update_layout(
        title=dict(
            text=f"🎯 실시간 변형 진행 - {mode_info['title']}<br>"
                 f"<sub>Step {step}/{total_steps} | 진행률: {progress*100:.1f}% | 힘: {current_force:.1f}N/{max_force:.1f}N</sub>",
            x=0.5,
            font=dict(size=16)
        ),
        scene=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)",
            zaxis_title="변형량 (m)",
            aspectmode='cube',
            camera=dict(
                eye=dict(x=1.3, y=1.3, z=1.1),
                center=dict(x=0, y=0, z=-0.1)
            ),
            bgcolor='rgba(240,240,240,0.1)'
        ),
        height=600,
        margin=dict(l=0, r=0, t=80, b=0),
        showlegend=True,
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor='rgba(255,255,255,0.8)'
        )
    )
    
    return fig

def main():
    st.title("🎯 스마트 실시간 변형 시뮬레이터")
    st.markdown("**안정적이고 효율적인 실시간 애니메이션**으로 변형 과정을 관찰하세요!")
    
    # 사이드바 컨트롤
    st.sidebar.header("🎛️ 시뮬레이션 제어")
    
    # 기본 파라미터
    force_magnitude = st.sidebar.slider("힘의 크기 (N)", 10.0, 1000.0, 200.0, step=10.0)
    force_position = st.sidebar.selectbox(
        "힘 적용 위치", 
        ["중앙", "모서리", "가장자리", "좌하", "우상"]
    )
    
    # 재료 및 시뮬레이션 설정
    st.sidebar.subheader("🔧 재료 & 설정")
    flexibility = st.sidebar.slider("재료 유연성", 0.0001, 0.01, 0.003, format="%.4f")
    spread_factor = st.sidebar.slider("변형 확산 범위", 0.1, 1.0, 0.4)
    young_modulus = st.sidebar.slider("영률 (GPa)", 10.0, 200.0, 70.0) * 1e9
    poisson_ratio = st.sidebar.slider("포아송 비", 0.1, 0.45, 0.33)
    
    # 애니메이션 설정
    st.sidebar.subheader("🎬 애니메이션 설정")
    total_steps = st.sidebar.slider("총 단계 수", 20, 100, 50)
    frame_delay = st.sidebar.slider("프레임 간격 (초)", 0.02, 0.2, 0.05)
    show_force_point = st.sidebar.checkbox("힘 적용점 표시", value=True)
    color_scheme = st.sidebar.selectbox("색상 테마", ["RdYlBu_r", "Viridis", "Plasma", "Turbo", "Hot"])
    
    # 재료 특성 딕셔너리
    material_props = {
        'young_modulus': young_modulus,
        'poisson_ratio': poisson_ratio,
        'flexibility': flexibility,
        'spread_factor': spread_factor
    }
    
    # 메시 생성
    resolution = 40
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # 힘 적용점 좌표
    force_coords_map = {
        "중앙": (0, 0),
        "모서리": (0.8, 0.8),
        "가장자리": (0, 0.8),
        "좌하": (-0.5, -0.5),
        "우상": (0.5, 0.5)
    }
    
    mode_info = {
        'title': f"{force_position} 변형",
        'show_force_point': show_force_point,
        'force_coords': force_coords_map[force_position]
    }
    
    # 세션 상태 초기화
    if 'smart_animation_running' not in st.session_state:
        st.session_state.smart_animation_running = False
    if 'smart_current_step' not in st.session_state:
        st.session_state.smart_current_step = 0
    if 'smart_auto_restart' not in st.session_state:
        st.session_state.smart_auto_restart = False
    
    # 컨트롤 버튼
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        if st.button("🚀 애니메이션 시작", type="primary"):
            st.session_state.smart_animation_running = True
            st.session_state.smart_current_step = 0
    
    with col2:
        if st.button("⏸️ 일시정지"):
            st.session_state.smart_animation_running = False
    
    with col3:
        if st.button("▶️ 재개"):
            st.session_state.smart_animation_running = True
    
    with col4:
        if st.button("🔄 리셋"):
            st.session_state.smart_animation_running = False
            st.session_state.smart_current_step = 0
    
    with col5:
        auto_restart = st.checkbox("자동 반복", value=st.session_state.smart_auto_restart)
        st.session_state.smart_auto_restart = auto_restart
    
    # 메인 컨테이너
    main_container = st.container()
    
    with main_container:
        # 애니메이션 실행
        if st.session_state.smart_animation_running:
            # 플롯 컨테이너
            plot_placeholder = st.empty()
            
            # 메트릭 컨테이너
            metrics_placeholder = st.empty()
            
            # 진행률 바
            progress_placeholder = st.empty()
            
            # 애니메이션 루프
            for step in range(st.session_state.smart_current_step, total_steps + 1):
                if not st.session_state.smart_animation_running:
                    break
                
                # 진행률 계산
                progress_ratio = step / total_steps if total_steps > 0 else 0
                
                # 변형 계산
                Z, stress, current_force, smooth_progress = calculate_progressive_deformation(
                    X, Y, force_magnitude, force_position, progress_ratio, material_props
                )
                
                # 플롯 생성 및 표시
                fig = create_smart_plot(
                    X, Y, Z, stress, current_force, force_magnitude, 
                    progress_ratio, step, total_steps, mode_info
                )
                
                # 색상 테마 적용
                if color_scheme != "RdYlBu_r":
                    fig.data[0].colorscale = color_scheme
                
                plot_placeholder.plotly_chart(fig, width='stretch', key=f"smart_step_{step}")
                
                # 실시간 메트릭 표시
                with metrics_placeholder.container():
                    col1, col2, col3, col4, col5 = st.columns(5)
                    with col1:
                        st.metric("진행률", f"{progress_ratio*100:.1f}%")
                    with col2:
                        st.metric("현재 힘", f"{current_force:.1f}N")
                    with col3:
                        st.metric("최대 변형", f"{np.max(np.abs(Z)):.5f}m")
                    with col4:
                        st.metric("최대 응력", f"{np.max(stress)/1e6:.2f}MPa")
                    with col5:
                        st.metric("단계", f"{step}/{total_steps}")
                
                # 진행률 바 업데이트
                progress_placeholder.progress(progress_ratio, text=f"애니메이션 진행 중... {progress_ratio*100:.1f}%")
                
                # 현재 단계 저장
                st.session_state.smart_current_step = step
                
                # 프레임 딜레이
                time.sleep(frame_delay)
            
            # 애니메이션 완료 처리
            if st.session_state.smart_current_step >= total_steps:
                if st.session_state.smart_auto_restart:
                    st.session_state.smart_current_step = 0
                    progress_placeholder.success("🔄 자동 반복 모드 - 다시 시작합니다!")
                else:
                    st.session_state.smart_animation_running = False
                    progress_placeholder.success("✅ 애니메이션 완료!")
        
        else:
            # 정적 결과 표시
            st.subheader("📊 정적 시뮬레이션 결과")
            
            if st.button("🔍 최종 결과 보기"):
                # 최종 상태 계산
                Z_final, stress_final, force_final, _ = calculate_progressive_deformation(
                    X, Y, force_magnitude, force_position, 1.0, material_props
                )
                
                fig_final = create_smart_plot(
                    X, Y, Z_final, stress_final, force_final, force_magnitude,
                    1.0, total_steps, total_steps, mode_info
                )
                
                if color_scheme != "RdYlBu_r":
                    fig_final.data[0].colorscale = color_scheme
                
                st.plotly_chart(fig_final, width='stretch', key="smart_final_result")
                
                # 최종 통계
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("최대 변형", f"{np.max(np.abs(Z_final)):.5f} m")
                with col2:
                    st.metric("평균 변형", f"{np.mean(np.abs(Z_final)):.5f} m")
                with col3:
                    st.metric("최대 응력", f"{np.max(stress_final)/1e6:.2f} MPa")
                with col4:
                    st.metric("평균 응력", f"{np.mean(stress_final)/1e6:.2f} MPa")
    
    # 하단 정보
    with st.expander("ℹ️ 시뮬레이터 정보"):
        st.markdown("""
        **🎯 스마트 실시간 시뮬레이터 특징:**
        - ✅ **안정적인 애니메이션**: 중복 ID 문제 해결
        - ✅ **스마트 진행**: S-커브 적용으로 자연스러운 변형
        - ✅ **효율적인 렌더링**: 최적화된 플롯 생성
        - ✅ **완전한 제어**: 시작/정지/재개/리셋 기능
        - ✅ **실시간 메트릭**: 모든 중요 수치 실시간 표시
        - ✅ **자동 반복**: 선택적 자동 반복 기능
        """)

if __name__ == "__main__":
    main()