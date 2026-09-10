import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import asyncio

# 페이지 설정
st.set_page_config(
    page_title="고급 실시간 변형 시뮬레이터",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

def create_wave_deformation(X, Y, force_magnitude, force_position, time_step, wave_params):
    """파동 형태의 변형을 생성합니다."""
    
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
    
    # 시간에 따른 파동 효과
    wave_speed = wave_params['speed']
    frequency = wave_params['frequency']
    decay = wave_params['decay']
    
    # 파동 방정식: A * sin(2π*f*t - k*r) * exp(-decay*r)
    wave_amplitude = force_magnitude * 0.001
    wave_number = 2 * np.pi * frequency / wave_speed
    
    # 시간에 따른 파동 전파
    phase = 2 * np.pi * frequency * time_step - wave_number * distances
    envelope = np.exp(-decay * distances)
    
    # Z 방향 변형 (파동 형태)
    Z = -wave_amplitude * np.sin(phase) * envelope
    
    # 경계 조건 (가장자리 고정)
    boundary_mask = (np.abs(X) > 0.9) | (np.abs(Y) > 0.9)
    Z[boundary_mask] = 0
    
    # 응력 계산 (변형률에 비례)
    stress = np.abs(Z) * 70e9 / (1 - 0.33**2)  # 기본 재료 특성
    
    return Z, stress, envelope

def create_impact_deformation(X, Y, force_magnitude, force_position, time_step, impact_params):
    """충격 형태의 변형을 생성합니다."""
    
    positions = {
        "중앙": (0, 0),
        "모서리": (0.8, 0.8),
        "가장자리": (0, 0.8),
        "좌하": (-0.5, -0.5),
        "우상": (0.5, 0.5)
    }
    
    cx, cy = positions.get(force_position, (0, 0))
    distances = np.sqrt((X - cx)**2 + (Y - cy)**2)
    
    # 충격 파라미터
    impact_radius = impact_params['radius']
    spread_speed = impact_params['spread_speed']
    intensity = impact_params['intensity']
    
    # 시간에 따른 충격 전파
    current_radius = spread_speed * time_step
    
    # 충격 영향 범위
    impact_mask = distances <= current_radius
    falloff = np.exp(-(distances - current_radius)**2 / (2 * impact_radius**2))
    
    # 변형 계산
    Z = np.zeros_like(X)
    Z[impact_mask] = -force_magnitude * intensity * falloff[impact_mask] * (1 - time_step * 0.1)
    
    # 경계 조건
    boundary_mask = (np.abs(X) > 0.9) | (np.abs(Y) > 0.9)
    Z[boundary_mask] = 0
    
    # 응력 계산
    stress = np.abs(Z) * 70e9 / (1 - 0.33**2)
    
    return Z, stress, current_radius

def create_multi_source_deformation(X, Y, forces, time_step, material_props):
    """다중 소스 변형을 생성합니다."""
    
    Z_total = np.zeros_like(X)
    stress_total = np.zeros_like(X)
    
    for i, force_info in enumerate(forces):
        magnitude = force_info['magnitude']
        position = force_info['position']  # (x, y) 좌표
        phase_offset = force_info.get('phase_offset', 0)
        
        cx, cy = position
        distances = np.sqrt((X - cx)**2 + (Y - cy)**2)
        
        # 각 소스의 기여도 계산
        phase = 2 * np.pi * 0.5 * (time_step + phase_offset)
        amplitude = magnitude * 0.001 * np.sin(phase)
        envelope = np.exp(-2 * distances)
        
        Z_source = -amplitude * envelope
        
        # 경계 조건
        boundary_mask = (np.abs(X) > 0.9) | (np.abs(Y) > 0.9)
        Z_source[boundary_mask] = 0
        
        Z_total += Z_source
    
    # 총 응력 계산
    stress_total = np.abs(Z_total) * material_props['young_modulus'] / (1 - material_props['poisson_ratio']**2)
    
    return Z_total, stress_total

def create_advanced_plot(X, Y, Z, stress, time_step, mode, extra_info=None):
    """고급 3D 플롯을 생성합니다."""
    
    fig = make_subplots(
        rows=2, cols=2,
        specs=[
            [{'type': 'scene'}, {'type': 'scene'}],
            [{'type': 'xy'}, {'type': 'xy'}]
        ],
        subplot_titles=(
            f'3D 변형 (t={time_step:.2f}s)',
            f'응력 분포 (t={time_step:.2f}s)', 
            '시간별 최대 변형',
            '에너지 분포'
        ),
        vertical_spacing=0.08,
        horizontal_spacing=0.05,
        row_heights=[0.7, 0.3]
    )
    
    # 3D 변형 시각화
    fig.add_trace(
        go.Surface(
            x=X, y=Y, z=Z,
            colorscale='RdYlBu_r',
            name='변형',
            showscale=True,
            colorbar=dict(title="변형량 (m)", x=0.45, len=0.6)
        ),
        row=1, col=1
    )
    
    # 응력 분포 시각화
    fig.add_trace(
        go.Surface(
            x=X, y=Y, z=Z,
            surfacecolor=stress,
            colorscale='Hot',
            name='응력',
            showscale=True,
            colorbar=dict(title="응력 (Pa)", x=1.02, len=0.6)
        ),
        row=1, col=2
    )
    
    # 시간별 데이터 (예시)
    if extra_info and 'time_history' in extra_info:
        time_history = extra_info['time_history']
        fig.add_trace(
            go.Scatter(
                x=time_history['time'],
                y=time_history['max_deformation'],
                mode='lines+markers',
                name='최대 변형',
                line=dict(color='blue', width=2)
            ),
            row=2, col=1
        )
    
    # 에너지 분포 (2D 히트맵)
    energy = stress * np.abs(Z)  # 변형 에너지 근사
    fig.add_trace(
        go.Heatmap(
            x=X[0, :], y=Y[:, 0], z=energy,
            colorscale='Viridis',
            name='에너지 밀도',
            colorbar=dict(title="에너지 (J/m³)", x=1.05, len=0.25, y=0.15)
        ),
        row=2, col=2
    )
    
    # 레이아웃 업데이트
    fig.update_layout(
        title=f"고급 실시간 변형 분석 - {mode} 모드 (t={time_step:.2f}s)",
        height=800,
        scene=dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="변형량 (m)",
            aspectmode='cube', camera=dict(eye=dict(x=1.2, y=1.2, z=1.2))
        ),
        scene2=dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="변형량 (m)",
            aspectmode='cube', camera=dict(eye=dict(x=1.2, y=1.2, z=1.2))
        )
    )
    
    # 개별 서브플롯 축 제목 설정
    fig.update_xaxes(title_text="시간 (s)", row=2, col=1)
    fig.update_yaxes(title_text="최대 변형 (m)", row=2, col=1)
    fig.update_xaxes(title_text="X (m)", row=2, col=2)
    fig.update_yaxes(title_text="Y (m)", row=2, col=2)
    
    return fig

def main():
    st.title("⚡ 고급 실시간 변형 시뮬레이터")
    st.markdown("다양한 물리 현상을 실시간으로 시뮬레이션합니다!")
    
    # 사이드바 컨트롤
    st.sidebar.header("🎛️ 고급 제어")
    
    # 시뮬레이션 모드 선택
    simulation_mode = st.sidebar.selectbox(
        "시뮬레이션 모드",
        ["파동 전파", "충격 전파", "다중 소스", "사용자 정의"]
    )
    
    # 기본 파라미터
    force_magnitude = st.sidebar.slider("힘의 크기 (N)", 1.0, 1000.0, 200.0)
    
    if simulation_mode != "다중 소스":
        force_position = st.sidebar.selectbox(
            "힘 적용 위치", 
            ["중앙", "모서리", "가장자리", "좌하", "우상"]
        )
    
    # 모드별 설정
    if simulation_mode == "파동 전파":
        st.sidebar.subheader("🌊 파동 설정")
        wave_speed = st.sidebar.slider("파동 속도", 0.1, 5.0, 1.0)
        frequency = st.sidebar.slider("주파수", 0.1, 2.0, 0.5)
        decay = st.sidebar.slider("감쇠율", 0.1, 5.0, 1.0)
        
        wave_params = {
            'speed': wave_speed,
            'frequency': frequency,
            'decay': decay
        }
        
    elif simulation_mode == "충격 전파":
        st.sidebar.subheader("💥 충격 설정")
        impact_radius = st.sidebar.slider("충격 반경", 0.1, 1.0, 0.3)
        spread_speed = st.sidebar.slider("전파 속도", 0.1, 3.0, 1.0)
        intensity = st.sidebar.slider("강도", 0.1, 2.0, 1.0)
        
        impact_params = {
            'radius': impact_radius,
            'spread_speed': spread_speed,
            'intensity': intensity
        }
        
    elif simulation_mode == "다중 소스":
        st.sidebar.subheader("🎯 다중 소스 설정")
        num_sources = st.sidebar.slider("소스 개수", 2, 5, 3)
        
        forces = []
        for i in range(num_sources):
            st.sidebar.write(f"소스 {i+1}")
            mag = st.sidebar.slider(f"크기 {i+1}", 50.0, 500.0, 200.0, key=f"mag_{i}")
            x_pos = st.sidebar.slider(f"X 위치 {i+1}", -0.8, 0.8, 0.0, key=f"x_{i}")
            y_pos = st.sidebar.slider(f"Y 위치 {i+1}", -0.8, 0.8, 0.0, key=f"y_{i}")
            phase = st.sidebar.slider(f"위상 {i+1}", 0.0, 2.0, i*0.5, key=f"phase_{i}")
            
            forces.append({
                'magnitude': mag,
                'position': (x_pos, y_pos),
                'phase_offset': phase
            })
    
    # 애니메이션 설정
    st.sidebar.subheader("⚡ 고급 애니메이션")
    total_time = st.sidebar.slider("총 시간 (초)", 1.0, 10.0, 5.0)
    fps = st.sidebar.slider("FPS", 10, 60, 30)
    time_steps = int(total_time * fps)
    
    # 재료 특성
    material_props = {
        'young_modulus': 70e9,
        'poisson_ratio': 0.33
    }
    
    # 메시 생성
    resolution = 50
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution) 
    X, Y = np.meshgrid(x, y)
    
    # 컨트롤 버튼
    col1, col2, col3 = st.columns(3)
    with col1:
        start_sim = st.button("🚀 고급 시뮬레이션 시작", type="primary")
    with col2:
        pause_sim = st.button("⏸️ 일시정지")
    with col3:
        reset_sim = st.button("🔄 리셋")
    
    # 시뮬레이션 실행
    if start_sim:
        st.subheader(f"⚡ {simulation_mode} 시뮬레이션 진행 중...")
        
        # 컨테이너 생성
        plot_container = st.empty()
        progress_container = st.empty()
        metrics_container = st.empty()
        
        # 시간 히스토리 저장
        time_history = {
            'time': [],
            'max_deformation': [],
            'max_stress': [],
            'total_energy': []
        }
        
        # 애니메이션 루프
        for step in range(time_steps):
            current_time = step / fps
            
            # 모드별 계산
            if simulation_mode == "파동 전파":
                Z, stress, envelope = create_wave_deformation(
                    X, Y, force_magnitude, force_position, current_time, wave_params
                )
                extra_info = {'envelope': envelope}
                
            elif simulation_mode == "충격 전파":
                Z, stress, current_radius = create_impact_deformation(
                    X, Y, force_magnitude, force_position, current_time, impact_params
                )
                extra_info = {'current_radius': current_radius}
                
            elif simulation_mode == "다중 소스":
                Z, stress = create_multi_source_deformation(
                    X, Y, forces, current_time, material_props
                )
                extra_info = {}
            
            # 히스토리 업데이트
            time_history['time'].append(current_time)
            time_history['max_deformation'].append(np.max(np.abs(Z)))
            time_history['max_stress'].append(np.max(stress))
            time_history['total_energy'].append(np.sum(stress * np.abs(Z)))
            
            extra_info['time_history'] = time_history
            
            # 플롯 생성 및 표시
            fig = create_advanced_plot(X, Y, Z, stress, current_time, simulation_mode, extra_info)
            plot_container.plotly_chart(fig, width='stretch', key=f"advanced_step_{step}")
            
            # 진행률 표시
            progress = (step + 1) / time_steps
            progress_container.progress(progress)
            
            # 실시간 메트릭
            with metrics_container.container():
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("현재 시간", f"{current_time:.2f}s")
                with col2:
                    st.metric("최대 변형", f"{np.max(np.abs(Z)):.5f}m")
                with col3:
                    st.metric("최대 응력", f"{np.max(stress)/1e6:.2f}MPa")
                with col4:
                    st.metric("진행률", f"{progress*100:.1f}%")
            
            # FPS에 맞춰 속도 조절
            time.sleep(1.0 / fps)
        
        st.success("🎉 고급 시뮬레이션 완료!")

if __name__ == "__main__":
    main()