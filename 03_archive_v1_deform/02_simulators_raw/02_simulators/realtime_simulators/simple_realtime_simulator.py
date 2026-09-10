import streamlit as st
import numpy as np
import plotly.graph_objects as go
import time

# 페이지 설정 
st.set_page_config(
    page_title="🔥 초간단 실시간 시뮬레이터",
    page_icon="🔥",
    layout="wide"
)

def calculate_deformation(X, Y, force, position, progress):
    """간단한 변형 계산"""
    positions = {
        "중앙": (0, 0),
        "모서리": (0.8, 0.8), 
        "가장자리": (0, 0.8)
    }
    
    cx, cy = positions.get(position, (0, 0))
    distances = np.sqrt((X - cx)**2 + (Y - cy)**2)
    
    # 진행률에 따른 변형
    current_force = force * progress
    Z = -current_force * 0.002 * np.exp(-distances * 2)
    
    # 경계 고정
    boundary = (np.abs(X) > 0.9) | (np.abs(Y) > 0.9)
    Z[boundary] = 0
    
    return Z, current_force

def create_simple_plot(X, Y, Z, current_force, max_force, progress, step, total_steps):
    """간단한 3D 플롯"""
    fig = go.Figure()
    
    # Surface plot (colorbar 설정 최소화)
    fig.add_trace(go.Surface(
        x=X, y=Y, z=Z,
        colorscale='RdYlBu_r',
        showscale=True,
        name='변형'
    ))
    
    # 레이아웃
    fig.update_layout(
        title=f"🔥 실시간 변형 - Step {step}/{total_steps} ({progress*100:.1f}%)<br>힘: {current_force:.1f}N / {max_force:.1f}N",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y", 
            zaxis_title="변형",
            aspectmode='cube'
        ),
        height=500
    )
    
    return fig

def main():
    st.title("🔥 초간단 실시간 변형 시뮬레이터")
    st.markdown("**에러 없는 안정적인 시뮬레이션**")
    
    # 간단한 컨트롤
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("🎛️ 제어")
        force = st.slider("힘 (N)", 10, 500, 100)
        position = st.selectbox("위치", ["중앙", "모서리", "가장자리"])
        steps = st.slider("단계 수", 20, 100, 50)
        speed = st.slider("속도", 0.02, 0.2, 0.05)
        
        # 시작 버튼
        start = st.button("🚀 시작", type="primary")
        stop = st.button("⏹️ 정지")
        
        # 세션 상태
        if 'simple_running' not in st.session_state:
            st.session_state.simple_running = False
        
        if start:
            st.session_state.simple_running = True
        if stop:
            st.session_state.simple_running = False
    
    with col2:
        st.subheader("📊 시뮬레이션")
        
        # 메시 생성 
        x = np.linspace(-1, 1, 30)
        y = np.linspace(-1, 1, 30)
        X, Y = np.meshgrid(x, y)
        
        # 애니메이션 실행
        if st.session_state.simple_running:
            plot_container = st.empty()
            progress_container = st.empty()
            
            for step in range(steps + 1):
                if not st.session_state.simple_running:
                    break
                
                progress = step / steps
                Z, current_force = calculate_deformation(X, Y, force, position, progress)
                
                # 플롯 생성 (unique key 사용)
                fig = create_simple_plot(X, Y, Z, current_force, force, progress, step, steps)
                plot_container.plotly_chart(fig, width='stretch', key=f"simple_{step}")
                
                # 진행률
                progress_container.progress(progress, f"진행률: {progress*100:.1f}%")
                
                time.sleep(speed)
            
            if st.session_state.simple_running:
                st.session_state.simple_running = False
                st.success("✅ 완료!")
        
        else:
            # 정적 결과
            if st.button("📷 스냅샷"):
                Z_final, force_final = calculate_deformation(X, Y, force, position, 1.0)
                fig_final = create_simple_plot(X, Y, Z_final, force_final, force, 1.0, steps, steps)
                st.plotly_chart(fig_final, width='stretch', key="snapshot")
                
                # 통계
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("최대 변형", f"{np.max(np.abs(Z_final)):.4f} m")
                with col2:
                    st.metric("평균 변형", f"{np.mean(np.abs(Z_final)):.4f} m")
                with col3:
                    st.metric("적용 힘", f"{force:.0f} N")

if __name__ == "__main__":
    main()