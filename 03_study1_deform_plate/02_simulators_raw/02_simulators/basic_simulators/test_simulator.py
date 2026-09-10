import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 페이지 설정
st.set_page_config(
    page_title="Test Simulator",
    page_icon="🔬",
    layout="wide"
)

def main():
    st.title("🔬 테스트 시뮬레이터")
    st.write("시뮬레이터가 정상적으로 로드되었습니다!")
    
    # 사이드바
    st.sidebar.header("컨트롤")
    force = st.sidebar.slider("힘 크기", 0.0, 100.0, 50.0)
    position = st.sidebar.selectbox("위치", ["Center", "Corner", "Edge"])
    
    # 간단한 3D 플롯 테스트
    if st.sidebar.button("시뮬레이션 실행"):
        with st.spinner("시뮬레이션 진행 중..."):
            # 간단한 메시 생성
            x = np.linspace(-1, 1, 20)
            y = np.linspace(-1, 1, 20)
            X, Y = np.meshgrid(x, y)
            
            # 간단한 변형 계산
            if position == "Center":
                cx, cy = 0, 0
            elif position == "Corner":
                cx, cy = 0.8, 0.8
            else:
                cx, cy = 0, 0.8
                
            distances = np.sqrt((X - cx)**2 + (Y - cy)**2)
            Z = -force * 0.01 * np.exp(-distances * 2)
            
            # 3D 시각화
            fig = go.Figure()
            fig.add_trace(go.Surface(
                x=X, y=Y, z=Z,
                colorscale='Viridis',
                name='변형된 판'
            ))
            
            fig.update_layout(
                title=f"변형 시뮬레이션 (힘: {force}N, 위치: {position})",
                scene=dict(
                    xaxis_title="X",
                    yaxis_title="Y",
                    zaxis_title="Z",
                    aspectmode='cube'
                ),
                height=600
            )
            
            st.plotly_chart(fig, width='stretch')
            
            # 결과 표시
            st.success("시뮬레이션 완료!")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("최대 변형", f"{np.max(np.abs(Z)):.4f} m")
            with col2:
                st.metric("평균 변형", f"{np.mean(np.abs(Z)):.4f} m")
            with col3:
                st.metric("적용 힘", f"{force} N")

if __name__ == "__main__":
    main()