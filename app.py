import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
import numpy as np
import plotly.graph_objects as go


# --------------------------------------------------
# Import fixed predictor
# --------------------------------------------------

# Use backward-compatible predictor
sys.path.insert(0, str(Path(__file__).parent / "src" / "inference"))

from inference.predictor import SleepStagePredictor
from src.utils.config_loader import load_config


# --------------------------------------------------
# Utils
# --------------------------------------------------

def list_available_models(model_dir="models"):
    if not os.path.exists(model_dir):
        return []
    return sorted([
        f.replace(".pt", "")
        for f in os.listdir(model_dir)
        if f.endswith(".pt")
    ])


def rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    """Rolling std matching training implementation"""
    out = np.zeros_like(x, dtype=np.float32)
    for i in range(len(x)):
        start = max(0, i - window + 1)
        w = x[start:i + 1]
        out[i] = np.std(w) if len(w) > 1 else 0.0
    return out


# --------------------------------------------------
# Page config
# --------------------------------------------------

st.set_page_config(
    page_title="Sleep Stage Predictor",
    page_icon="😴",
    layout="wide"
)


# --------------------------------------------------
# CSS
# --------------------------------------------------

st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    font-weight: bold;
    color: #4A90E2;
    text-align: center;
    margin-bottom: 2rem;
}
.stage-box {
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    font-size: 1.5rem;
    font-weight: bold;
    margin: 20px 0;
}
.wake { background-color: #FFE5B4; color: #333; }
.nrem { background-color: #B4D7FF; color: #333; }
.rem { background-color: #9B59B6; color: white; }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown('<div class="main-header">😴 Sleep Stage Predictor</div>', unsafe_allow_html=True)
st.markdown("---")


# --------------------------------------------------
# Session state
# --------------------------------------------------

if "predictor" not in st.session_state:
    st.session_state.predictor = None
    st.session_state.model_loaded = False
    st.session_state.selected_model = None


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:
    st.header("⚙️ Settings")

    st.subheader("🧠 Model Selection")

    available_models = list_available_models("models")

    if not available_models:
        st.warning("⚠️ No trained models found.")
        st.code("python train.py", language="bash")
    else:
        selected_model = st.selectbox(
            "Select a trained model",
            available_models,
            index=0
        )

        if st.button("🔄 Load Selected Model"):
            try:
                with st.spinner("Loading model..."):
                    predictor = SleepStagePredictor(model_dir="models")
                    predictor.load_model(
                        model_name=selected_model,
                        config_path="config/training_config.yaml"
                    )

                    st.session_state.predictor = predictor
                    st.session_state.model_loaded = True
                    st.session_state.selected_model = selected_model

                st.success(f"✅ Loaded model: {selected_model}")

            except Exception as e:
                st.error(f"❌ Error loading model: {e}")
                import traceback
                st.code(traceback.format_exc())

        if st.session_state.model_loaded:
            st.success("✅ Model Ready")
            st.caption(f"Loaded: {st.session_state.selected_model}")
            st.caption(f"Window: {st.session_state.predictor.lookback_window}s")
            st.caption(f"Features: {st.session_state.predictor.n_features}")

    st.markdown("---")

    st.subheader("📊 About")
    st.info("""
    **3-Class System**
    - 🌅 Wake
    - 💤 NREM (Light + Deep)
    - 🌙 REM
    
    **Input features**
    - Motion magnitude
    - HR std (30s, 60s, 120s)
    """)


# --------------------------------------------------
# Main content
# --------------------------------------------------

if not st.session_state.model_loaded:
    st.warning("⚠️ Load a model from the sidebar to start predicting.")
    st.info("💡 After training, select a model and click 'Load Selected Model'")
else:
    predictor = st.session_state.predictor
    
    tab1, tab2 = st.tabs(["🎯 Single Prediction", "📈 Night Simulation"])

    # --------------------------------------------------
    # TAB 1 – Single prediction
    # --------------------------------------------------

    with tab1:
        st.header(f"Single Prediction ({predictor.lookback_window}s window)")

        col1, col2 = st.columns(2)

        with col1:
            hr_mean = st.slider("Mean Heart Rate (bpm)", 40, 120, 65)
            hr_var = st.slider("Heart Rate Variation", 0, 20, 5)

            motion_level = st.selectbox(
                "Motion Level",
                ["Very Low", "Low", "Medium", "High"],
                index=1
            )

        with col2:
            steps = st.number_input("Daily Steps", 0, 30000, 8000, 100)

        if st.button("🔮 Predict Sleep Stage", type="primary"):
            motion_map = {
                "Very Low": 0.1,
                "Low": 0.3,
                "Medium": 0.6,
                "High": 1.0,
            }

            seq_len = predictor.lookback_window

            # Generate synthetic data
            hr = np.random.normal(hr_mean, hr_var, seq_len)
            mx = np.random.normal(0, motion_map[motion_level], seq_len)
            my = np.random.normal(0, motion_map[motion_level], seq_len)
            mz = np.random.normal(0, motion_map[motion_level], seq_len)

            try:
                stage, conf = predictor.predict(hr, mx, my, mz, steps)

                st.markdown(
                    f"""
                    <div class="stage-box {stage}">
                        {stage.upper()}<br>
                        Confidence: {conf*100:.1f}%
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Show input signals
                fig = go.Figure()
                fig.add_trace(go.Scatter(y=hr, name="Heart Rate", line=dict(color='red')))
                fig.update_layout(
                    title="Heart Rate Sequence",
                    height=300,
                    xaxis_title="Time (seconds)",
                    yaxis_title="HR (bpm)"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Show motion
                motion_mag = np.sqrt(mx**2 + my**2 + mz**2)
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(y=motion_mag, name="Motion", line=dict(color='green')))
                fig2.update_layout(
                    title="Motion Magnitude",
                    height=300,
                    xaxis_title="Time (seconds)",
                    yaxis_title="Magnitude (g)"
                )
                st.plotly_chart(fig2, use_container_width=True)

            except Exception as e:
                st.error(f"Prediction error: {e}")
                import traceback
                st.code(traceback.format_exc())

    # --------------------------------------------------
    # TAB 2 – Full night simulation
    # --------------------------------------------------

    with tab2:
        st.header("Night Simulation")

        duration_hours = st.slider("Duration (hours)", 4, 12, 8)
        
        # Calculate number of windows
        window_duration_min = predictor.lookback_window / 60
        num_windows = int(duration_hours * 60 / window_duration_min)
        
        st.caption(f"Will create {num_windows} predictions ({window_duration_min:.1f} min windows)")

        if st.button("🌙 Simulate Night", type="primary"):
            predictions = []
            confidences = []

            progress = st.progress(0.0)
            seq_len = predictor.lookback_window

            for i in range(num_windows):
                # Vary HR and motion throughout night
                time_factor = i / num_windows
                
                # HR decreases during sleep
                hr_base = 70 - (time_factor * 10)
                hr = np.random.normal(hr_base, 5, seq_len)
                
                # Motion decreases during night
                motion_std = 0.5 * (1 - time_factor * 0.7)
                mx = np.random.normal(0, motion_std, seq_len)
                my = np.random.normal(0, motion_std, seq_len)
                mz = np.random.normal(0, motion_std, seq_len)

                try:
                    stage, conf = predictor.predict(hr, mx, my, mz, 8000)
                    predictions.append(stage)
                    confidences.append(conf)
                except Exception as e:
                    st.error(f"Error at window {i}: {e}")
                    break

                progress.progress((i + 1) / num_windows)

            if len(predictions) == num_windows:
                st.success("✅ Simulation complete")

                # Hypnogram
                stage_map = {"wake": 0, "nrem": 1, "rem": 2}
                y = [stage_map[s] for s in predictions]
                x = np.arange(len(y)) * window_duration_min / 60  # hours

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=x, y=y, 
                    mode="lines+markers",
                    line=dict(width=2),
                    marker=dict(size=8)
                ))

                fig.update_layout(
                    title="Hypnogram",
                    xaxis_title="Hours",
                    yaxis=dict(
                        tickmode="array",
                        tickvals=[0, 1, 2],
                        ticktext=["Wake", "NREM", "REM"],
                    ),
                    height=400,
                )

                st.plotly_chart(fig, use_container_width=True)
                
                # Stage distribution
                col1, col2, col3 = st.columns(3)
                
                wake_pct = predictions.count("wake") / len(predictions) * 100
                nrem_pct = predictions.count("nrem") / len(predictions) * 100
                rem_pct = predictions.count("rem") / len(predictions) * 100
                
                col1.metric("🌅 Wake", f"{wake_pct:.1f}%")
                col2.metric("💤 NREM", f"{nrem_pct:.1f}%")
                col3.metric("🌙 REM", f"{rem_pct:.1f}%")


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown("---")
st.caption("Sleep Stage Predictor | PyTorch Transformer | 3-Class System")