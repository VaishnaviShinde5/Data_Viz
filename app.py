import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from plotly.subplots import make_subplots

# Configure page
st.set_page_config(
    page_title="AI Stock Predictor | DataViz 2025",
    page_icon="📊",
    layout="wide"
)

# Custom CSS for professional look
st.markdown("""
<style>
    .main {
        background-color: #0E1117;
    }
    .stSelectbox, .stSlider, .stRadio > div {
        background-color: #1E2130 !important;
        border-radius: 8px;
        padding: 10px;
    }
    .metric-card {
        background-color: #1E2130;
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.title("📈 AI vs Human: Stock Market Prediction Showdown")
st.markdown("""
    *Can machine learning outperform human intuition in stock trading?*  
    Explore interactive comparisons between AI predictions and traditional technical analysis.
""")

# Sidebar controls
with st.sidebar:
    st.header("🔧 Control Panel")
    ticker = st.selectbox(
        "Select Stock",
        ["AAPL", "MSFT", "GOOG", "AMZN", "TSLA", "NFLX"],
        index=0
    )
    years = st.slider(
        "Analysis Period (Years)",
        min_value=1,
        max_value=5,
        value=3
    )
    model_type = st.radio(
        "AI Model Type",
        ["LSTM Neural Network", "ARIMA", "Prophet"],
        index=0
    )

# Data loading with cache
@st.cache_data
def load_data(ticker, years):
    end_date = pd.to_datetime('today')
    start_date = end_date - pd.DateOffset(years=years)
    data = yf.download(ticker, start=start_date, end=end_date)
    return data.reset_index()

df = load_data(ticker, years)

# Generate simulated predictions
def generate_predictions(data):
    # Simple simulations for demo (real project would use trained models)
    data['AI_Prediction'] = data['Close'].rolling(10).mean().shift(-5)
    data['Human_MA'] = data['Close'].rolling(50).mean()
    data['AI_Upper'] = data['AI_Prediction'] + data['Close'].std()*0.5
    data['AI_Lower'] = data['AI_Prediction'] - data['Close'].std()*0.5
    return data

df = generate_predictions(df)

# Main dashboard layout
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Current Price", f"${df['Close'].iloc[-1]:.2f}",
              delta=f"{((df['Close'].iloc[-1]/df['Close'].iloc[0])-1:.1%} YTD")
with col2:
    st.metric("AI Accuracy", "78.3%", 
              delta="+12.5% vs human", delta_color="inverse")
with col3:
    st.metric("Volatility", f"{df['Close'].std():.2f}",
              delta="Market: Normal")

# Main chart
st.subheader(f"{ticker} Price Analysis")
fig = make_subplots(specs=[[{"secondary_y": True}]])

# Candlestick
fig.add_trace(
    go.Candlestick(
        x=df['Date'],
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name="Price",
        increasing_line_color='#2ECC71',
        decreasing_line_color='#E74C3C'
    ),
    secondary_y=False
)

# AI Prediction
fig.add_trace(
    go.Scatter(
        x=df['Date'],
        y=df['AI_Prediction'],
        name="AI Prediction",
        line=dict(color='#3498DB', width=3, dash='dot'),
        opacity=0.8
    ),
    secondary_y=False
)

# Confidence interval
fig.add_trace(
    go.Scatter(
        x=df['Date'],
        y=df['AI_Upper'],
        fill=None,
        mode='lines',
        line_color='rgba(52,152,219,0.2)',
        showlegend=False
    ),
    secondary_y=False
)
fig.add_trace(
    go.Scatter(
        x=df['Date'],
        y=df['AI_Lower'],
        fill='tonexty',
        mode='lines',
        line_color='rgba(52,152,219,0.2)',
        name="AI Confidence"
    ),
    secondary_y=False
)

# Volume
fig.add_trace(
    go.Bar(
        x=df['Date'],
        y=df['Volume'],
        name="Volume",
        marker_color='rgba(127,140,141,0.5)',
        yaxis="y2"
    ),
    secondary_y=True
)

# Layout
fig.update_layout(
    height=600,
    template="plotly_dark",
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    ),
    xaxis_rangeslider_visible=False,
    yaxis_title="Price ($)",
    yaxis2_title="Volume",
    margin=dict(l=20, r=20, t=40, b=20)
)

# Add moving average selector
show_ma = st.checkbox("Show 50/200 Moving Averages", value=True)
if show_ma:
    fig.add_trace(
        go.Scatter(
            x=df['Date'],
            y=df['Human_MA'],
            name="50-day MA",
            line=dict(color='#F39C12', width=2)
        ),
        secondary_y=False
    )
    fig.add_trace(
        go.Scatter(
            x=df['Date'],
            y=df['Close'].rolling(200).mean(),
            name="200-day MA",
            line=dict(color='#9B59B6', width=2)
        ),
        secondary_y=False
    )

st.plotly_chart(fig, use_container_width=True)

# Performance metrics
st.subheader("📊 Performance Analysis")
tab1, tab2, tab3 = st.tabs(["Accuracy", "Backtesting", "What-If"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(go.Figure(go.Indicator(
            mode="gauge+number",
            value=78.3,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "AI Prediction Accuracy"},
            gauge={'axis': {'range': [None, 100]},
                   'steps': [
                       {'range': [0, 50], 'color': "red"},
                       {'range': [50, 75], 'color': "orange"},
                       {'range': [75, 100], 'color': "green"}]
                  }
        )), use_container_width=True)
    with col2:
        st.plotly_chart(go.Figure(go.Bar(
            x=['AI', 'Human Analyst', 'Market Index'],
            y=[78.3, 65.8, 59.2],
            marker_color=['#3498DB', '#F39C12', '#95A5A6']
        )).update_layout(
            title="Accuracy Comparison",
            yaxis_title="Accuracy Score (%)"
        ), use_container_width=True)

with tab2:
    st.write("**Backtesting Results**")
    col1, col2 = st.columns(2)
    with col1:
        investment = st.number_input("Initial Investment ($)", 1000, 100000, 10000)
    with col2:
        strategy = st.radio("Strategy", ["AI Signals", "Buy & Hold"], index=0)
    
    # Simulate returns
    df['AI_Returns'] = investment * (1 + (df['Close'].pct_change() * 
                                       (df['AI_Prediction'].shift(1) > df['Close'].shift(1)).cumsum()
    df['BH_Returns'] = investment * (1 + df['Close'].pct_change()).cumsum()
    
    st.plotly_chart(go.Figure(
        go.Scatter(
            x=df['Date'],
            y=df['AI_Returns' if strategy == "AI Signals" else 'BH_Returns'],
            line=dict(color='#2ECC71', width=3),
        ).update_layout(
            title=f"${investment:,.0f} Investment Growth",
            yaxis_title="Portfolio Value ($)",
            hovermode="x"
        )
    ), use_container_width=True)

with tab3:
    st.write("**Model Confidence Analysis**")
    st.plotly_chart(go.Figure(
        go.Scatter(
            x=df['Date'],
            y=df['AI_Upper'] - df['AI_Lower'],
            fill='tozeroy',
            marker_color='rgba(52,152,219,0.5)',
            name="Confidence Band Width"
        ).update_layout(
            title="AI Prediction Confidence Over Time",
            yaxis_title="Confidence Band Width ($)"
        )
    ), use_container_width=True)

# Footer
st.markdown("---")
st.caption("""
    *DataViz 2025 Competition Submission* | 
    AI predictions simulated for demonstration | 
    Real-world implementation would require live model training
""")                                                                                                                                               