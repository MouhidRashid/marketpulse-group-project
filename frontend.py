import streamlit as st
import requests

st.title("MarketPulse AI")
st.subheader("Real-Time Market Movement Prediction System")

st.markdown("### Group Members")
st.write("• Mouhid")
st.write("• Umar")
st.write("• Shaiq")

st.markdown("""
This system predicts:
- Market Direction
- Price Movement Trends
- Volatility Spikes

Using Sequential Deep Learning (RNN, LSTM, GRU).
""")

if st.button("Predict Market Movement"):
    try:
        response = requests.post("http://api:8000/predict")
        result = response.json()
        
        st.markdown("## Prediction Results")
        
        # Displaying all 3 rubric requirements in neat columns
        col1, col2, col3 = st.columns(3)
        col1.metric("Market Direction", result['market_direction'])
        col2.metric("Price Trend", result['price_trend'])
        col3.metric("Volatility", result['volatility_spike'])
        
        st.info(f"Model Confidence Score: {result['confidence']:.2f}")
        
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to the API. Ensure FastAPI is running.")