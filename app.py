import streamlit as st
import yfinance as yf
import numpy as np
import datetime
import joblib
from tensorflow.keras.models import load_model

st.title("MSFT Next-Day Direction Predictor")

if st.button("Predict Tomorrow"):

    try:
        model = load_model("msft_lstm_model.h5")
        scaler = joblib.load("scaler.save")

        today = datetime.date.today()

        data = yf.download(
            "MSFT",
            start="2018-01-01",
            end=(today + datetime.timedelta(days=1)).strftime("%Y-%m-%d"),
            auto_adjust=False
        )

        # ✅ Check if data downloaded properly
        if data.empty:
            st.error("Stock data could not be downloaded. Please try again later.")
        else:
            features = ['Open', 'High', 'Low', 'Close', 'Volume']
            X_data = data[features].values

            X_scaled = scaler.transform(X_data)

            sequence_length = 30
            last_sequence = X_scaled[-sequence_length:]
            last_sequence = np.expand_dims(last_sequence, axis=0)

            prediction = model.predict(last_sequence)[0][0]

            direction = "UP 📈" if prediction > 0.5 else "DOWN 📉"

            st.success("Prediction Complete!")
            st.subheader("Tomorrow's Prediction:")
            st.write(direction)

    except Exception as e:
        st.error("Error occurred:")
        st.write(e)
