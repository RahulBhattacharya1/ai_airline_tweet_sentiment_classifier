import streamlit as st
import joblib

# Load models
vectorizer = joblib.load("models/vectorizer.pkl")
model = joblib.load("models/sentiment_model.pkl")

st.title("✈️ Airline Tweet Sentiment Classifier")

tweet = st.text_area("Enter a tweet:")

if st.button("Predict Sentiment"):
    vec = vectorizer.transform([tweet])
    pred = model.predict(vec)[0]
    st.write(f"Predicted Sentiment: **{pred}**")
