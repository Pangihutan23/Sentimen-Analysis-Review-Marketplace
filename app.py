import streamlit as st
import pickle
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Load model & vectorizer
model = pickle.load(open("model_sentiment.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Setup preprocessing
factory = StemmerFactory()
stemmer = factory.create_stemmer()

stop_factory = StopWordRemoverFactory()
stop_remover = stop_factory.create_stop_word_remover()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text

def preprocess(text):
    text = clean_text(text)
    text = stop_remover.remove(text)
    text = stemmer.stem(text)
    return text

st.title("Sentiment Analysis Review Marketplace")
st.write("Masukkan review untuk melihat sentimen berdasarkan rating")

input_text = st.text_area("Tulis Review di sini")

if st.button("Prediksi"):
    processed = preprocess(input_text)
    vector = vectorizer.transform([processed])
    prediction = model.predict(vector)[0]

    if prediction == 1:
        st.success("Sentimen: Positif")
    elif prediction == 0:
        st.info("Sentimen: Netral")
    else:
        st.error("Sentimen: Negatif")