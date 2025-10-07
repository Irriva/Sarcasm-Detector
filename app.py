import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import spacy, re, pickle
from nltk.corpus import stopwords

# Load model and tokenizer
model_gru = load_model("sarcasm_detection_gru_model.keras")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Load NLP resources
nlp = spacy.load('en_core_web_sm', disable=['parser','ner'])
stop_words = set(stopwords.words('english'))

# Cleaning function
def text_clean(text):
    doc = nlp(text)
    cleaned_tokens = [token.lemma_.lower() for token in doc 
                      if token.is_alpha and token.lemma_.lower() not in stop_words]
    return ' '.join(cleaned_tokens)

# Streamlit UI
st.title("  Sarcasm Detector")
st.write("Enter a headline to check if it's sarcastic.")

headline = st.text_input("Headline:")

if st.button("Predict"):
    if headline.strip() == "":
        st.warning("Please enter a headline!")
    else:
        clean_text = text_clean(headline)
        seq = tokenizer.texts_to_sequences([clean_text])
        pad_seq = pad_sequences(seq, maxlen=100, padding='post', truncating='post')
        prediction = model_gru.predict(np.array(pad_seq))[0][0]
        label = "Sarcastic" if prediction > 0.5 else "Not Sarcastic"
        st.success(f"{label} (Confidence: {prediction:.2f})")
