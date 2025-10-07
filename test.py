import streamlit as st

st.title("Sarcasm Detector ")
st.write("This app determines if a sentence is sarcastic or not based on the model.")

user_input = st.text_input("Enter a sentence:")
predict_button = st.button("Predict Sarcasm")


if predict_button and user_input:
    if user_input.strip().endswith('.'):
        
        st.info("The sentence is **not sarcastic**.")
    else:
      
        st.success("The sentence is **sarcastic**.")