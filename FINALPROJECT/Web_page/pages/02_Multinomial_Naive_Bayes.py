import sys
import os
import importlib.util

# Load preprocessing module from FINALPROJECT directory (2 levels up from pages)
project_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("preprocessing", os.path.join(project_dir, "preprocessing.py"))
preprocessing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preprocessing)
data_preprocessing = preprocessing.data_preprocessing

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
import pickle
import streamlit as st

st.set_page_config(
    page_title="Multinomial Naive Bayes",
    page_icon="🧪",
    layout="wide",
)
with open("../models/vect.pkl", "rb") as f:
    vect = pickle.load(f)
with open("../models/mnb.pkl", "rb") as f:
    mnb = pickle.load(f)
st.header("Multinomial Naive Bayes")
text = st.session_state.text
clean_text = st.session_state.clean_text
st.write("- This is your text after Preprocessing:")
st.write(clean_text)
text = vect.transform([clean_text])
if st.button("Classify"):
    prediction = mnb.predict(text)
    if prediction == 1:
        st.write("Positive")
    else:
        st.write("Negative")
# adding button for probability prediction
if st.button("Probability"):
    probability = mnb.predict_proba(text)
    st.write("This is the probability of your text being positive or negative: ")
    # adding label for probability
    st.write("Positive: ", probability[0][0])
    st.write("Negative: ", probability[0][1])
