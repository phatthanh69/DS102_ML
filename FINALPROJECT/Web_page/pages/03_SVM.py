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
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
import pickle
import streamlit as st

st.set_page_config(
    page_title="Support Vector Machine",
    page_icon="🧪",
    layout="wide",
)
with open("../models/vect.pkl", "rb") as f:
    vect = pickle.load(f)
with open("../models/svc.pkl", "rb") as f:
    svm = pickle.load(f)
st.header("Multinomial Naive Bayes")
text = st.session_state.text
clean_text = st.session_state.clean_text
st.write("- This is your text after Preprocessing:")
st.write(clean_text)
text = vect.transform([clean_text])
if st.button("Classify"):
    prediction = svm.predict(text)
    if prediction == 1:
        st.write("Positive")
    else:
        st.write("Negative")
