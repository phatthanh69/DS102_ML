import sys
import os
import importlib.util

# Load preprocessing module from FINALPROJECT directory (2 levels up from pages)
project_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("preprocessing", os.path.join(project_dir, "preprocessing.py"))
preprocessing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preprocessing)
data_preprocessing = preprocessing.data_preprocessing

import pickle
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer


st.set_page_config(
    page_title="Text Cleaner",
    page_icon="🧽",
    layout="wide",
)
text = st.session_state.text

with open("../models/vect.pkl", "rb") as f:
    vect = pickle.load(f)
st.header("Type your text here and I will clean it for you 🧹")
text = st.text_area("Type to change your text here")
st.session_state.text = text
if st.button("Clean"):
    clean_text = data_preprocessing(text)
    st.session_state.clean_text = clean_text
    st.write("This is your text after we clean it for you: \n")
    st.write(clean_text)
