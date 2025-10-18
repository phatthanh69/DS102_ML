# import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import plotly.express as px
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords
import nltk
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings

warnings.filterwarnings("ignore")

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

# Lazy load stop words to avoid compatibility issues
_stop_words = None

def get_stop_words():
    global _stop_words
    if _stop_words is None:
        _stop_words = set(stopwords.words("english"))
    return _stop_words

# For backward compatibility, set stop_words as a function that returns the set
stop_words = get_stop_words()

# Lazy load dataframe to avoid issues when imported from different directories
_df = None

def get_dataframe():
    global _df
    if _df is None:
        import os
        # Try to find archive directory
        for attempt in range(3):
            try:
                if attempt == 0:
                    _df = pd.read_csv("archive/IMDB Dataset.csv")
                elif attempt == 1:
                    _df = pd.read_csv("FINALPROJECT/archive/IMDB Dataset.csv")
                else:
                    # Find the FINALPROJECT directory dynamically
                    current_dir = os.getcwd()
                    for root, dirs, files in os.walk(current_dir):
                        if "IMDB Dataset.csv" in files and "archive" in root:
                            _df = pd.read_csv(os.path.join(root, "IMDB Dataset.csv"))
                            break
                    if _df is None:
                        raise FileNotFoundError("IMDB Dataset.csv not found")
                break
            except FileNotFoundError:
                continue
        if _df is None:
            raise FileNotFoundError("Could not find archive/IMDB Dataset.csv")
    return _df

df = None  # Will be loaded lazily


def no_of_words(text):
    words = text.split()
    word_count = len(words)
    return word_count


# The following code is for data preprocessing (not needed for web app)
# Uncomment if you need to re-preprocess the raw IMDB dataset
# df["word_count"] = df["review"].apply(no_of_words)
# df.sentiment.replace("positive", 1, inplace=True)
# df.sentiment.replace("negative", 2, inplace=True)


# **Prepocessing**
def data_preprocessing(text):
    text = text.lower()
    text = re.sub("<br />", "", text)
    text = re.sub(r"https\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\@w+|\#", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text_tokens = word_tokenize(text)
    filtered_text = [w for w in text_tokens if not w in get_stop_words()]
    return " ".join(filtered_text)


# The following code is for data preprocessing (not needed for web app)
# Uncomment if you need to re-preprocess the raw IMDB dataset
# df.review = df["review"].apply(data_preprocessing)
# df = df.drop_duplicates("review")
# stemmer = PorterStemmer()
#
#
# def stemming(data):
#     text = [stemmer.stem(word) for word in data]
#     return data
#
#
# df.review = df["review"].apply(lambda x: stemming(x))
# df["word_count"] = df["review"].apply(no_of_words)
#
# # export to csv
# df.to_csv(
#     "archive/IMDB_preprocessing.csv", index=False
# )
