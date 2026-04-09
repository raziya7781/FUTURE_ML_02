import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import string

# Download NLTK if not present (though they should be)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

def preprocess_text(text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

def test_samples():
    with open("models/category_model.pkl", "rb") as f:
        cat_model = pickle.load(f)
    with open("models/priority_model.pkl", "rb") as f:
        prio_model = pickle.load(f)
    
    samples = [
        "My credit card was charged twice for the same month.",
        "The application keeps crashing every time I try to open the settings.",
        "What are your working hours and office location?",
    ]
    
    print("\n--- Testing Model Predictions ---")
    for s in samples:
        clean = preprocess_text(s)
        cat = cat_model.predict([clean])[0]
        prio = prio_model.predict([clean])[0]
        print(f"Text: {s}")
        print(f"Predicted Category: {cat}")
        print(f"Predicted Priority: {prio}")
        print("-" * 30)

if __name__ == "__main__":
    test_samples()
