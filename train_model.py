import pandas as pd
import numpy as np
import nltk
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import string

# Download NLTK resources
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('punkt')
nltk.download('punkt_tab')

# Preprocessing function
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = "".join([char for char in text if char not in string.punctuation])
    # Tokenization
    tokens = nltk.word_tokenize(text)
    # Remove stopwords and lemmatization
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

def train_models():
    # Load dataset
    if not os.path.exists("tickets_dataset.csv"):
        print("Dataset not found. Running generate_data.py first...")
        import generate_data
        generate_data.df = generate_data.generate_synthetic_data(1000)
        generate_data.df.to_csv("tickets_dataset.csv", index=False)
    
    df = pd.read_csv("tickets_dataset.csv")
    
    print("Preprocessing text...")
    df['clean_text'] = df['ticket_text'].apply(preprocess_text)
    
    # Split for Category
    X_train_cat, X_test_cat, y_train_cat, y_test_cat = train_test_split(
        df['clean_text'], df['category'], test_size=0.2, random_state=42
    )
    
    # Split for Priority
    X_train_prio, X_test_prio, y_train_prio, y_test_prio = train_test_split(
        df['clean_text'], df['priority'], test_size=0.2, random_state=42
    )
    
    # Build Pipelines
    cat_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ('clf', LinearSVC(random_state=42))
    ])
    
    prio_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ('clf', LinearSVC(random_state=42))
    ])
    
    # Train Category Model
    print("Training Category Classifier...")
    cat_pipeline.fit(X_train_cat, y_train_cat)
    y_pred_cat = cat_pipeline.predict(X_test_cat)
    print("\nCategory Classification Report:")
    print(classification_report(y_test_cat, y_pred_cat))
    
    # Train Priority Model
    print("Training Priority Classifier...")
    prio_pipeline.fit(X_train_prio, y_train_prio)
    y_pred_prio = prio_pipeline.predict(X_test_prio)
    print("\nPriority Classification Report:")
    print(classification_report(y_test_prio, y_pred_prio))
    
    # Save models
    if not os.path.exists("models"):
        os.makedirs("models")
        
    with open("models/category_model.pkl", "wb") as f:
        pickle.dump(cat_pipeline, f)
    
    with open("models/priority_model.pkl", "wb") as f:
        pickle.dump(prio_pipeline, f)
        
    print("\nModels saved to models/ directory.")

if __name__ == "__main__":
    train_models()
