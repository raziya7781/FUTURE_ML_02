import streamlit as st
import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import string

# Page configuration
st.set_page_config(page_title="AI Support Ticket Classifier", page_icon="🎫", layout="wide")

# Custom CSS for Premium Look
st.markdown("""
<style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        border: 1px solid #ddd;
        background-color: white;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.05);
    }
    .metric-label {
        font-size: 0.9em;
        color: #666;
    }
    .metric-value {
        font-size: 1.5em;
        font-weight: bold;
        color: #333;
    }
    .priority-high { color: #d32f2f; }
    .priority-medium { color: #f57c00; }
    .priority-low { color: #388e3c; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def download_nltk_resources():
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('omw-1.4')
    nltk.download('punkt')
    nltk.download('punkt_tab')

download_nltk_resources()

# Helper function for text processing (same as in train_model.py)
def preprocess_text(text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

@st.cache_resource
def load_models():
    cat_path = "models/category_model.pkl"
    prio_path = "models/priority_model.pkl"
    if os.path.exists(cat_path) and os.path.exists(prio_path):
        with open(cat_path, "rb") as f:
            cat_model = pickle.dump(pickle.load(f), open("models/cat_tmp.pkl", "wb")) # Fix for re-loading if needed
            # Actually just load them normally
        with open(cat_path, "rb") as f:
            cat_model = pickle.load(f)
        with open(prio_path, "rb") as f:
            prio_model = pickle.load(f)
        return cat_model, prio_model
    return None, None

def main():
    st.title("🎫 AI Support Ticket Classification System")
    st.markdown("Automate category assignment and priority prediction for incoming support requests.")

    # Sidebar for Analytics & Data
    st.sidebar.title("📊 Analytics Dashboard")
    
    if os.path.exists("tickets_dataset.csv"):
        df = pd.read_csv("tickets_dataset.csv")
        
        # Category Distribution
        st.sidebar.subheader("Ticket Categories")
        fig1, ax1 = plt.subplots()
        sns.countplot(data=df, x='category', palette='viridis', ax=ax1)
        plt.xticks(rotation=45)
        st.sidebar.pyplot(fig1)
        
        # Priority Distribution
        st.sidebar.subheader("Priority Distribution")
        fig2, ax2 = plt.subplots()
        df['priority'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax2, colors=['#ff9999','#66b3ff','#99ff99'])
        ax2.set_ylabel('')
        st.sidebar.pyplot(fig2)
    else:
        st.sidebar.info("Run training to see analytics.")

    # Main Interface
    cat_model, prio_model = load_models()

    if cat_model is None:
        st.warning("Models not found. Please run the training script first.")
        if st.button("🚀 Train Models Now"):
            with st.spinner("Training models..."):
                import subprocess
                subprocess.run(["python", "generate_data.py"])
                subprocess.run(["python", "train_model.py"])
                st.success("Models trained successfully! Refreching...")
                st.rerun()
    else:
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("New Ticket Entry")
            ticket_text = st.text_area("Paste the customer support ticket text here:", height=200, placeholder="e.g. My account keeps getting locked every time I try to log in from my phone.")
            
            if st.button("Classify Ticket"):
                if ticket_text:
                    with st.spinner("Analyzing text..."):
                        clean_text = preprocess_text(ticket_text)
                        
                        category = cat_model.predict([clean_text])[0]
                        priority = prio_model.predict([clean_text])[0]
                        
                        # Display Results
                        st.markdown("### 🔍 Prediction Results")
                        res_col1, res_col2 = st.columns(2)
                        
                        with res_col1:
                            st.markdown(f"""
                            <div class="prediction-box">
                                <span class="metric-label">Predicted Category</span><br>
                                <span class="metric-value">{category}</span>
                            </div>
                            """, unsafe_allow_html=True)
                            
                        with res_col2:
                            prio_class = f"priority-{priority.lower()}"
                            st.markdown(f"""
                            <div class="prediction-box">
                                <span class="metric-label">Predicted Priority</span><br>
                                <span class="metric-value {prio_class}">{priority}</span>
                            </div>
                            """, unsafe_allow_html=True)
                            
                        st.info(f"**Explanation:** The ticket mentions keywords related to '{category}' and exhibits language consistent with '{priority}' priority.")
                else:
                    st.error("Please enter some text to classify.")

        with col2:
            st.subheader("System Information")
            st.markdown("""
            **How it works:**
            1. **NLP Preprocessing**: Removes noise, tokenizes, and lemmatizes text.
            2. **Feature Extraction**: Uses TF-IDF (Term Frequency-Inverse Document Frequency) to find important words.
            3. **Classification**: Employs Support Vector Machines (LinearSVC) for high-accuracy predictions.
            
            **Key Features:**
            - Dual-output classification (Category + Priority)
            - Real-time prediction dashboard
            - Historical distribution analytics
            """)
            
            st.subheader("Example Inputs")
            st.write("- *'My credit card was charged twice today.'* (Billing/High)")
            st.write("- *'How do I change my profile picture?'* (General/Low)")
            st.write("- *'The dashboard returns a 500 error.'* (Technical/High)")

if __name__ == "__main__":
    main()
