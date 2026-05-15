import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Download necessary NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

class TicketClassifierSystem:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        # MultiOutput allows us to predict both 'Category' and 'Priority' at once
        self.model = MultiOutputClassifier(RandomForestClassifier(n_estimators=100, random_state=42))
        
    def clean_text(self, text):
        """
        Perform text cleaning: lowercase, remove punctuation, remove stopwords, and lemmatize.
        """
        if not isinstance(text, str):
            return ""
        
        # 1. Lowercase
        text = text.lower()
        # 2. Remove punctuation and numbers
        text = re.sub(r'[%s]' % re.escape(string.punctuation), ' ', text)
        text = re.sub(r'\d+', '', text)
        # 3. Tokenize and remove stopwords
        words = text.split()
        words = [self.lemmatizer.lemmatize(w) for w in words if w not in self.stop_words]
        
        return " ".join(words)

    def prepare_data(self, df):
        """
        Cleans the 'Ticket Description' column and prepares target variables.
        """
        print("Cleaning text data...")
        df['cleaned_text'] = df['Ticket Description'].apply(self.clean_text)
        return df

    def train(self, df):
        """
        Trains the model to predict Category and Priority.
        """
        X = self.vectorizer.fit_transform(df['cleaned_text'])
        # Target columns: Category and Priority
        y = df[['Ticket Type', 'Ticket Priority']]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Training Multi-Output Random Forest Model...")
        self.model.fit(X_train, y_train)
        
        # Evaluation
        predictions = self.model.predict(X_test)
        
        print("\n--- PERFORMANCE EVALUATION ---")
        print("\n1. Category Classification Report:")
        print(classification_report(y_test['Ticket Type'], predictions[:, 0]))
        
        print("\n2. Priority Classification Report:")
        print(classification_report(y_test['Ticket Priority'], predictions[:, 1]))
        
        return X_test, y_test, predictions

    def predict_ticket(self, text):
        """
        Predicts category and priority for a new single string.
        """
        cleaned = self.clean_text(text)
        vec = self.vectorizer.transform([cleaned])
        pred = self.model.predict(vec)
        return {
            "Category": pred[0][0],
            "Priority": pred[0][1]
        }

# --- DATA SIMULATION (To ensure code runs without errors immediately) ---
def generate_mock_data(samples=1000):
    categories = ['Billing', 'Technical Issue', 'Account', 'General Query']
    priorities = ['Low', 'Medium', 'High']
    
    data = {
        'Ticket Description': [
            "My credit card was charged twice for the subscription.",
            "I cannot log in to my account, it says password incorrect.",
            "The software crashes every time I click the export button.",
            "How do I change my profile picture?",
            "Urgent: Server is down and my team cannot work!",
            "I want a refund for the last month.",
            "Slow internet connection on the office wifi.",
            "Can you tell me more about your enterprise pricing?"
        ] * (samples // 8),
        'Ticket Type': [
            'Billing', 'Account', 'Technical Issue', 'General Query', 
            'Technical Issue', 'Billing', 'Technical Issue', 'General Query'
        ] * (samples // 8),
        'Ticket Priority': [
            'High', 'Medium', 'Medium', 'Low', 'High', 'Medium', 'Medium', 'Low'
        ] * (samples // 8)
    }
    return pd.DataFrame(data)

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # Initialize the system
    system = TicketClassifierSystem()
    
    # LOAD DATA 
    # To use real data: df = pd.read_csv('customer_support_tickets.csv')
    print("Generating/Loading Dataset...")
    df = generate_mock_data(1000)
    
    # PROCESS & TRAIN
    df = system.prepare_data(df)
    system.train(df)
    
    # LIVE TEST
    print("\n--- TESTING WITH NEW TICKET ---")
    test_email = "Help! I forgot my password and I need to access my billing statements immediately."
    result = system.predict_ticket(test_email)
    print(f"Ticket: {test_email}")
    print(f"Predicted Category: {result['Category']}")
    print(f"Predicted Priority: {result['Priority']}")
