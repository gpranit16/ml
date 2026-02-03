"""
Enhanced Fake News Detection Training Script
Optimized for both short and long text with improved feature engineering
"""

import os
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import nltk
from typing import Tuple
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

from nltk.corpus import stopwords

def preprocess_text(text: str) -> str:
    """Enhanced preprocessing for better accuracy."""
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Keep only letters, spaces, and basic punctuation
    text = re.sub(r'[^a-z\s\.\!\?]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def load_and_prepare_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and prepare the dataset."""
    print("\n" + "="*80)
    print("LOADING DATA")
    print("="*80)
    
    # Load datasets
    print("\n[1/4] Loading CSV files...")
    fake_df = pd.read_csv('data/Fake.csv')
    true_df = pd.read_csv('data/True.csv')
    
    print(f"✓ Fake news articles: {len(fake_df):,}")
    print(f"✓ Real news articles: {len(true_df):,}")
    
    # Add labels
    fake_df['label'] = 0  # Fake
    true_df['label'] = 1  # Real
    
    # Combine datasets
    print("\n[2/4] Combining datasets...")
    df = pd.concat([fake_df, true_df], ignore_index=True)
    
    # Create text column (title + text for better context)
    print("\n[3/4] Creating combined text features...")
    df['combined_text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
    
    # Preprocess
    print("\n[4/4] Preprocessing text...")
    df['processed_text'] = df['combined_text'].apply(preprocess_text)
    
    # Remove empty texts
    df = df[df['processed_text'].str.len() > 10]
    
    print(f"\n✓ Total articles after preprocessing: {len(df):,}")
    print(f"✓ Fake: {len(df[df['label']==0]):,}")
    print(f"✓ Real: {len(df[df['label']==1]):,}")
    
    return df


def create_enhanced_features(X_train, X_test):
    """Create enhanced TF-IDF features optimized for all text lengths."""
    print("\n" + "="*80)
    print("FEATURE ENGINEERING")
    print("="*80)
    
    print("\n[1/2] Creating TF-IDF vectorizer with enhanced parameters...")
    
    # Enhanced vectorizer with better parameters
    vectorizer = TfidfVectorizer(
        max_features=20000,  # More features for better coverage
        ngram_range=(1, 4),  # Unigrams to 4-grams
        min_df=2,  # Minimum document frequency
        max_df=0.95,  # Maximum document frequency
        sublinear_tf=True,  # Use sublinear term frequency
        stop_words='english',
        strip_accents='unicode',
        analyzer='word',
        token_pattern=r'\b[a-z]{2,}\b',  # Words with at least 2 letters
        norm='l2',  # L2 normalization
        use_idf=True,
        smooth_idf=True
    )
    
    print("\n[2/2] Transforming text to features...")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print(f"\n✓ Feature matrix shape: {X_train_vec.shape}")
    print(f"✓ Vocabulary size: {len(vectorizer.vocabulary_):,}")
    
    return vectorizer, X_train_vec, X_test_vec


def train_enhanced_ensemble(X_train, y_train):
    """Train enhanced ensemble model with optimized hyperparameters."""
    print("\n" + "="*80)
    print("TRAINING ENHANCED ENSEMBLE MODEL")
    print("="*80)
    
    print("\n[1/5] Training Logistic Regression...")
    lr = LogisticRegression(
        C=10.0,  # Regularization strength
        max_iter=2000,
        solver='saga',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    lr.fit(X_train, y_train)
    print("✓ Logistic Regression trained")
    
    print("\n[2/5] Training Multinomial Naive Bayes...")
    nb = MultinomialNB(
        alpha=0.1,  # Smoothing parameter
        fit_prior=True
    )
    nb.fit(X_train, y_train)
    print("✓ Naive Bayes trained")
    
    print("\n[3/5] Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=50,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    print("✓ Random Forest trained")
    
    print("\n[4/5] Training Gradient Boosting...")
    gb = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=7,
        min_samples_split=5,
        min_samples_leaf=2,
        subsample=0.8,
        random_state=42
    )
    gb.fit(X_train, y_train)
    print("✓ Gradient Boosting trained")
    
    print("\n[5/5] Creating voting ensemble...")
    ensemble = VotingClassifier(
        estimators=[
            ('lr', lr),
            ('nb', nb),
            ('rf', rf),
            ('gb', gb)
        ],
        voting='soft',  # Use probability voting
        weights=[3, 1, 2, 2]  # Optimized weights
    )
    ensemble.fit(X_train, y_train)
    print("✓ Ensemble model created")
    
    return ensemble


def evaluate_model(model, X_test, y_test):
    """Comprehensive model evaluation."""
    print("\n" + "="*80)
    print("MODEL EVALUATION")
    print("="*80)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba[:, 1])
    
    print(f"\n✓ Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"✓ AUC-ROC Score: {auc:.4f}")
    
    # Classification report
    print("\n" + "-"*80)
    print("CLASSIFICATION REPORT")
    print("-"*80)
    print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))
    
    # Confusion matrix
    print("\n" + "-"*80)
    print("CONFUSION MATRIX")
    print("-"*80)
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nPredicted →  Fake    Real")
    print(f"Fake         {cm[0][0]:5d}   {cm[0][1]:5d}")
    print(f"Real         {cm[1][0]:5d}   {cm[1][1]:5d}")
    
    return accuracy, auc


def main():
    """Main training pipeline."""
    print("\n" + "="*80)
    print("ENHANCED FAKE NEWS DETECTION MODEL TRAINING")
    print("Optimized for both short and long text")
    print("="*80)
    
    # Load data
    df = load_and_prepare_data()
    
    # Split data
    print("\n" + "="*80)
    print("SPLITTING DATA")
    print("="*80)
    print("\n[1/1] Creating train/test split (80/20)...")
    
    X = df['processed_text'].values
    y = df['label'].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n✓ Training set: {len(X_train):,} articles")
    print(f"✓ Test set: {len(X_test):,} articles")
    
    # Create features
    vectorizer, X_train_vec, X_test_vec = create_enhanced_features(X_train, X_test)
    
    # Train model
    model = train_enhanced_ensemble(X_train_vec, y_train)
    
    # Evaluate
    accuracy, auc = evaluate_model(model, X_test_vec, y_test)
    
    # Save model
    print("\n" + "="*80)
    print("SAVING MODEL")
    print("="*80)
    
    os.makedirs('models', exist_ok=True)
    
    print("\n[1/2] Saving model...")
    joblib.dump(model, 'models/fake_news_model.pkl')
    print("✓ Model saved to: models/fake_news_model.pkl")
    
    print("\n[2/2] Saving vectorizer...")
    joblib.dump(vectorizer, 'models/vectorizer.pkl')
    print("✓ Vectorizer saved to: models/vectorizer.pkl")
    
    # Final summary
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"\n✓ Model Type: Enhanced Ensemble (4 algorithms)")
    print(f"✓ Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"✓ AUC-ROC: {auc:.4f}")
    print(f"✓ Features: {X_train_vec.shape[1]:,} TF-IDF features")
    print(f"✓ Training samples: {len(X_train):,}")
    print(f"\n✓ Model optimized for both short and long text!")
    print(f"✓ Ready for comprehensive testing!")


if __name__ == "__main__":
    main()
