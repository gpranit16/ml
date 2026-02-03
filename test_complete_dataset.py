"""
Complete Dataset Testing
Test model on ALL data from Fake.csv and True.csv
Extract 10 best examples of each type
"""

import pandas as pd
import joblib
import re
import os
from tqdm import tqdm

def preprocess_text(text: str) -> str:
    """Preprocess text (must match training preprocessing)."""
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-z\s\.\!\?]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def test_complete_dataset():
    """Test model on ALL data from CSV files."""
    print("\n" + "="*80)
    print("COMPLETE DATASET TESTING")
    print("Testing model on ALL 44,000+ articles")
    print("="*80)
    
    # Check if model exists
    if not os.path.exists('models/fake_news_model.pkl'):
        print("\n❌ ERROR: Model not found!")
        print("Please run: python train_model.py")
        return
    
    # Load model
    print("\n[1/6] Loading model and vectorizer...")
    model = joblib.load('models/fake_news_model.pkl')
    vectorizer = joblib.load('models/vectorizer.pkl')
    print("✓ Model loaded successfully!")
    
    # Load ALL CSV data
    print("\n[2/6] Loading ALL CSV data...")
    fake_df = pd.read_csv('data/Fake.csv')
    true_df = pd.read_csv('data/True.csv')
    print(f"✓ Loaded {len(fake_df):,} fake news articles")
    print(f"✓ Loaded {len(true_df):,} real news articles")
    print(f"✓ Total articles to test: {len(fake_df) + len(true_df):,}")
    
    # Test ALL fake news
    print("\n[3/6] Testing ALL FAKE news articles...")
    print("="*80)
    
    fake_results = []
    fake_correct = 0
    
    for idx, row in tqdm(fake_df.iterrows(), total=len(fake_df), desc="Testing Fake News"):
        title = str(row['title'])
        text = str(row['text'])
        combined = title + ' ' + text
        
        # Predict
        processed = preprocess_text(combined)
        vec = vectorizer.transform([processed])
        pred = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]
        
        result = "REAL" if pred == 1 else "FAKE"
        fake_conf = proba[0] * 100
        real_conf = proba[1] * 100
        
        is_correct = (result == "FAKE")
        if is_correct:
            fake_correct += 1
        
        fake_results.append({
            'title': title,
            'text': text[:500],  # First 500 chars
            'predicted': result,
            'fake_conf': fake_conf,
            'real_conf': real_conf,
            'correct': is_correct
        })
    
    fake_accuracy = (fake_correct / len(fake_df)) * 100
    print(f"\n✓ Fake News Detection: {fake_correct:,}/{len(fake_df):,} correct ({fake_accuracy:.2f}%)")
    
    # Test ALL real news
    print("\n[4/6] Testing ALL REAL news articles...")
    print("="*80)
    
    real_results = []
    real_correct = 0
    
    for idx, row in tqdm(true_df.iterrows(), total=len(true_df), desc="Testing Real News"):
        title = str(row['title'])
        text = str(row['text'])
        combined = title + ' ' + text
        
        # Predict
        processed = preprocess_text(combined)
        vec = vectorizer.transform([processed])
        pred = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]
        
        result = "REAL" if pred == 1 else "FAKE"
        fake_conf = proba[0] * 100
        real_conf = proba[1] * 100
        
        is_correct = (result == "REAL")
        if is_correct:
            real_correct += 1
        
        real_results.append({
            'title': title,
            'text': text[:500],  # First 500 chars
            'predicted': result,
            'fake_conf': fake_conf,
            'real_conf': real_conf,
            'correct': is_correct
        })
    
    real_accuracy = (real_correct / len(true_df)) * 100
    print(f"\n✓ Real News Detection: {real_correct:,}/{len(true_df):,} correct ({real_accuracy:.2f}%)")
    
    # Overall summary
    print("\n[5/6] COMPLETE DATASET RESULTS")
    print("="*80)
    
    total_correct = fake_correct + real_correct
    total_articles = len(fake_df) + len(true_df)
    overall_accuracy = (total_correct / total_articles) * 100
    
    print(f"\nFake News Detection: {fake_correct:,}/{len(fake_df):,} ({fake_accuracy:.2f}%)")
    print(f"Real News Detection: {real_correct:,}/{len(true_df):,} ({real_accuracy:.2f}%)")
    print(f"\nOverall Accuracy: {total_correct:,}/{total_articles:,} ({overall_accuracy:.2f}%)")
    
    # Extract 10 best examples of each
    print("\n[6/6] Extracting 10 best examples of each type...")
    
    # Best fake news examples (highest fake confidence, correctly predicted)
    correct_fake = [r for r in fake_results if r['correct']]
    correct_fake.sort(key=lambda x: x['fake_conf'], reverse=True)
    best_fake = correct_fake[:10]
    
    # Best real news examples (highest real confidence, correctly predicted)
    correct_real = [r for r in real_results if r['correct']]
    correct_real.sort(key=lambda x: x['real_conf'], reverse=True)
    best_real = correct_real[:10]
    
    print(f"✓ Extracted 10 best fake news examples (avg confidence: {sum(r['fake_conf'] for r in best_fake)/10:.1f}%)")
    print(f"✓ Extracted 10 best real news examples (avg confidence: {sum(r['real_conf'] for r in best_real)/10:.1f}%)")
    
    # Save to markdown files
    print("\n" + "="*80)
    print("SAVING EXAMPLES TO MARKDOWN FILES")
    print("="*80)
    
    # Save fake news examples
    with open('fake_news_examples.md', 'w', encoding='utf-8') as f:
        f.write("# 10 Best Fake News Examples\n\n")
        f.write("These are the 10 best-detected fake news articles from the dataset.\n")
        f.write(f"All correctly predicted as FAKE with high confidence.\n\n")
        f.write("---\n\n")
        
        for i, example in enumerate(best_fake, 1):
            f.write(f"## Example {i}\n\n")
            f.write(f"**Title:** {example['title']}\n\n")
            f.write(f"**Text Preview:** {example['text']}...\n\n")
            f.write(f"**Model Prediction:** {example['predicted']}\n\n")
            f.write(f"**Confidence:**\n")
            f.write(f"- Fake: {example['fake_conf']:.1f}%\n")
            f.write(f"- Real: {example['real_conf']:.1f}%\n\n")
            f.write("---\n\n")
    
    print("✓ Saved fake news examples to: fake_news_examples.md")
    
    # Save real news examples
    with open('real_news_examples.md', 'w', encoding='utf-8') as f:
        f.write("# 10 Best Real News Examples\n\n")
        f.write("These are the 10 best-detected real news articles from the dataset.\n")
        f.write(f"All correctly predicted as REAL with high confidence.\n\n")
        f.write("---\n\n")
        
        for i, example in enumerate(best_real, 1):
            f.write(f"## Example {i}\n\n")
            f.write(f"**Title:** {example['title']}\n\n")
            f.write(f"**Text Preview:** {example['text']}...\n\n")
            f.write(f"**Model Prediction:** {example['predicted']}\n\n")
            f.write(f"**Confidence:**\n")
            f.write(f"- Fake: {example['fake_conf']:.1f}%\n")
            f.write(f"- Real: {example['real_conf']:.1f}%\n\n")
            f.write("---\n\n")
    
    print("✓ Saved real news examples to: real_news_examples.md")
    
    # Save complete results summary
    with open('complete_test_results.md', 'w', encoding='utf-8') as f:
        f.write("# Complete Dataset Testing Results\n\n")
        f.write("## Dataset Information\n\n")
        f.write(f"- **Fake News Articles:** {len(fake_df):,}\n")
        f.write(f"- **Real News Articles:** {len(true_df):,}\n")
        f.write(f"- **Total Articles Tested:** {total_articles:,}\n\n")
        f.write("## Model Performance\n\n")
        f.write(f"- **Fake News Detection:** {fake_correct:,}/{len(fake_df):,} ({fake_accuracy:.2f}%)\n")
        f.write(f"- **Real News Detection:** {real_correct:,}/{len(true_df):,} ({real_accuracy:.2f}%)\n")
        f.write(f"- **Overall Accuracy:** {total_correct:,}/{total_articles:,} ({overall_accuracy:.2f}%)\n\n")
        f.write("## Files Generated\n\n")
        f.write("- `fake_news_examples.md` - 10 best fake news examples\n")
        f.write("- `real_news_examples.md` - 10 best real news examples\n")
        f.write("- `complete_test_results.md` - This file\n\n")
        f.write("## Verdict\n\n")
        
        if overall_accuracy >= 95:
            f.write("✅ **EXCELLENT PERFORMANCE** - Model is production-ready!\n")
        elif overall_accuracy >= 90:
            f.write("✅ **VERY GOOD PERFORMANCE** - Model is working well!\n")
        elif overall_accuracy >= 85:
            f.write("⚠️ **GOOD PERFORMANCE** - Model is functional but could be improved.\n")
        else:
            f.write("❌ **NEEDS IMPROVEMENT** - Model requires retraining or adjustment.\n")
    
    print("✓ Saved complete results to: complete_test_results.md")
    
    # Final verdict
    print("\n" + "="*80)
    print("FINAL VERDICT")
    print("="*80)
    
    if overall_accuracy >= 95:
        print(f"\n✅ EXCELLENT: {overall_accuracy:.2f}% accuracy on {total_articles:,} articles")
        print("✅ Model is PERFECT and ready for production!")
    elif overall_accuracy >= 90:
        print(f"\n✅ VERY GOOD: {overall_accuracy:.2f}% accuracy on {total_articles:,} articles")
        print("✅ Model is working very well!")
    elif overall_accuracy >= 85:
        print(f"\n⚠️ GOOD: {overall_accuracy:.2f}% accuracy on {total_articles:,} articles")
        print("⚠️ Model is functional but could be improved")
    else:
        print(f"\n❌ NEEDS WORK: {overall_accuracy:.2f}% accuracy on {total_articles:,} articles")
        print("❌ Model needs retraining or adjustment")
    
    print(f"\n✓ All results saved to markdown files!")
    print(f"✓ Check fake_news_examples.md for 10 best fake news examples")
    print(f"✓ Check real_news_examples.md for 10 best real news examples")
    print(f"✓ Check complete_test_results.md for full summary")
    
    return overall_accuracy, best_fake, best_real


if __name__ == "__main__":
    try:
        from tqdm import tqdm
    except ImportError:
        print("\nInstalling tqdm for progress bars...")
        import subprocess
        subprocess.check_call(['pip', 'install', 'tqdm'])
        from tqdm import tqdm
    
    test_complete_dataset()
