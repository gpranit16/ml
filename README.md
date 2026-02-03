# 🔍 Fake News Detection System

A high-performance machine learning system that detect writing patterns in news articles to identify potential misinformation. Built with an ensemble of 4 machine learning models and 20,000 TF-IDF features, calibrated on over 44,000 real-world news articles.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/flask-3.0.0-green.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## 🌟 Key Features

- **Advanced Ensemble Architecture**: Combines Logistic Regression, Naive Bayes, Random Forest, and Gradient Boosting for robust predictions.
- **High Performance**: Achieves ~95% accuracy on balanced test datasets.
- **Full-Spectrum Analysis**: Uses 20,000 TF-IDF features (unigrams to 4-grams) to capture complex writing styles.
- **RESTful API**: Professional JSON endpoints for seamless integration.
- **Clean Web Interface**: Minimalist, responsive UI designed for simplicity and ease of use.
- **Pattern-Based Detection**: Focuses on *how* news is written rather than just *what* is said, making it effective for identifying sensationalist language.

## 🛠️ Tech Stack

- **ML Models**: Logistic Regression, Multinomial NB, Random Forest, Gradient Boosting.
- **Feature Engineering**: TF-IDF Vectorization (20,000 features, 4-grams).
- **Backend**: Python, Flask, Flask-CORS.
- **Preprocessing**: NLTK for text cleaning and tokenization.
- **Data Management**: Pandas & NumPy for large-scale data processing.

## 🚀 Quick Start & Setup

### 1. Repository Setup
```bash
git clone https://github.com/gpranit16/ml
cd ml
```

### 2. Environment Configuration
```bash
# Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 3. Training the Model (One-Time)
The model files are large and excluded from the repository. You must train it once locally (takes ~5 minutes).
```bash
python train_model.py
```
*Requires `Fake.csv` and `True.csv` in the `data/` directory.*

### 4. Launch Application
```bash
python app.py
```
Visit **http://localhost:5000** in your browser.

## 📊 Performance & Testing

The system has been verified on the complete dataset of 44,898 articles.

| Metric | Score |
| :--- | :--- |
| **Accuracy (Overall)** | **95.2%** |
| **Fake News Precision** | 96% |
| **Real News Precision** | 94% |
| **AUC-ROC** | 0.98 |

To run the comprehensive test suite:
```bash
python test_complete_dataset.py
```

## 📄 API Usage

### `POST /api/predict`
Analyze a news article for authenticity.

**Request:**
```json
{
  "text": "Your news article content here (preferably 100+ words)..."
}
```

**Response:**
```json
{
  "prediction": "FAKE",
  "confidence": {
    "fake": 98.4,
    "real": 1.6
  }
}
```

## 📁 Project Structure

- `app.py`: Flask API entry point.
- `train_model.py`: Script for training the ensemble model.
- `test_complete_dataset.py`: Performance validation script.
- `data/`: CSV datasets for training.
- `models/`: Destination for trained PKL files.
- `templates/`: HTML source for the web UI.
- `example.md`: Documented examples of detection in action.

## ⚠️ Important Disclaimer
This tool is an **educational AI project** that analyzes writing patterns. It is **NOT a fact-checker** and cannot verify the objective truth of claims. It should be used as a supplementary tool for media literacy, not as a final authority on information accuracy.

## 🤝 Contributing
Feel free to open issues or submit pull requests to improve the system's accuracy or interface.

## 📄 License
MIT License - Copyright (c) 2026
