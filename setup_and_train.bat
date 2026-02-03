@echo off
echo Installing dependencies...
pip install flask flask-cors pandas numpy scikit-learn nltk joblib
echo.
echo Training model...
python train_model.py
echo.
echo Training complete!
pause
