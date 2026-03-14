## Elon Musk Tweet TSLA Stock Predictor

# RUNNING INSTRUCTIONS:
1. Have Python 3.X installed
2. Install dependencies: ```pip install pandas numpy yfinance nltk scikit-learn```
3. Run: ```python main.py```

# Inputs:
1. Elon Musk Tweets 2022
2. Market Data by yfinance

# Outputs:
1. tsla_daily_predictions

where each trading day will be labelled ```y = 1``` if it closes higher than it opens.

2. F1 Scores
3. Most and Least Positive Features
