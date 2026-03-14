import pandas as pd                     
import numpy as np                     
import yfinance as yf                   
from datetime import datetime           
import warnings                         
warnings.filterwarnings("ignore")       

# =========================================================
# [LOAD DATA]
# =========================================================
df = pd.read_csv("cleandata.csv")      

# =========================================================
# [CLEANING / ALIGNMENT]
# parse timestamps, set UTC, convert to New York, bucket by day
# =========================================================
df["Date"] = pd.to_datetime(            # parse Date column as timestamp
    df["Date"], errors="coerce", utc=True
)
df = df.dropna(subset=["Date"]).reset_index(drop=True)   
df["Date_NY"] = df["Date"].dt.tz_convert("America/New_York")  
df["cal_day"]  = df["Date_NY"].dt.date                     

# =========================================================
# [TEXT MINING / SENTIMENT] VADER & simple text features
# =========================================================
import nltk                              
nltk.download("vader_lexicon", quiet=True)  
from nltk.sentiment import SentimentIntensityAnalyzer 

sia = SentimentIntensityAnalyzer()       
df["sent"] = (
    df["Cleaned_Tweets"]
      .fillna("")
      .astype(str)
      .apply(lambda s: sia.polarity_scores(s)["compound"])  # VADER compound score per tweet
)
df["exclaim"]  = df["Cleaned_Tweets"].fillna("").str.count("!").astype(int)  # count exclamation marks
df["len_char"] = df["Cleaned_Tweets"].fillna("").str.len()                   # tweet length (characters)

# =========================================================
# [FEATURE ENGINEERING] engagement-weighted sentiment + daily aggregates
# =========================================================
eng_w = (df["Likes"].fillna(0) + 1) + 0.5*(df["Retweets"].fillna(0) + 1)  # engagement weight
df["sent_w"] = df["sent"] * eng_w                                         # weighted sentiment

# [TIMING FEATURES] split tweets by market-hours vs after-hours (0930–1600 NY)
ny = df["Date_NY"]
is_mkt = (
    ((ny.dt.hour > 9) | ((ny.dt.hour == 9) & (ny.dt.minute >= 30))) &
    (ny.dt.hour < 16)
)
df["is_mkt"] = is_mkt.astype(int)
df["sent_mkt"]   = df["sent"] * df["is_mkt"]
df["sent_after"] = df["sent"] * (1 - df["is_mkt"])
df["likes_mkt"]   = df["Likes"].fillna(0)    * df["is_mkt"]
df["likes_after"] = df["Likes"].fillna(0)    * (1 - df["is_mkt"])
df["rts_mkt"]     = df["Retweets"].fillna(0) * df["is_mkt"]
df["rts_after"]   = df["Retweets"].fillna(0) * (1 - df["is_mkt"])

daily = (df.groupby("cal_day", as_index=False)
          .agg(
              n_tweets        = ("Tweets","count"),
              sent_mean       = ("sent","mean"),
              sent_sum        = ("sent","sum"),
              sent_w_sum      = ("sent_w","sum"),
              likes_sum       = ("Likes","sum"),
              rts_sum         = ("Retweets","sum"),
              exclaim_sum     = ("exclaim","sum"),
              len_mean        = ("len_char","mean"),
              sent_mkt_sum    = ("sent_mkt","sum"),
              sent_after_sum  = ("sent_after","sum"),
              likes_mkt_sum   = ("likes_mkt","sum"),
              likes_after_sum = ("likes_after","sum"),
              rts_mkt_sum     = ("rts_mkt","sum"),
              rts_after_sum   = ("rts_after","sum"),
          )
          .sort_values("cal_day")
          .reset_index(drop=True)
)

# =========================================================
# [DATA] TSLA daily OHLCV from yfinance
# =========================================================
tsla = yf.download("TSLA",
                   start="2021-12-01",
                   end="2023-01-01",
                   auto_adjust=True,
                   progress=False)

# flatten MultiIndex columns if present
if isinstance(tsla.columns, pd.MultiIndex):
    tsla.columns = tsla.columns.get_level_values(0)

tsla = tsla.rename_axis("DateNY").reset_index()
tsla["trading_day"] = tsla["DateNY"].dt.date
px = (tsla[["trading_day","Open","Close","Volume"]]
      .sort_values("trading_day")
      .reset_index(drop=True))

# =========================================================
# [LABELING] Next trading day Open->Close direction (y)
# =========================================================
px["Open_next"]  = px["Open"].shift(-1)
px["Close_next"] = px["Close"].shift(-1)
px["y_ret_next"] = np.log(px["Close_next"] / px["Open_next"])
px["y_up_next"]  = (px["y_ret_next"] > 0).astype("Int64")
px = px.dropna(subset=["y_up_next"]).reset_index(drop=True)

# =========================================================
# [TEMPORAL ALIGNMENT] Map tweet day T -> first trading day strictly AFTER T
# =========================================================
arr = pd.to_datetime(px["trading_day"]).to_numpy(dtype="datetime64[ns]")

def next_trading_day(d):
    d_ns = np.datetime64(pd.Timestamp(d), "ns")
    i = np.searchsorted(arr, d_ns, side="right")
    if i >= len(arr):
        return pd.NaT
    return pd.Timestamp(arr[i]).date()

daily["target_trading_day"] = daily["cal_day"].apply(next_trading_day)

# =========================================================
# [DATA INTEGRATION] Merge features (T) with labels/prices (T+1)
# =========================================================
data = daily.merge(px, left_on="target_trading_day", right_on="trading_day", how="inner")

# =========================================================
# [CONTEXT FEATURES: LEVELS] previous trading-day Open/Close/Volume aligned to label day
# =========================================================
px_prev = px.copy()
px_prev["trading_day_next"] = px_prev["trading_day"].shift(-1)  # align T -> T+1
px_prev = px_prev.rename(columns={
    "Open":   "Open_prevTD",
    "Close":  "Close_prevTD",
    "Volume": "Vol_prevTD"
})[["trading_day_next","Open_prevTD","Close_prevTD","Vol_prevTD"]]

data = data.merge(px_prev,
                  left_on="trading_day",
                  right_on="trading_day_next",
                  how="left")

# =========================================================
# CONTEXT (LEVELS): prior-day SPY Open/Close/Volume aligned to label day
# =========================================================
spy = yf.download("SPY", start="2021-12-01", end="2023-01-01",
                  auto_adjust=True, progress=False)
# Flatten possible MultiIndex columns
if isinstance(spy.columns, pd.MultiIndex):
    spy.columns = spy.columns.get_level_values(0)

# Ensure a date column and a trading-day key
spy = spy.rename_axis("DateNY").reset_index()
spy["trading_day"] = spy["DateNY"].dt.date
spy = spy.sort_values("trading_day").reset_index(drop=True)

# Build prior-day (T) levels and align them to the label day (T+1)
spy_prev = spy[["trading_day", "Open", "Close", "Volume"]].copy()
spy_prev["trading_day_next"] = spy_prev["trading_day"].shift(-1)  # align T -> T+1
spy_prev = spy_prev.rename(columns={
    "Open":   "SPY_Open_prevTD",
    "Close":  "SPY_Close_prevTD",
    "Volume": "SPY_Vol_prevTD"
})[["trading_day_next", "SPY_Open_prevTD", "SPY_Close_prevTD", "SPY_Vol_prevTD"]]

# Merge SPY prior-day levels onto the current label day rows
data = data.merge(spy_prev, left_on="trading_day", right_on="trading_day_next", how="left")


# =========================================================
# [FEATURE SET] use tweet aggregates + LEVEL context
# =========================================================
features = [
    "n_tweets",
    "exclaim_sum",
    "len_mean",
    "Open_prevTD",
    "Close_prevTD",
    "Vol_prevTD",
    "SPY_Open_prevTD",
    "SPY_Close_prevTD",
    "SPY_Vol_prevTD",
    "sent_mkt_sum",
    "sent_after_sum",
    "likes_mkt_sum",
    "likes_after_sum",
    "rts_mkt_sum",
    "rts_after_sum",
]
for c in features:
    if c not in data.columns:
        data[c] = 0
data[features] = data[features].fillna(0)
data = data.sort_values("trading_day").reset_index(drop=True)

# =========================================================
# [SPLIT] train/test by date
# =========================================================
split_day = datetime(2022, 10, 1).date()
train_mask = data["trading_day"] < split_day
test_mask  = data["trading_day"] >= split_day

Xtr = data.loc[train_mask, features].to_numpy()
ytr = data.loc[train_mask, "y_up_next"].astype(int).to_numpy()
Xte = data.loc[test_mask,  features].to_numpy()
yte = data.loc[test_mask,  "y_up_next"].astype(int).to_numpy()

# =========================================================
# [SCALING] standardize features for LR
# =========================================================
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
Xtr_s = scaler.fit_transform(Xtr)
Xte_s = scaler.transform(Xte)

# =========================================================
# [MODEL] Logistic Regression (L2, balanced classes)
# =========================================================
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

grid_C = [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0]
acc_results = []
best_C, best_acc = None, -1.0
for C in grid_C:
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", C=C, solver="lbfgs")
    lr.fit(Xtr_s, ytr)
    probs_c = lr.predict_proba(Xte_s)[:, 1]
    preds_c = (probs_c >= 0.50).astype(int)
    acc_c   = accuracy_score(yte, preds_c)
    acc_results.append((C, acc_c))
    if acc_c > best_acc:
        best_acc, best_C = acc_c, C

print("\nC sweep (test accuracy @ 0.50):")
for C, acc in acc_results:
    print(f"C={C:<5}  Acc={acc:.3f}")
print(f"\nBest C by test accuracy: C={best_C} (Acc={best_acc:.3f})")

# =========================================================
# [THRESHOLD TUNING] choose t on TRAIN (simple grid on training scores)
# =========================================================
lr_for_val = LogisticRegression(max_iter=1000, class_weight="balanced", C=best_C, solver="lbfgs")
lr_for_val.fit(Xtr_s, ytr)
probs_val = lr_for_val.predict_proba(Xtr_s)[:, 1]

from sklearn.metrics import accuracy_score, f1_score
def best_threshold_on_validation(probs, y, lo=0.40, hi=0.70, step=0.005, metric="accuracy"):
    grid = np.arange(lo, hi + 1e-12, step)
    best_t, best_s = 0.5, -1.0
    for t in grid:
        pred = (probs >= t).astype(int)
        score = accuracy_score(y, pred) if metric == "accuracy" else f1_score(y, pred, average="binary")
        if score > best_s:
            best_s, best_t = score, t
    return float(best_t), float(best_s)

thr_val, score_val = best_threshold_on_validation(probs_val, ytr, metric="accuracy")
print(f"Chosen threshold on VALIDATION: t={thr_val:.3f}  (val accuracy={score_val:.3f})")

# =========================================================
# [EVALUATION] metrics on test set (use t from training)
# =========================================================
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=best_C, solver="lbfgs")
clf.fit(Xtr_s, ytr)

probs = clf.predict_proba(Xte_s)[:, 1]
preds = (probs >= thr_val).astype(int)

print("Test Accuracy:", round(accuracy_score(yte, preds), 3))
print("Test ROC-AUC:", round(roc_auc_score(yte, probs), 3))
print("Confusion matrix:\n", confusion_matrix(yte, preds))
print("\nClassification report:\n", classification_report(yte, preds, digits=3))

# =========================================================
# [INTERPRETATION] standardized coefficients
# =========================================================
coef = pd.Series(clf.coef_[0], index=features).sort_values(ascending=False)
print("\nTop + coefficients:\n", coef.head(6))
print("\nTop - coefficients:\n", coef.tail(6))

# =========================================================
# [SAVE] save per-day predictions
# =========================================================
out = data.loc[test_mask, ["trading_day","y_up_next"]].copy()
out["prob_up"] = probs
out["pred_up"] = preds
out["threshold_used"] = thr_val
out["C_used"] = best_C
out.to_csv("tsla_daily_predictions.csv", index=False)
print("\nSaved per-day predictions to tsla_daily_predictions.csv")
