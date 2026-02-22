from fastapi import FastAPI, HTTPException
import pandas as pd
import lightgbm as lgb
import joblib
import os
import uvicorn
import yfinance as yf

app = FastAPI()
MODEL_PATH = "model.pkl"

def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

# 特徴量を作る関数（学習と予測で共通にする）
def prepare_features(df):
    df = df.copy()
    df["SMA5"] = df["Close"].rolling(5).mean()
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA60"] = df["Close"].rolling(60).mean()
    df["SMA100"] = df["Close"].rolling(100).mean()
    # 必要に応じてMACDなどもここに追加
    return df.dropna()

@app.post("/train")
def train(ticker: str = "7203.T"): # デフォルトはトヨタ
    # 1. データをネットから取得
    df = yf.download(ticker, period="5y")
    if df.empty:
        raise HTTPException(status_code=400, detail="データが取得できませんでした")

    # 2. 特徴量作成
    df = prepare_features(df)
    df["future"] = df["Close"].shift(-5)
    df["Target"] = ((df["future"] - df["Close"]) / df["Close"] > 0.02).astype(int)
    df = df.dropna()

    features = ["Open","High","Low","Close","Volume","SMA5","SMA20","SMA60","SMA100"]
    X = df[features]
    y = df["Target"]

    # 3. 学習
    model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05)
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)

    return {"status": "success", "message": f"Model trained for {ticker}"}

@app.post("/predict")
def predict(ticker: str = "7203.T"):
    model = load_model()
    if model is None:
        raise HTTPException(status_code=400, detail="モデルがありません。先に学習させてください")

    df = yf.download(ticker, period="1y")
    df = prepare_features(df).tail(1)
    
    features = ["Open","High","Low","Close","Volume","SMA5","SMA20","SMA60","SMA100"]
    prob = model.predict_proba(df[features])[0][1]
    
    return {"ticker": ticker, "probability_up": float(prob)}

if __name__ == "__main__":
    # ローカルテスト用（Renderではここは無視されます）
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)