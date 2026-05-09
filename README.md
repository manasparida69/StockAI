# 📈 StockAI – ML-Powered Stock Price Prediction Dashboard

A fully modernized stock market prediction system using ensemble machine learning algorithms, real-time data from Yahoo Finance, and a beautiful interactive web dashboard.

## 🚀 Quick Start (Local)

### Prerequisites
- Python **3.11** installed ([python.org](https://python.org)) — check **"Add Python to PATH"** during install

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the App
```bash
python app.py
```

### 3. Open in Browser
Visit `http://localhost:5000`

---

## ☁️ Free Deployment on Render.com

**Render.com** hosts the full app (Flask API + Dashboard) for free.

### Steps
1. Push this folder to a GitHub repository
2. Go to [render.com](https://render.com) → **New → Web Service**
3. Connect your GitHub repo
4. Set these settings:
   - **Runtime**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app`
5. Click **Deploy**

Your live URL will be: `https://your-app-name.onrender.com`

---

## 🤖 ML Models

| Model | Type | Strength |
|---|---|---|
| Random Forest | Ensemble | Non-linear, robust to outliers |
| Gradient Boosting | Boosting | Sequential error minimization |
| SVR (RBF Kernel) | Kernel Method | Strong generalisation |
| Linear Regression | Baseline | Fast & interpretable |

## 📊 Features Engineered

- Moving Averages: **MA-7, MA-21, MA-50**
- Exponential MAs: **EMA-12, EMA-26**
- **MACD** (momentum)
- **RSI** (Relative Strength Index – 14 day)
- **10-day Volatility**
- **Daily Returns**

## 🔌 API Endpoints

| Endpoint | Description |
|---|---|
| `GET /` | Dashboard UI |
| `GET /api/stock/<SYMBOL>` | Raw OHLCV data |
| `GET /api/predict/<SYMBOL>` | ML predictions + indicators |
| `GET /api/compare?symbols=AAPL,TSLA` | Multi-stock comparison |
| `GET /api/health` | Health check |

## 📁 Project Structure

```
StockPricePrediction/
├── app.py                    # Flask API + static file server
├── Procfile                  # Render/Heroku deployment config
├── runtime.txt               # Python 3.11 pin
├── requirements.txt          # Dependencies
├── dashboard/
│   ├── index.html            # Web dashboard
│   ├── style.css             # Dark glassmorphism UI
│   └── app.js                # Chart.js frontend
└── scripts/
    ├── fetch_stock_data.py   # yfinance downloader
    ├── preprocessing.py      # Feature engineering
    └── Algorithms/
        ├── regression_models.py
        ├── regression_helpers.py
        ├── rnn_lstm.py
        └── svm.py
```

## ⚠️ Disclaimer
For **educational purposes only**. Not financial advice.
