# 📈 NASDAQ Stock Forecasting (in progress)

> 🚧 **Work in progress.** The data pipeline, baselines and validation framework are done. The forecasting models (ARIMA, GARCH, XGBoost) are being built next.

Forecasting daily returns and volatility for **QQQ (NASDAQ-100), AAPL, MSFT and NVDA** (2014 to present), tested against simple baselines with **walk-forward validation**: no shuffled splits and no look-ahead.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-ARIMA-blue)
![arch](https://img.shields.io/badge/arch-GARCH-purple)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white)

## ✅ Done so far
- **Data pipeline:** downloads daily prices with `yfinance` and computes returns
- **Feature engineering:** lagged and rolling-window features
- **Three baselines** to beat before any model counts as useful
- **Walk-forward validation:** about 3 years of initial training, refit roughly monthly
- **Metrics:** RMSE, MAE, MASE and directional accuracy
- **Leak test:** a `pytest` check that fails if any feature uses future information

## 🔜 Next
- [ ] Volatility target and 3 to 5 more features
- [ ] ARIMA → GARCH → XGBoost models compared against the baselines
- [ ] Results table, figures and interpretation

## 📁 Structure
```
stock-forecast/
├── src/          # config, data, features, models, validation, metrics
├── scripts/      # download_data.py, run_baselines.py
├── notebooks/    # 01_eda.ipynb
├── tests/        # look-ahead leak test + split tests
└── reports/      # results and figures
```

## ▶️ Run it
```bash
cd stock-forecast
pip install -r requirements.txt
pytest                                   # all tests should pass
python scripts/download_data.py          # real prices → data/raw/prices.csv
python scripts/run_baselines.py          # baselines → reports/results.csv
```

## 👤 Author
**Vincent (Dung Hoang) Ngo**, Data Science & Finance, Arizona State University
[LinkedIn](http://linkedin.com/in/hoangdungngo) · [GitHub](https://github.com/NHDungxNo1)
