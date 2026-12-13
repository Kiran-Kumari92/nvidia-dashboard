# NVIDIA Stock Analytics Dashboard

An interactive Streamlit dashboard that analyses NVIDIA's daily stock data.

## Features
- Price and trading volume charts with a date range filter
- Daily return statistics, compared with a Normal curve
- Covariance and correlation between volume and price movement
- Binomial and Poisson probability calculators
- One-sample and two-sample t-tests
- Data table with CSV download

## Tools
Python, Streamlit, pandas, NumPy, SciPy, Plotly

## Run it locally
    pip install -r requirements.txt
    streamlit run app.py

## Files
- `app.py`: the dashboard
- `NVDA.csv`: daily stock data
- `requirements.txt`: Python libraries
- `.streamlit/config.toml`: colour theme

## Live demo
(https://nvidia-dashboard.streamlit.app/)
