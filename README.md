# 📚 Library Book Demand Forecasting

Predicts which books/subjects will see high demand **before exam season**, so the college
library can stock the right number of copies in advance.

## Why this project stands out
Most student "dashboard" projects just visualize past data. This one **forecasts the future**
using time-series modeling and turns that forecast into an actionable recommendation
("buy N more copies of X before mid-sems") — which is a genuinely useful tool a real
library could adopt.

## Project structure
```
library-demand-forecasting/
├── data/
│   └── library_checkouts.csv      # synthetic 2-year checkout history (generated)
├── src/
│   ├── generate_data.py           # generates the synthetic dataset
│   ├── forecast.py                # CLI: Holt-Winters forecasting + stock recommendation
│   └── dashboard.py                # interactive Streamlit dashboard
├── requirements.txt
└── README.md
```

## How it works
1. **Data**: `generate_data.py` simulates 2 years of daily checkouts across 15 books /
   10 subjects, with built-in exam-season ramp-ups (checkouts rise ~3 weeks before each
   exam window) and weekday/weekend patterns. Replace this with your real library's
   circulation data (same column format) to make it production-ready.
2. **Forecasting**: `forecast.py` fits a **Holt-Winters Exponential Smoothing** model
   (captures trend + weekly seasonality) per book/subject and forecasts demand for the
   next N days, compared against a simple moving-average baseline.
3. **Stock recommendation**: Converts the demand forecast into a "buy X more copies"
   number, factoring in average loan duration (how many times one copy can be re-lent
   during the forecast window).
4. **Dashboard**: `dashboard.py` (Streamlit) lets you pick a subject/book, forecast
   horizon, and current stock, and see the forecast chart + recommendation live.

## Setup
```bash
pip install -r requirements.txt

# 1. Generate the dataset (already included, but regenerate anytime)
python src/generate_data.py

# 2. Run a forecast from the command line
python src/forecast.py --level subject --name "Machine Learning" --days 30 --copies 3

# 3. Launch the interactive dashboard
streamlit run src/dashboard.py
```

## Ideas to extend (for bonus marks / resume depth)
- Swap synthetic data for your **real library's circulation logs** (most college libraries
  use software like KOHA/SOUL — export checkout history as CSV).
- Add **SARIMA or Prophet** models and compare accuracy (MAE/RMSE) against Holt-Winters.
- Add **new-book cold-start prediction**: recommend initial stock for a newly added title
  using similarity to existing subjects (content-based filtering).
- Add **email/SMS alerts** to the librarian when a book is predicted to run out.
- Deploy the dashboard for free on **Streamlit Community Cloud** and add the live link
  to your resume.
- Add a **login for librarians** and let them input actual current stock counts (turns
  it into a genuinely usable internal tool, not just a demo).

## Tech stack
- Python, Pandas, NumPy
- statsmodels (Holt-Winters Exponential Smoothing)
- Plotly / Matplotlib for visualization
- Streamlit for the interactive dashboard
