
# Stockipedia Pro - Streamlit App (single-file)

Run locally:
1. python3 -m venv venv
2. source venv/bin/activate
3. pip install -r requirements.txt
4. streamlit run streamlit_stockipedia_pro.py

Notes:
- Enter just the ticker (no exchange suffix). The app will try common suffixes automatically if needed.
- The app chooses historical data period automatically for better results.
- Provide FinancialModelingPrep API key in sidebar if you want news & fundamentals.
