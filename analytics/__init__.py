"""
analytics package
Exports all page modules so app.py can import them uniformly.
"""
from analytics import eda, volatility, forecasting, insights, sentiment_analysis
from analytics import prophet_report

__all__ = [
    "eda",
    "volatility",
    "forecasting",
    "insights",
    "sentiment_analysis",
    "prophet_report",
]