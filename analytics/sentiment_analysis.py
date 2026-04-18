import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Try preferred vaderSentiment first, fall back to NLTK's VADER if needed.
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer as _VaderAnalyzer

    def get_analyzer():
        return _VaderAnalyzer()

except ModuleNotFoundError:
    try:
        # NLTK's VADER (requires vader_lexicon to be downloaded)
        from nltk.sentiment.vader import SentimentIntensityAnalyzer as _NltkVader
        import nltk

        def get_analyzer():
            # Ensure the lexicon is present; download if missing.
            try:
                nltk.data.find("sentiment/vader_lexicon")
            except LookupError:
                nltk.download("vader_lexicon")
            return _NltkVader()

    except ModuleNotFoundError:
        # Neither package is available; provide a clear error when analyzer is requested.
        def get_analyzer():
            raise ModuleNotFoundError(
                "Neither 'vaderSentiment' nor NLTK VADER is available.\n"
                "Install with: pip install vaderSentiment  OR pip install nltk and download 'vader_lexicon'"
            )

from data.newsfetcher import fetch_news


# -------------------------------------------------
# Utility
# -------------------------------------------------
def analyze_sentiment(headlines):
    """Return list of compound sentiment scores for each headline.

    Uses the analyzer from get_analyzer(). If no analyzer is available this will
    raise ModuleNotFoundError so callers (UI) can show a helpful message.
    """
    analyzer = get_analyzer()
    return [analyzer.polarity_scores(h)["compound"] for h in headlines]


# -------------------------------------------------
# Main Render Function
# -------------------------------------------------
def render():
    st.title("🧠 NLP-Based Sentiment Analysis (News)")

    crypto = st.selectbox("Select Cryptocurrency", ["Bitcoin", "Ethereum"])

    news_df = fetch_news(crypto, limit=25)

    if news_df.empty:
        st.warning("No news data available.")
        return

    # Sentiment scores
    try:
        news_df["sentiment_score"] = analyze_sentiment(news_df["headline"])
    except ModuleNotFoundError as e:
        # Provide actionable guidance in the Streamlit UI and exit this view.
        st.error("Sentiment analyzer is not available: " + str(e))
        st.info("Quick fix: install vaderSentiment in your environment:\n`pip install vaderSentiment`\n"
                "Or ensure NLTK + 'vader_lexicon' are installed and available.")
        return

    # Sentiment labels
    news_df["sentiment"] = news_df["sentiment_score"].apply(
        lambda x: "Positive" if x > 0.05 else "Negative" if x < -0.05 else "Neutral"
    )

    # =================================================
    # Chart 31: Sentiment Distribution
    # =================================================
    st.subheader("Sentiment Distribution")

    sentiment_counts = news_df["sentiment"].value_counts()

    fig, ax = plt.subplots()
    sentiment_counts.plot(kind="bar", ax=ax)
    ax.set_ylabel("Number of Headlines")
    ax.set_title(f"{crypto} News Sentiment Distribution")
    st.pyplot(fig)

    # =================================================
    # Chart 32: Sentiment Score Trend
    # =================================================
    st.subheader("Headline-wise Sentiment Scores")

    fig, ax = plt.subplots()
    ax.plot(news_df["sentiment_score"].values, marker="o")
    ax.axhline(0, linestyle="--", color="black")
    ax.set_ylabel("Sentiment Score")
    ax.set_title("Sentiment Polarity per Headline")
    st.pyplot(fig)

    # =================================================
    # Insights
    # =================================================
    st.subheader("📌 Sentiment Insights")

    avg_sentiment = news_df["sentiment_score"].mean()

    if avg_sentiment > 0.05:
        st.success("Overall market sentiment is **POSITIVE 📈**")
    elif avg_sentiment < -0.05:
        st.error("Overall market sentiment is **NEGATIVE 📉**")
    else:
        st.info("Overall market sentiment is **NEUTRAL ⚖️**")

    st.markdown("### 📰 Recent Headlines")
    for _, row in news_df.head(5).iterrows():
        st.write(f"• **{row['headline']}**")
        st.caption(f"{row['source']} | {row['published']}")
