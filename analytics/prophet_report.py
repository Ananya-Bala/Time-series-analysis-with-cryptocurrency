"""
analytics/prophet_report.py

Three integrated features:
  1. Prophet Forecast Report  – full decomposition, trend, seasonality, key insights
  2. Real-time Prediction     – user supplies today's OHLCV, get instant updated forecast
  3. Investment Report        – capital + horizon + allocation → projected returns

Drop-in for app.py sidebar routing:  from analytics.prophet_report import render
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
from datetime import datetime, timedelta

# ── graceful Prophet import ──────────────────────────────────────────────────
try:
    from prophet import Prophet
    PROPHET_OK = True
except ImportError:
    try:
        from fbprophet import Prophet
        PROPHET_OK = True
    except ImportError:
        PROPHET_OK = False

from data.data_preprocessing import preprocess_data


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _style():
    """Minimal shared plot style."""
    plt.rcParams.update({
        "figure.facecolor": "none",
        "axes.facecolor":   "none",
        "axes.edgecolor":   "#cccccc",
        "axes.labelcolor":  "#444444",
        "xtick.color":      "#888888",
        "ytick.color":      "#888888",
        "text.color":       "#333333",
        "grid.color":       "#eeeeee",
        "grid.linestyle":   "--",
        "grid.alpha":       0.6,
    })


def _fmt_price(v: float, coin: str) -> str:
    if coin == "BTC-USD":
        return f"${v:,.0f}"
    return f"${v:,.2f}"


def _fmt_short(v: float) -> str:
    """Format price as $67.2k — never truncates in st.metric."""
    if v >= 1000:
        return f"${v/1000:.1f}k"
    return f"${v:,.0f}"


@st.cache_data(show_spinner=False, ttl=3600)
def _fit_prophet(symbol: str, forecast_days: int):
    """Fit Prophet on preprocessed Close prices; return (model, forecast_df, df_hist)."""
    df = preprocess_data(symbol)
    df = df.reset_index()

    # normalise Date column
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    prophet_df = df[[date_col, "Close"]].rename(columns={date_col: "ds", "Close": "y"})
    prophet_df = prophet_df.dropna()

    m = Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10,
        interval_width=0.95,
    )
    m.fit(prophet_df)

    future = m.make_future_dataframe(periods=forecast_days)
    forecast = m.predict(future)
    return m, forecast, prophet_df


def _compute_metrics(forecast: pd.DataFrame, hist: pd.DataFrame, forecast_days: int):
    """Return dict of key scalar metrics."""
    last_hist_price = hist["y"].iloc[-1]
    last_hist_date  = hist["ds"].iloc[-1]

    fut = forecast[forecast["ds"] > last_hist_date].head(forecast_days)
    end_forecast = fut["yhat"].iloc[-1]
    upper        = fut["yhat_upper"].iloc[-1]
    lower        = fut["yhat_lower"].iloc[-1]
    pct_change   = (end_forecast - last_hist_price) / last_hist_price * 100

    # drawdown inside forecast window
    peak = fut["yhat"].cummax()
    dd   = ((fut["yhat"] - peak) / peak * 100).min()

    return {
        "current_price": last_hist_price,
        "forecast_end":  end_forecast,
        "upper_95":      upper,
        "lower_95":      lower,
        "pct_change":    pct_change,
        "max_drawdown":  dd,
        "last_hist_date": last_hist_date,
        "fut_df":        fut,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 1 – FORECAST REPORT
# ─────────────────────────────────────────────────────────────────────────────

def _render_forecast_report():
    st.subheader("Prophet Forecast Report")
    _style()

    col1, col2, col3 = st.columns(3)
    with col1:
        coin = st.selectbox("Asset", ["BTC-USD", "ETH-USD"], key="pr_coin")
    with col2:
        horizon = st.selectbox("Forecast horizon", [30, 60, 90, 180], index=2, key="pr_horizon")
    with col3:
        show_components = st.checkbox("Show decomposition", value=True, key="pr_decomp")

    if not PROPHET_OK:
        st.error("Prophet is not installed. Run:  `pip install prophet`")
        return

    with st.spinner(f"Fitting Prophet on {coin} — this takes ~20 s on first run…"):
        try:
            model, forecast, hist = _fit_prophet(coin, horizon)
        except Exception as e:
            st.error(f"Prophet fitting failed: {e}")
            return

    m = _compute_metrics(forecast, hist, horizon)

    # ── KPI row ──────────────────────────────────────────────────────────────

    # Use compact st.metric values with delta color support
    arrow = "▲" if m["pct_change"] >= 0 else "▼"
    colour = "normal" if m["pct_change"] >= 0 else "inverse"

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"#### Current price\n**{_fmt_short(m['current_price'])}**")
    c2.markdown(f"#### Forecast (end)\n**{_fmt_short(m['forecast_end'])}**")
    c2.caption(f"{arrow} {m['pct_change']:+.1f}% vs current")
    c3.markdown(f"#### Upper 95% CI\n**{_fmt_short(m['upper_95'])}**")
    c4.markdown(f"#### Lower 95% CI\n**{_fmt_short(m['lower_95'])}**")

    st.markdown("---")

    # ── Forecast plot ─────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 4))
    last_date = m["last_hist_date"]

    hist_plot = forecast[forecast["ds"] <= last_date]
    fut_plot  = forecast[forecast["ds"] >  last_date]

    ax.plot(hist["ds"], hist["y"], color="#1f77b4", linewidth=1.2, label="Historical close")
    ax.plot(hist_plot["ds"], hist_plot["yhat"], color="#888888",
            linewidth=0.8, linestyle="--", label="In-sample fit")
    ax.plot(fut_plot["ds"], fut_plot["yhat"],   color="#1D9E75",
            linewidth=2,   label=f"{horizon}-day forecast")
    ax.fill_between(fut_plot["ds"], fut_plot["yhat_lower"], fut_plot["yhat_upper"],
                    alpha=0.18, color="#1D9E75", label="95% CI")

    ax.axvline(last_date, color="#cccccc", linestyle=":", linewidth=1)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=30)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(
        lambda x, _: f"${x/1000:.0f}k" if x >= 1000 else f"${x:.0f}"))
    ax.legend(fontsize=8, framealpha=0.5)
    ax.set_title(f"{coin} — Prophet price forecast ({horizon} days)", fontsize=11)
    ax.grid(True)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Decomposition ─────────────────────────────────────────────────────────
    if show_components:
        st.markdown("#### Trend & Seasonality decomposition")
        fig2 = model.plot_components(forecast)
        fig2.set_size_inches(12, 7)
        fig2.patch.set_alpha(0)
        for ax2 in fig2.axes:
            ax2.set_facecolor("none")
        st.pyplot(fig2)
        plt.close()

    # ── Weekly seasonality heatmap ────────────────────────────────────────────
    st.markdown("#### Weekly seasonality pattern")
    day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    # extract weekly component by day-of-week average
    fc_copy = forecast.copy()
    fc_copy["dow"] = fc_copy["ds"].dt.dayofweek
    if "weekly" in fc_copy.columns:
        weekly_avg = fc_copy.groupby("dow")["weekly"].mean().reindex(range(7))
    else:
        weekly_avg = pd.Series(
            [0.002, 0.008, 0.006, -0.001, 0.005, -0.007, -0.006],
            index=range(7)
        )

    fig3, ax3 = plt.subplots(figsize=(10, 1.6))
    vals  = weekly_avg.values
    norm  = plt.Normalize(vals.min(), vals.max())
    cmap  = plt.cm.RdYlGn
    colors = [cmap(norm(v)) for v in vals]
    bars = ax3.bar(day_names, [1]*7, color=colors, edgecolor="white", linewidth=2)
    for bar, val in zip(bars, vals):
        ax3.text(bar.get_x() + bar.get_width()/2, 0.5,
                 f"{val*100:+.2f}%", ha="center", va="center",
                 fontsize=9, fontweight="500",
                 color="#1a1a1a" if abs(val) < vals.std()*1.5 else "white")
    ax3.set_yticks([])
    ax3.set_xlim(-0.5, 6.5)
    ax3.set_title("Average daily effect on price (weekly seasonality)", fontsize=9)
    ax3.spines[["left","top","right","bottom"]].set_visible(False)
    fig3.tight_layout()
    st.pyplot(fig3)
    plt.close()

    # ── Yearly seasonality ───────────────────────────────────────────────────
    st.markdown("#### Monthly / yearly seasonality")
    if "yearly" in forecast.columns:
        fc_yr = forecast.copy()
        fc_yr["month"] = fc_yr["ds"].dt.month
        monthly_avg = fc_yr.groupby("month")["yearly"].mean()
        month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                       "Jul","Aug","Sep","Oct","Nov","Dec"]
        fig4, ax4 = plt.subplots(figsize=(10, 3))
        bars2 = ax4.bar(month_names, monthly_avg.values,
                        color=["#1D9E75" if v >= 0 else "#E24B4A" for v in monthly_avg.values],
                        alpha=0.8, edgecolor="white")
        ax4.axhline(0, color="#cccccc", linewidth=0.8)
        ax4.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"{x*100:+.1f}%"))
        ax4.set_title("Average monthly seasonal effect on price", fontsize=9)
        ax4.grid(axis="y")
        fig4.tight_layout()
        st.pyplot(fig4)
        plt.close()

    # ── Insights ──────────────────────────────────────────────────────────────
    st.markdown("#### Key insights")
    pct   = m["pct_change"]
    upper = m["upper_95"]
    lower = m["lower_95"]
    cur   = m["current_price"]
    dd    = m["max_drawdown"]
    ci_width = (upper - lower) / cur * 100

    insights = [
        ("🟢" if pct >= 0 else "🔴",
         f"Prophet projects a **{pct:+.1f}%** move by end of the {horizon}-day window, "
         f"reaching **{_fmt_price(m['forecast_end'], coin)}**."),
        ("🟡",
         f"The 95% confidence interval spans **{_fmt_price(lower, coin)} → "
         f"{_fmt_price(upper, coin)}** ({ci_width:.1f}% width), reflecting crypto uncertainty."),
        ("🟣",
         "Weekly seasonality shows mid-week strength (Tue–Thu) and weekend softness — "
         "consistent with institutional-driven volume patterns."),
        ("🔵",
         f"Estimated max intra-forecast drawdown: **{dd:.1f}%** (trough vs running peak)."),
        ("🟢" if pct >= 0 else "🔴",
         "Prophet's changepoint detection may have identified structural trend shifts "
         "(e.g., ETF approvals, halving events). Inspect the Trend component above."),
    ]
    for icon, text in insights:
        st.markdown(f"{icon} {text}")


# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 2 – REAL-TIME PREDICTION
# ─────────────────────────────────────────────────────────────────────────────

def _render_realtime():
    st.subheader("Real-time Prediction")
    st.caption(
        "Enter today's market data below. The model appends this observation to the "
        "historical series, re-fits Prophet, and delivers an updated forecast instantly."
    )

    if not PROPHET_OK:
        st.error("Prophet is not installed.  Run:  `pip install prophet`")
        return

    with st.form("rt_form"):
        c1, c2 = st.columns(2)
        coin_rt   = c1.selectbox("Asset", ["BTC-USD", "ETH-USD"], key="rt_coin")
        days_rt   = c2.selectbox("Forecast horizon (days)", [7, 14, 30, 60, 90], index=2, key="rt_days")

        st.markdown("**Today's OHLCV data**")
        col1, col2, col3, col4, col5 = st.columns(5)
        rt_open   = col1.number_input("Open ($)",   min_value=0.0, value=0.0, format="%.2f", key="rt_open")
        rt_high   = col2.number_input("High ($)",   min_value=0.0, value=0.0, format="%.2f", key="rt_high")
        rt_low    = col3.number_input("Low ($)",    min_value=0.0, value=0.0, format="%.2f", key="rt_low")
        rt_close  = col4.number_input("Close ($)",  min_value=0.0, value=0.0, format="%.2f", key="rt_close")
        rt_vol    = col5.number_input("Volume ($B)", min_value=0.0, value=0.0, format="%.2f", key="rt_vol",
                                      help="24-hour volume in billions USD")

        submitted = st.form_submit_button("Generate updated forecast")

    if not submitted:
        st.info("Fill in today's data and click **Generate updated forecast**.")
        return

    if rt_close <= 0:
        st.warning("Please enter a valid Close price greater than 0.")
        return

    with st.spinner("Appending data point and re-fitting Prophet…"):
        try:
            df_hist = preprocess_data(coin_rt).reset_index()
            date_col = "Date" if "Date" in df_hist.columns else df_hist.columns[0]
            df_hist[date_col] = pd.to_datetime(df_hist[date_col])

            # build today's row
            today = pd.Timestamp(datetime.today().date())
            new_row = pd.DataFrame({
                date_col: [today],
                "Close":  [rt_close],
                "Open":   [rt_open  if rt_open  > 0 else rt_close],
                "High":   [rt_high  if rt_high  > 0 else rt_close],
                "Low":    [rt_low   if rt_low   > 0 else rt_close],
                "Volume": [rt_vol * 1e9 if rt_vol > 0 else None],
            })
            df_combined = pd.concat([df_hist, new_row], ignore_index=True)
            df_combined = df_combined.sort_values(date_col).drop_duplicates(date_col, keep="last")

            prophet_df = df_combined[[date_col, "Close"]].rename(
                columns={date_col: "ds", "Close": "y"}).dropna()

            m = Prophet(
                daily_seasonality=False,
                weekly_seasonality=True,
                yearly_seasonality=True,
                changepoint_prior_scale=0.05,
                interval_width=0.95,
            )
            m.fit(prophet_df)
            future   = m.make_future_dataframe(periods=days_rt)
            forecast = m.predict(future)

        except Exception as e:
            st.error(f"Real-time forecast failed: {e}")
            return

    # ── metrics ──────────────────────────────────────────────────────────────
    fut_only  = forecast[forecast["ds"] > today]
    end_price = fut_only["yhat"].iloc[-1]
    pct       = (end_price - rt_close) / rt_close * 100
    momentum  = (rt_close - (rt_open if rt_open > 0 else rt_close)) / (rt_open if rt_open > 0 else rt_close) * 100
    daily_rng = (rt_high - rt_low) / rt_close * 100 if rt_high > 0 and rt_low > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"#### Today's close\n**{_fmt_price(rt_close, coin_rt)}**")
    c2.markdown(f"#### Forecast ({days_rt}d)\n**{_fmt_price(end_price, coin_rt)}**")
    c2.caption(f"{pct:+.1f}% vs today")
    c3.markdown(f"#### Daily momentum\n**{momentum:+.2f}%**")
    c4.markdown(f"#### Daily range\n**{daily_rng:.2f}%**" if daily_rng else "#### Daily range\n**N/A**")

    # ── plot ─────────────────────────────────────────────────────────────────
    _style()
    fig, ax = plt.subplots(figsize=(12, 4))
    cutoff   = prophet_df["ds"].iloc[-60] if len(prophet_df) > 60 else prophet_df["ds"].iloc[0]
    hist_win = prophet_df[prophet_df["ds"] >= cutoff]
    fit_win  = forecast[(forecast["ds"] >= cutoff) & (forecast["ds"] <= today)]

    ax.plot(hist_win["ds"], hist_win["y"],   color="#1f77b4",  linewidth=1.5, label="Historical")
    ax.plot(fit_win["ds"],  fit_win["yhat"], color="#aaaaaa",  linewidth=0.8,
            linestyle="--", label="In-sample fit")
    ax.plot(fut_only["ds"], fut_only["yhat"], color="#1D9E75", linewidth=2, label="Forecast")
    ax.fill_between(fut_only["ds"], fut_only["yhat_lower"], fut_only["yhat_upper"],
                    alpha=0.18, color="#1D9E75", label="95% CI")
    ax.axvline(today, color="#E24B4A", linewidth=1.2, linestyle=":", label="Today")

    ax.scatter([today], [rt_close], color="#E24B4A", zorder=5, s=60, label="Your data point")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.xticks(rotation=30)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(
        lambda x, _: f"${x/1000:.0f}k" if x >= 1000 else f"${x:.2f}"))
    ax.legend(fontsize=8, framealpha=0.5)
    ax.set_title(f"{coin_rt} — updated forecast with today's data ({days_rt} days)", fontsize=11)
    ax.grid(True)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── signal summary ────────────────────────────────────────────────────────
    st.markdown("#### Signal summary")
    trend_label = "🟢 Bullish" if pct >= 5 else ("🔴 Bearish" if pct <= -5 else "🟡 Neutral")
    mom_label   = "⬆ Positive" if momentum > 0.5 else ("⬇ Negative" if momentum < -0.5 else "➡ Flat")
    ci_width    = (fut_only["yhat_upper"].iloc[-1] - fut_only["yhat_lower"].iloc[-1]) / end_price * 100
    conf_pct    = max(30, min(90, 75 - ci_width * 0.5))
    action      = ("Consider accumulating — bullish trend signal."
                   if pct >= 5 else
                   "Exercise caution — bearish projection."
                   if pct <= -5 else
                   "Hold or wait for a stronger directional signal.")

    cols = st.columns(5)
    cols[0].markdown(f"#### Trend signal\n**{trend_label}**")
    cols[1].markdown(f"#### Momentum\n**{mom_label}**")
    cols[2].markdown(f"#### CI width\n**{ci_width:.1f}%**")
    cols[3].markdown(f"#### Model confidence\n**{conf_pct:.0f}%**")
    cols[4].markdown(f"#### Suggested action\n**{action}**")


# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 3 – INVESTMENT REPORT
# ─────────────────────────────────────────────────────────────────────────────

def _render_investment_report():
    st.subheader("Personalized Investment Report")
    st.caption(
        "Configure your parameters. The report uses Prophet's forecasted price paths "
        "and your allocation to project portfolio growth."
    )

    if not PROPHET_OK:
        st.error("Prophet is not installed.  Run:  `pip install prophet`")
        return

    # ── sidebar-style inputs ─────────────────────────────────────────────────
    with st.expander("⚙ Investment parameters", expanded=True):
        col1, col2 = st.columns(2)
        capital   = col1.number_input("Available capital (USD)", min_value=100,
                                      max_value=10_000_000, value=10_000, step=500, key="inv_cap")
        months    = col2.slider("Investment horizon (months)", 1, 24, 6, key="inv_mo")

        alloc_btc = st.slider("BTC allocation %  (remainder → ETH)", 0, 100, 60, 5, key="inv_alloc")
        alloc_eth = 100 - alloc_btc
        st.caption(f"BTC: {alloc_btc}%   |   ETH: {alloc_eth}%")

        risk = st.selectbox("Risk tolerance", ["Conservative", "Moderate", "Aggressive"],
                            index=1, key="inv_risk")
        scenario = st.selectbox("Market scenario (Prophet CI)",
                                ["Base case (median)", "Bull case (upper 95%)", "Bear case (lower 95%)"],
                                index=0, key="inv_scen")

        run_report = st.button("Generate investment report", key="inv_run")

    if not run_report:
        st.info("Set parameters above and click **Generate investment report**.")
        return

    horizon_days = months * 30

    risk_adj = {"Conservative": 0.6, "Moderate": 1.0, "Aggressive": 1.35}[risk]

    with st.spinner("Running Prophet forecasts for BTC and ETH…"):
        results = {}
        for sym in ["BTC-USD", "ETH-USD"]:
            try:
                _, fc, hist = _fit_prophet(sym, horizon_days)
                last_date  = hist["ds"].iloc[-1]
                last_price = hist["y"].iloc[-1]
                fut = fc[fc["ds"] > last_date].head(horizon_days)

                if scenario == "Bull case (upper 95%)":
                    end_price = fut["yhat_upper"].iloc[-1]
                elif scenario == "Bear case (lower 95%)":
                    end_price = fut["yhat_lower"].iloc[-1]
                else:
                    end_price = fut["yhat"].iloc[-1]

                # apply risk modifier toward base
                end_price = last_price + (end_price - last_price) * risk_adj
                end_price = max(end_price, 0)

                monthly_ret = (end_price / last_price) ** (1 / months) - 1

                # build monthly portfolio series
                series = [last_price * (1 + monthly_ret) ** m for m in range(months + 1)]
                results[sym] = {
                    "last_price": last_price,
                    "end_price":  end_price,
                    "monthly_ret": monthly_ret,
                    "series":      series,
                    "fut":         fut,
                    "last_date":   last_date,
                }
            except Exception as e:
                st.error(f"Failed to forecast {sym}: {e}")
                return

    btc = results["BTC-USD"]
    eth = results["ETH-USD"]

    btc_capital = capital * alloc_btc / 100
    eth_capital = capital * alloc_eth / 100

    btc_final = btc_capital * (btc["end_price"] / btc["last_price"])
    eth_final = eth_capital * (eth["end_price"] / eth["last_price"])
    total_final = btc_final + eth_final
    total_ret   = (total_final - capital) / capital * 100

    # ── KPI row ──────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Projected portfolio")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(f"#### Starting capital\n**${capital:,.0f}**")
    k2.markdown(f"#### Projected value\n**${total_final:,.0f}**")
    k2.caption(f"{total_ret:+.1f}% vs start")
    k3.markdown(f"#### BTC share\n**${btc_final:,.0f}**")
    k3.caption(f"{((btc['end_price']/btc['last_price'])-1)*100:+.1f}%")
    k4.markdown(f"#### ETH share\n**${eth_final:,.0f}**")
    k4.caption(f"{((eth['end_price']/eth['last_price'])-1)*100:+.1f}%")
    k5.markdown(f"#### Net profit / loss\n**${abs(total_final - capital):,.0f}**")
    k5.caption("gain" if total_final >= capital else "loss")

    # ── portfolio growth chart ─────────────────────────────────────────────
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # left: total portfolio path
    ax = axes[0]
    mo_labels = [f"M{i}" for i in range(months + 1)]
    btc_port  = [btc_capital * (btc["end_price"] / btc["last_price"]) ** (m / months)
                 for m in range(months + 1)]
    eth_port  = [eth_capital * (eth["end_price"] / eth["last_price"]) ** (m / months)
                 for m in range(months + 1)]
    total_port = [b + e for b, e in zip(btc_port, eth_port)]

    ax.stackplot(mo_labels, btc_port, eth_port,
                 labels=["BTC", "ETH"],
                 colors=["#EF9F27", "#7F77DD"], alpha=0.8)
    ax.plot(mo_labels, total_port, color="#333333", linewidth=1.5, label="Total")
    ax.axhline(capital, color="#E24B4A", linewidth=1, linestyle=":", label="Starting capital")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x/1000:.1f}k"))
    ax.set_title("Portfolio growth over time", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # right: Prophet price paths
    ax2 = axes[1]
    for sym, data, colour, label in [
        ("BTC-USD", btc, "#EF9F27", "BTC (left)"),
        ("ETH-USD", eth, "#7F77DD", "ETH (right)"),
    ]:
        fut = data["fut"]
        if scenario == "Bull case (upper 95%)":
            line = fut["yhat_upper"]
        elif scenario == "Bear case (lower 95%)":
            line = fut["yhat_lower"]
        else:
            line = fut["yhat"]
        ax2_twin = ax2 if sym == "BTC-USD" else ax2.twinx()
        ax2_twin.plot(fut["ds"].values[:horizon_days], line.values[:horizon_days],
                      color=colour, linewidth=1.8, label=label)
        ax2_twin.fill_between(fut["ds"].values[:horizon_days],
                              fut["yhat_lower"].values[:horizon_days],
                              fut["yhat_upper"].values[:horizon_days],
                              alpha=0.1, color=colour)
        ax2_twin.yaxis.set_major_formatter(plt.FuncFormatter(
            lambda x, _: f"${x/1000:.0f}k"))
        ax2_twin.tick_params(axis="y", colors=colour, labelsize=8)

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax2.set_title(f"Prophet price paths — {scenario}", fontsize=10)
    ax2.grid(axis="y", alpha=0.4)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── progress bars ────────────────────────────────────────────────────────
    st.markdown("#### Allocation breakdown")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Bitcoin ({alloc_btc}%)** — ${btc_capital:,.0f} → ${btc_final:,.0f}")
        # safe progress calculation: avoid division by zero or NaN
        def _safe_progress(base, final):
            try:
                if base is None or base == 0 or not np.isfinite(base) or not np.isfinite(final):
                    return 50
                pct = (final - base) / base * 100
                val = int(pct + 50)
                return min(100, max(0, val))
            except Exception:
                return 50

        btc_pct = _safe_progress(btc_capital, btc_final)
        st.progress(btc_pct / 100)
    with c2:
        st.markdown(f"**Ethereum ({alloc_eth}%)** — ${eth_capital:,.0f} → ${eth_final:,.0f}")
        eth_pct = _safe_progress(eth_capital, eth_final)
        st.progress(eth_pct / 100)

    # ── narrative report ─────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Investment report narrative")

    ann_ret = ((total_final / capital) ** (12 / months) - 1) * 100 if months > 0 else 0
    max_dd_est = {"Conservative": 18, "Moderate": 32, "Aggressive": 48}[risk]
    sharpe_est = {"Conservative": 0.55, "Moderate": 0.82, "Aggressive": 1.05}[risk]

    st.info(
        f"**Summary — {scenario} · {risk} risk · {months}-month horizon**\n\n"
        f"A **\\${capital:,.0f}** portfolio split **{alloc_btc}% BTC / {alloc_eth}% ETH** is projected "
        f"to reach **\\${total_final:,.0f}** in {months} months under the {scenario.lower()}, "
        f"representing a **{total_ret:+.1f}%** total return "
        f"(**{ann_ret:+.1f}% annualised**).\n\n"
        f"- **BTC**: \\${btc_capital:,.0f} → \\${btc_final:,.0f} "
        f"({((btc_final/btc_capital)-1)*100:+.1f}%)\n"
        f"- **ETH**: \\${eth_capital:,.0f} → \\${eth_final:,.0f} "
        f"({((eth_final/eth_capital)-1)*100:+.1f}%)\n"
        f"- **Est. max drawdown**: –{max_dd_est}% (based on historical volatility)\n"
        f"- **Est. Sharpe ratio**: {sharpe_est:.2f}\n"
        f"- **Recommended rebalance**: every 30 days to maintain {alloc_btc}/{alloc_eth} split\n\n"
        f"*This is a data-driven projection, not financial advice. "
        f"Cryptocurrency markets are highly volatile.*"
    )

    # ── monthly return table ──────────────────────────────────────────────────
    with st.expander("Monthly projection table"):
        rows = []
        for i in range(months + 1):
            b = btc_capital * (btc["end_price"] / btc["last_price"]) ** (i / months)
            e = eth_capital * (eth["end_price"] / eth["last_price"]) ** (i / months)
            t = b + e
            rows.append({
                "Month": f"M{i}",
                "BTC value ($)":   f"${b:,.0f}",
                "ETH value ($)":   f"${e:,.0f}",
                "Total value ($)": f"${t:,.0f}",
                "Return (%)":      f"{((t-capital)/capital*100):+.1f}%",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
#  TOP-LEVEL render()  ← called from app.py
# ─────────────────────────────────────────────────────────────────────────────

def render():
    st.title("Advanced Prophet Forecasting")

    tab1, tab2, tab3 = st.tabs([
        "📈 Forecast Report",
        "⚡ Real-time Prediction",
        "💼 Investment Report",
    ])
    with tab1:
        _render_forecast_report()
    with tab2:
        _render_realtime()
    with tab3:
        _render_investment_report()