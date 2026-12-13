"""NVIDIA stock statistics dashboard. Run with:  streamlit run app.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

GREEN, VIOLET = "#62a000", "#8b6cf0"
ACCENT, SURFACE, GRID, MUTED = "#76b900", "#131a15", "#253028", "#93a397"

st.set_page_config(page_title="NVIDIA Stock Analytics", page_icon="📈", layout="wide")

st.markdown(f"""
<style>
.stApp {{background: radial-gradient(1100px 500px at 8% -10%, #1d3309 0%, transparent 60%), #0a0f0c;}}
.block-container {{padding-top: 3rem; max-width: 1250px;}}
.hero {{border:1px solid {GRID}; border-left:6px solid {ACCENT}; border-radius:16px;
        padding:22px 28px; margin-bottom:18px;
        background:linear-gradient(120deg,#18240f,{SURFACE} 60%);}}
.hero h1 {{margin:0; padding:0; font-size:2.1rem; letter-spacing:-.5px;}}
.hero p {{margin:6px 0 0; color:{MUTED};}}
.cards {{display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; margin:6px 0 18px;}}
.card {{background:{SURFACE}; border:1px solid {GRID}; border-radius:14px; padding:16px 18px;
        transition:transform .15s, border-color .15s;}}
.card:hover {{transform:translateY(-3px); border-color:{ACCENT};}}
.card .label {{color:{MUTED}; font-size:.75rem; text-transform:uppercase; letter-spacing:.08em;}}
.card .value {{font-size:1.75rem; font-weight:700; line-height:1.35;}}
.card .note {{color:{MUTED}; font-size:.8rem;}}
.stTabs [data-baseweb="tab-list"] {{gap:6px;}}
.stTabs [data-baseweb="tab"] {{padding:6px 16px;}}
</style>
""", unsafe_allow_html=True)


def cards(items):
    html = "".join(
        f'<div class="card"><div class="label">{l}</div><div class="value">{v}</div>'
        f'<div class="note">{n}</div></div>' for l, v, n in items)
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)


def show(fig, title, height=380, **layout):
    fig.update_layout(
        title=dict(text=title, x=0.02), height=height,
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(color="#e8efe9"), margin=dict(l=70, r=20, t=60, b=55),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right"),
        **layout)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


@st.cache_data
def load(source):
    df = pd.read_csv(source)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")
    # Same steps as the notebook
    df["Daily_Return"] = df["Adj Close"].pct_change() * 100
    df = df.dropna(subset=["Daily_Return"]).copy()
    df["Absolute_Return"] = df["Daily_Return"].abs()
    return df


st.markdown('<div class="hero"><h1><span style="color:#76b900">NVIDIA</span> Stock Analytics</h1>'
            '<p>Price history, daily returns, probability and hypothesis tests</p></div>',
            unsafe_allow_html=True)

local = Path(__file__).with_name("NVDA.csv")
source = local if local.exists() else st.sidebar.file_uploader("Upload NVDA.csv", type="csv")
if source is None:
    st.info("Put NVDA.csv in the same folder as app.py, or upload it from the sidebar.")
    st.stop()
full = load(source)

first, last = full["Date"].min().date(), full["Date"].max().date()
start, end = st.slider("Date range", first, last, (first, last), format="MMM YYYY")
df = full[full["Date"].dt.date.between(start, end)]
if len(df) < 30:
    st.warning("Pick a wider date range (at least 30 trading days).")
    st.stop()
r = df["Daily_Return"]

cards([
    ("Latest adj. close", f"${df['Adj Close'].iloc[-1]:,.2f}", f"{df['Date'].iloc[-1]:%d %b %Y}"),
    ("Average daily return", f"{r.mean():.3f}%", f"median {r.median():.3f}%"),
    ("Daily volatility", f"{r.std():.2f}%", "standard deviation"),
    ("Positive days", f"{(r > 0).mean():.1%}", f"of {len(r):,} trading days"),
    ("Best / worst day", f"{r.max():+.1f}%", f"worst {r.min():+.1f}%"),
])

tabs = st.tabs(["📈 Price & volume", "📊 Returns", "🔗 Volume vs movement",
                "🎲 Probability", "🧪 Hypothesis tests", "🗂 Data"])

with tabs[0]:
    log = st.toggle("Logarithmic price scale (best for long periods)", value=True)
    fig = go.Figure(go.Scatter(x=df["Date"], y=df["Adj Close"], line=dict(color=GREEN, width=2),
                               hovertemplate="%{x|%d %b %Y}<br>$%{y:,.2f}<extra></extra>"))
    show(fig, "Adjusted close price (USD)", 420, yaxis_type="log" if log else "linear",
         yaxis_dtick=1 if log else None)
    month = df.set_index("Date")["Volume"].resample("MS").mean()
    fig = go.Figure(go.Bar(x=month.index, y=month, marker_color=GREEN,
                           hovertemplate="%{x|%b %Y}<br>%{y:.3s} shares<extra></extra>"))
    show(fig, "Average daily volume by month (shares)", 260)

with tabs[1]:
    mean, std = r.mean(), r.std()
    x = np.linspace(r.min(), r.max(), 300)
    fig = go.Figure([
        go.Histogram(x=r, nbinsx=80, histnorm="probability density", name="Actual returns",
                     marker=dict(color=GREEN, line=dict(color=SURFACE, width=1))),
        go.Scatter(x=x, y=stats.norm.pdf(x, mean, std), name="Normal curve",
                   line=dict(color=VIOLET, width=3))])
    show(fig, "Daily returns (%) compared with a Normal curve", 420)
    within = ((r >= mean - std) & (r <= mean + std)).mean()
    cards([
        ("Within 1 std deviation", f"{within:.1%}", "a Normal curve predicts 68.3%"),
        ("Mode", ", ".join(f"{m:.1f}%" for m in r.round(1).mode()[:3]), "rounded to 1 decimal"),
        ("Variance", f"{r.var():.2f}", "percent squared"),
    ])
    yearly = df.groupby(df["Date"].dt.year)["Daily_Return"].mean()
    fig = go.Figure(go.Bar(x=yearly.index, y=yearly, marker_color=GREEN,
                           hovertemplate="%{x}<br>%{y:.3f}%<extra></extra>"))
    show(fig, "Average daily return by year (%)", 280)

with tabs[2]:
    cov = df["Volume"].cov(df["Absolute_Return"])
    corr = df["Volume"].corr(df["Absolute_Return"])
    strength = "weak" if abs(corr) < 0.3 else "moderate" if abs(corr) < 0.7 else "strong"
    cards([
        ("Covariance", f"{cov:,.0f}", "shares × percentage points"),
        ("Correlation", f"{corr:.3f}", f"{strength} {'positive' if corr > 0 else 'negative'} relationship"),
    ])
    fig = go.Figure(go.Scattergl(
        x=df["Volume"], y=df["Absolute_Return"], mode="markers",
        marker=dict(color=GREEN, size=8, opacity=0.4), text=df["Date"].dt.strftime("%d %b %Y"),
        hovertemplate="%{text}<br>Volume %{x:.3s}<br>Move %{y:.2f}%<extra></extra>"))
    show(fig, "Trading volume vs size of daily price movement", 450,
         xaxis_title="Trading volume (shares)", yaxis_title="Absolute daily return (%)")
    st.caption("Covariance depends on the units, so use correlation to judge strength. "
               "Correlation does not show that volume causes price movements.")

with tabs[3]:
    left, right = st.columns(2)
    with left:
        st.subheader("Binomial: positive days")
        n = st.slider("Trading days", 1, 20, 5)
        k = st.slider("Positive days wanted", 0, n, min(4, n))
        p = (r > 0).mean()
        pmf = stats.binom.pmf(np.arange(n + 1), n, p)
        cards([(f"Exactly {k} of {n} positive", f"{pmf[k]:.2%}", f"chance of a positive day {p:.3f}")])
        fig = go.Figure(go.Bar(x=np.arange(n + 1), y=pmf,
                               marker_color=[GREEN if i == k else "#3b4a3f" for i in range(n + 1)]))
        show(fig, "Probability of each outcome", 300, yaxis_tickformat=".0%")
    with right:
        st.subheader("Poisson: large movements")
        limit = st.slider("A large movement is more than (%)", 1, 15, 4)
        days = st.slider("Window (trading days)", 5, 60, 20)
        lam = (r.abs() > limit).mean() * days
        counts = np.arange(int(stats.poisson.ppf(0.999, lam)) + 2)
        cards([("Zero large movements", f"{stats.poisson.pmf(0, lam):.2%}",
                f"average {lam:.2f} per {days} days")])
        fig = go.Figure(go.Bar(x=counts, y=stats.poisson.pmf(counts, lam), marker_color=GREEN))
        show(fig, "Probability of each count", 300, yaxis_tickformat=".0%")
    st.caption("Both models assume days are independent. Large price moves often cluster, "
               "so treat these as estimates.")


def verdict(p_value, yes, no):
    if p_value < 0.05:
        st.success(f"Reject H0: {yes} (p = {p_value:.3g})")
    else:
        st.info(f"Fail to reject H0: {no} (p = {p_value:.3g})")


with tabs[4]:
    st.subheader("Is the average daily return different from 0%?")
    t, p_value = stats.ttest_1samp(r, popmean=0)
    cards([("Sample average", f"{r.mean():.4f}%", "selected date range"), ("T-statistic", f"{t:.3f}", "one-sample test")])
    verdict(p_value, "the average return is significantly different from 0%.",
            "not enough evidence that the average differs from 0%.")

    st.subheader("Did the average return change between two periods?")
    st.caption("This test uses the full dataset, not the date range above.")
    lo, hi = first.year, last.year
    a, b = st.columns(2)
    y1 = a.slider("Period A", lo, hi, (max(lo, min(2015, hi)), max(lo, min(2019, hi))))
    y2 = b.slider("Period B", lo, hi, (max(lo, min(2020, hi)), max(lo, min(2025, hi))))
    old = full.loc[full["Date"].dt.year.between(*y1), "Daily_Return"]
    new = full.loc[full["Date"].dt.year.between(*y2), "Daily_Return"]
    if len(old) < 2 or len(new) < 2:
        st.warning("Each period needs at least 2 trading days.")
    else:
        t, p_value = stats.ttest_ind(old, new, equal_var=False)
        cards([("Period A average", f"{old.mean():.4f}%", f"{len(old):,} days"),
               ("Period B average", f"{new.mean():.4f}%", f"{len(new):,} days"),
               ("T-statistic", f"{t:.3f}", "Welch's t-test")])
        verdict(p_value, "the average returns are significantly different.",
                "not enough evidence of a difference.")

with tabs[5]:
    st.dataframe(df, hide_index=True)
    st.download_button("Download selected data", df.to_csv(index=False), "nvda_selected.csv", "text/csv")
