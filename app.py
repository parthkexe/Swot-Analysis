# app.py
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from swot_tool import analyze, fetch_fundamentals_yf, _format_currency_maybe_inr

st.set_page_config(page_title="SWOT Tool", layout="wide")
st.title("SWOT-Tool — Quick Stock Analysis (MVP)")

with st.sidebar:
    st.header("Inputs")
    ticker = st.text_input("Ticker (yfinance)", value="RELIANCE.NS")
    company_name = st.text_input("Company name (for news)", value="Reliance Industries")
    screener_slug = st.text_input("Screener.in slug (optional)", value="reliance-industries-ltd")
    news_days = st.slider("News window (days)", min_value=1, max_value=30, value=7)
    run = st.button("Analyze")

@st.cache_data(ttl=300)
def run_analysis(tkr, cname, slug, ndays):
    return analyze(tkr, company_name=cname, screener_slug=slug, news_days=ndays)

if run:
    with st.spinner("Running analysis — fetching data..."):
        out = run_analysis(ticker, company_name, screener_slug, news_days)

    col1, col2 = st.columns([2, 3])
    with col1:
        st.subheader("Key metrics")
        fund = out.get("fundamentals", {})
        derived = out.get("derived", {})
        market_cap = fund.get("marketCap")
        pe = fund.get("trailingPE")
        dy = derived.get("dividend_metrics", {}).get("dividend_yield") or fund.get("dividendYield")

        st.write(f"**Ticker:** {out['meta'].get('ticker')}")
        st.write(f"**Company:** {out['meta'].get('company_name') or '—'}")
        st.write(f"**Market Cap:** {_format_currency_maybe_inr(market_cap, ticker=out['meta'].get('ticker'))}")
        st.write(f"**P/E (trailing):** {pe:.2f}" if pe else "P/E: N/A")
        if dy is not None:
            try:
                st.write(f"**Dividend yield:** {dy:.2%}")
            except Exception:
                st.write(f"**Dividend yield:** {dy}")
        else:
            st.write("Dividend yield: N/A")

        st.markdown("---")
        st.subheader("Top Advice")
        advice = out.get("swot", {}).get("advice", [])
        if advice:
            for a in advice:
                st.info(a)
        else:
            st.write("No specific advice generated.")

    with col2:
        st.subheader("SWOT Summary")
        sw = out.get("swot", {})
        st.markdown("**Strengths**")
        for s in sw.get("strengths", [])[:8]:
            st.write("• " + s)
        st.markdown("**Weaknesses**")
        for s in sw.get("weaknesses", [])[:8]:
            st.write("• " + s)
        st.markdown("**Opportunities**")
        for s in sw.get("opportunities", [])[:8]:
            st.write("• " + s)
        st.markdown("**Threats**")
        for s in sw.get("threats", [])[:8]:
            st.write("• " + s)

    st.markdown("---")
    st.subheader("Charts & Evidence")

    try:
        yf_res = fetch_fundamentals_yf(ticker)
        hist = yf_res.get("price_history")
    except Exception:
        hist = None

    if hist is not None and not hist.empty:
        st.markdown("**Price history (last 1 year)**")
        fig1, ax1 = plt.subplots()
        col_name = None
        for c in ['Close', 'Adj Close', 'close']:
            if c in hist.columns:
                col_name = c
                break
        if col_name:
            ax1.plot(pd.to_datetime(hist.index), hist[col_name])
        else:
            ax1.plot(pd.to_datetime(hist.index), hist.iloc[:, 0])
        ax1.set_title(f"{ticker} Price")
        ax1.grid(True)
        ax1.set_ylabel("Price")
        st.pyplot(fig1)

    divs = out.get("dividend_list", [])
    if divs:
        st.markdown("**Dividend history (most recent payouts)**")
        ddf = pd.DataFrame(divs)
        ddf['date'] = pd.to_datetime(ddf['date'], errors='coerce')
        if not ddf.empty:
            dsum = ddf.groupby(ddf['date'].dt.year)['dividend'].sum().sort_index(ascending=False).head(6)
            fig2, ax2 = plt.subplots()
            ax2.bar(dsum.index.astype(str), dsum.values)
            ax2.set_title("Annual dividend (sum by year)")
            ax2.set_ylabel("Dividend amount (currency units)")
            st.pyplot(fig2)

    sentiment = out.get("news_sentiment", {})
    pos = sentiment.get("pos", 0)
    neg = sentiment.get("neg", 0)
    neu = sentiment.get("neutral", 0)
    st.markdown("**News sentiment (headlines count)**")
    fig3, ax3 = plt.subplots()
    ax3.bar(['positive', 'neutral', 'negative'], [pos, neu, neg])
    ax3.set_title("Headline sentiment counts")
    ax3.set_ylabel("Count")
    st.pyplot(fig3)

    sh = out.get("shareholding", {})
    keys = []
    values = []
    for k in ['promoter', 'fii', 'mf', 'retail']:
        v = sh.get(k)
        if v is not None:
            keys.append(k.capitalize())
            values.append(v * 100 if v <= 1 else v)
    if keys:
        st.markdown("**Shareholding snapshot**")
        fig4, ax4 = plt.subplots()
        ax4.bar(keys, values)
        ax4.set_ylabel("Percent")
        st.pyplot(fig4)

    chart_adv = out.get("chart_advice", []) or []
    if chart_adv:
        st.markdown("---")
        st.subheader("Chart-based Signals")
        for ca in chart_adv:
            st.warning(ca)

    st.markdown("---")
    with st.expander("Show raw JSON output"):
        st.json(out)
else:
    st.write("Enter inputs on the left and click Analyze.")
