#!/usr/bin/env python3
"""
swot_tool.py — single-file MVP for rule-based SWOT analysis of a stock.

Requirements:
pip install yfinance pandas requests beautifulsoup4 lxml nltk tqdm python-dateutil

Run once:
python -c "import nltk; nltk.download('vader_lexicon')"
"""

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime, timedelta

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

# Sentiment (VADER)
try:
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
except Exception:
    import nltk

    nltk.download("vader_lexicon")
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

# -----------------------
# CONFIG / THRESHOLDS
# -----------------------
NEWS_WINDOW_DAYS = 7
DIVIDEND_YIELD_THRESHOLD = 0.02  # 2%
DIVIDEND_YEARS_THRESHOLD = 4  # >=4 of last 5 years
INSTITUTIONAL_DELTA_Q_THRESHOLD = 0.02  # 2 percentage points QoQ
PROMOTER_PLEDGE_THRESHOLD = 0.05  # 5% pledge flagged
VADER_POSITIVE = 0.25
VADER_NEGATIVE = -0.25

USER_AGENT = "swot-tool/1.0 (+https://example.local)"

# -----------------------
# UTIL
# -----------------------
def safe_get(url, params=None, headers=None, timeout=12):
    headers = headers or {}
    headers.setdefault("User-Agent", USER_AGENT)
    resp = requests.get(url, params=params, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def now_utc_iso():
    return datetime.utcnow().isoformat() + "Z"


# -----------------------
# FETCHERS
# -----------------------
def fetch_fundamentals_yf(ticker):
    tk = yf.Ticker(ticker)
    info = {}
    try:
        info = tk.info or {}
    except Exception:
        info = {}
    # dividends series
    try:
        divs = tk.dividends
    except Exception:
        divs = pd.Series(dtype=float)
    # price history last 1y
    try:
        hist = tk.history(period="1y", interval="1d", actions=False)
    except Exception:
        hist = pd.DataFrame()
    fin = {}
    try:
        fin = {
            "marketCap": info.get("marketCap"),
            "trailingPE": info.get("trailingPE"),
            "forwardPE": info.get("forwardPE"),
            "trailingEPS": info.get("trailingEps"),
            "beta": info.get("beta"),
            "shortName": info.get("shortName") or info.get("longName"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "previousClose": info.get("previousClose"),
            "regularMarketPrice": info.get("regularMarketPrice") or info.get("previousClose"),
            "dividendYield": info.get("dividendYield"),
            "returnOnEquity": info.get("returnOnEquity") or info.get("returnOnEquityTTM"),
        }
    except Exception:
        fin = {}
    # package dividends as list of dicts
    recent_divs = []
    try:
        for idx, val in divs.tail(50).items():
            recent_divs.append({"date": str(idx.date()), "dividend": float(val)})
    except Exception:
        recent_divs = []
    return {"info": fin, "dividends": recent_divs, "price_history": hist}


def fetch_shareholding_screener(slug):
    if not slug:
        return {"note": "no screener slug provided"}
    url = f"https://www.screener.in/company/{slug}/consolidated/"
    try:
        html = safe_get(url)
        soup = BeautifulSoup(html, "lxml")
        anchors = soup.find_all(lambda tag: tag.name in ("h3", "h2", "h4") and "Share" in tag.text and "holding" in tag.text)
        table = None
        if anchors:
            table = anchors[0].find_next("table")
        if not table:
            for tbl in soup.find_all("table"):
                if "Share" in tbl.get_text() and "pattern" in tbl.get_text():
                    table = tbl
                    break
        if not table:
            return {"error": "shareholding table not found on Screener (layout may have changed)"}
        rows = []
        for tr in table.find_all("tr"):
            cols = [c.get_text(strip=True) for c in tr.find_all(["th", "td"])]
            if cols:
                rows.append(cols)
        parsed = {"raw_table": rows}
        text = "\n".join([" | ".join(r) for r in rows])
        import re

        percents = {}
        for match in re.finditer(r"([A-Za-z &]+?)\s+([0-9]{1,2}\.?[0-9]*)\s?%", text):
            key = match.group(1).strip()
            val = float(match.group(2))
            percents[key] = val / 100.0
        mapping = {}
        for k, v in percents.items():
            kl = k.lower()
            if "promoter" in kl:
                mapping["promoter"] = v
            elif "fii" in kl or "foreign" in kl or "fpi" in kl:
                mapping["fii"] = mapping.get("fii", 0.0) + v
            elif "mutual" in kl or "mf" in kl:
                mapping["mf"] = mapping.get("mf", 0.0) + v
            elif "public" in kl or "retail" in kl:
                mapping["retail"] = v
            elif "pledge" in kl:
                mapping["pledge"] = v
        parsed.update(mapping)
        return parsed
    except Exception as e:
        return {"error": f"screener fetch failed: {repr(e)}"}


def fetch_news_google(company_query, days=7, limit=30):
    q = company_query + " finance OR company OR stock OR earnings"
    url = "https://news.google.com/search"
    params = {"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    html = safe_get(url, params=params)
    soup = BeautifulSoup(html, "lxml")
    items = []
    for a in soup.select("article h3 a")[:limit]:
        title = a.get_text(strip=True)
        href = a.get("href", "")
        if href.startswith("./"):
            href = "https://news.google.com" + href[1:]
        parent = a.find_parent("article")
        src = None
        published = None
        if parent:
            time_el = parent.find("time")
            if time_el and time_el.has_attr("datetime"):
                published = time_el["datetime"]
            src_span = parent.find("div", {"class": "SVJrMe"}) or parent.find("div", {"class": "QmrVtf"})
            if src_span:
                src = src_span.get_text(strip=True)
        items.append({"title": title, "url": href, "source": src, "publishedAt": published})
    return items


# -----------------------
# SENTIMENT
# -----------------------
VADER = SentimentIntensityAnalyzer()


def score_headlines_vader(headlines):
    pos = neg = neu = 0
    scores = []
    for h in headlines:
        title = (h.get("title") or "").strip()
        if not title:
            continue
        s = VADER.polarity_scores(title)
        comp = s["compound"]
        scores.append({"title": title, "compound": comp, "detail": s})
        if comp >= VADER_POSITIVE:
            pos += 1
        elif comp <= VADER_NEGATIVE:
            neg += 1
        else:
            neu += 1
    total = pos + neg + neu
    agg = (pos - neg) / total if total > 0 else 0.0
    return {"pos": pos, "neg": neg, "neutral": neu, "scores": scores, "aggregate": agg}


# -----------------------
# DERIVED METRICS
# -----------------------
def derive_dividend_metrics(dividends_list, current_price=None):
    years = defaultdict(float)
    for d in dividends_list:
        try:
            dt = datetime.fromisoformat(d["date"])
        except Exception:
            try:
                dt = datetime.strptime(d["date"], "%Y-%m-%d")
            except Exception:
                continue
        years[dt.year] += float(d.get("dividend", 0.0))
    current_year = datetime.utcnow().year
    last5 = [current_year - i for i in range(5)]
    paid_count = sum(1 for y in last5 if years.get(y, 0.0) > 0.0)
    last_year = current_year - 1
    last_annual = float(years.get(last_year, 0.0))
    computed_yield = None
    if current_price and last_annual > 0:
        try:
            computed_yield = last_annual / float(current_price)
        except Exception:
            computed_yield = None
    return {"years_paid_last_5": paid_count, "last_annual_dividend": last_annual, "computed_yield": computed_yield}


def price_returns(history_df):
    if history_df is None or history_df.empty:
        return {}
    h = history_df.copy()
    col = None
    for c in ["Close", "close", "Adj Close", "adjclose", "Adj Close**"]:
        if c in h.columns:
            col = c
            break
    if col is None:
        col = "Close"
    h.index = pd.to_datetime(h.index)
    now = h.index.max()

    def pct_since(days):
        start = now - timedelta(days=days)
        sub = h[h.index >= start]
        if sub.empty:
            earlier = h.iloc[0][col]
            latest = h.iloc[-1][col]
            return (latest - earlier) / earlier if earlier and earlier != 0 else None
        first = sub.iloc[0][col]
        latest = sub.iloc[-1][col]
        if first == 0:
            return None
        return (latest - first) / first

    return {
        "1m": pct_since(30),
        "3m": pct_since(90),
        "6m": pct_since(182),
        "1y": pct_since(365),
    }


# -----------------------
# NUMBER / CURRENCY FORMATTING
# -----------------------
def _format_number_short(n):
    try:
        if n is None:
            return "N/A"
        n = float(n)
    except Exception:
        return str(n)
    absn = abs(n)
    if absn >= 1e12:
        return f"{n/1e12:.2f}T"
    if absn >= 1e9:
        return f"{n/1e9:.2f}B"
    if absn >= 1e6:
        return f"{n/1e6:.2f}M"
    if absn >= 1e3:
        return f"{n/1e3:.2f}K"
    return f"{n:.0f}"


def _format_currency_maybe_inr(n, ticker=None):
    try:
        if n is None:
            return "N/A"
        n = float(n)
    except Exception:
        return str(n)

    if isinstance(ticker, str) and ticker.strip().upper().endswith(".NS"):
        crores = n / 1e7  # 1 crore = 10^7
        if crores >= 100:
            return f"₹{crores:,.0f} Cr"
        elif crores >= 10:
            return f"₹{crores:,.1f} Cr"
        else:
            return f"₹{crores:,.2f} Cr"
    else:
        return _format_number_short(n)


def _format_pct(x, precision=2):
    try:
        if x is None:
            return "N/A"
        return f"{float(x)*100:.{precision}f}%"
    except Exception:
        try:
            return f"{float(x):.{precision}f}"
        except Exception:
            return str(x)


def _format_returns_dict(rdict):
    if not rdict:
        return ["No price history available"]
    lines = []
    mapping = [("1m", "1 Month"), ("3m", "3 Months"), ("6m", "6 Months"), ("1y", "1 Year")]
    for key, label in mapping:
        val = rdict.get(key)
        if val is None:
            lines.append(f" - {label}: N/A")
        else:
            try:
                pct = float(val)
                lines.append(f" - {label}: {pct*100:.2f}%")
            except Exception:
                lines.append(f" - {label}: {val}")
    return lines


# -----------------------
# ADDITIONAL FINANCIALS (ROE, ROCE, revenue trend, 52-week stats)
# -----------------------
def fetch_additional_financials(ticker):
    tk = yf.Ticker(ticker)
    info = {}
    try:
        info = tk.info or {}
    except Exception:
        info = {}

    metrics = {}
    metrics["fiftyTwoWeekHigh"] = info.get("fiftyTwoWeekHigh")
    metrics["fiftyTwoWeekLow"] = info.get("fiftyTwoWeekLow")
    metrics["currentPrice"] = info.get("regularMarketPrice") or info.get("previousClose")

    try:
        fin_ann = tk.financials
    except Exception:
        fin_ann = pd.DataFrame()
    try:
        fin_q = tk.quarterly_financials
    except Exception:
        fin_q = pd.DataFrame()
    try:
        bs_ann = tk.balance_sheet
    except Exception:
        bs_ann = pd.DataFrame()
    try:
        bs_q = tk.quarterly_balance_sheet
    except Exception:
        bs_q = pd.DataFrame()

    def _get_row_value(df, keyword_list):
        if df is None or df.empty:
            return None
        for row_label in df.index:
            rl = str(row_label).lower()
            for kw in keyword_list:
                if kw in rl:
                    try:
                        return float(df.loc[row_label].iloc[0])
                    except Exception:
                        try:
                            val = df.loc[row_label].dropna().iloc[0]
                            return float(val)
                        except Exception:
                            continue
        return None

    revenue_ann = _get_row_value(fin_ann, ["total revenue", "totalrevenue", "revenue", "net revenue", "totalrevenues"])
    revenue_q = _get_row_value(fin_q, ["total revenue", "totalrevenue", "revenue", "net revenue"])
    metrics["revenue_annual_latest"] = revenue_ann
    metrics["revenue_quarter_latest"] = revenue_q

    net_income_ann = _get_row_value(fin_ann, ["net income", "netincome", "net income available"])
    metrics["net_income_annual_latest"] = net_income_ann

    equity_ann = _get_row_value(bs_ann, ["total stockholder", "total shareholders", "total stockholders", "total equity", "shareholders' equity"])
    metrics["total_equity_annual_latest"] = equity_ann

    roe = None
    try:
        if net_income_ann is not None and equity_ann is not None and abs(equity_ann) > 0:
            roe = net_income_ann / equity_ann
    except Exception:
        roe = None
    metrics["roe"] = roe

    ebit_ann = _get_row_value(fin_ann, ["ebit", "operating income", "operatingincome"])
    metrics["ebit_annual_latest"] = ebit_ann

    assets_ann = _get_row_value(bs_ann, ["total assets", "totalassets", "assets"])
    current_liab_ann = _get_row_value(bs_ann, ["current liabilities", "currentliabilities"])
    roce = None
    try:
        if ebit_ann is not None and assets_ann is not None and current_liab_ann is not None:
            cap_employed = assets_ann - current_liab_ann
            if cap_employed and cap_employed != 0:
                roce = ebit_ann / cap_employed
    except Exception:
        roce = None
    metrics["roce"] = roce
    metrics["total_assets_annual_latest"] = assets_ann
    metrics["current_liabilities_annual_latest"] = current_liab_ann

    rev_yoy = None
    try:
        if not fin_ann.empty:
            cols = list(fin_ann.columns)
            if len(cols) >= 2:
                for row_label in fin_ann.index:
                    rl = str(row_label).lower()
                    if any(k in rl for k in ["total revenue", "totalrevenue", "revenue", "net revenue"]):
                        try:
                            v_recent = fin_ann.loc[row_label].iloc[0]
                            v_prev = fin_ann.loc[row_label].iloc[1]
                            if v_prev and v_prev != 0:
                                rev_yoy = (float(v_recent) - float(v_prev)) / float(v_prev)
                        except Exception:
                            rev_yoy = None
                        break
    except Exception:
        rev_yoy = None
    metrics["revenue_yoy"] = rev_yoy

    q_rev_trend = None
    try:
        if not fin_q.empty:
            rev_row = None
            for row_label in fin_q.index:
                rl = str(row_label).lower()
                if any(k in rl for k in ["total revenue", "totalrevenue", "revenue", "net revenue"]):
                    rev_row = fin_q.loc[row_label]
                    break
            if rev_row is not None:
                vals = [float(x) for x in rev_row.dropna().tolist()[:4]]
                if len(vals) >= 2:
                    if len(vals) >= 4:
                        last_two = sum(vals[0:2]) / 2.0
                        prev_two = sum(vals[2:4]) / 2.0
                        q_rev_trend = (last_two - prev_two) / prev_two if prev_two and prev_two != 0 else None
                    else:
                        q_rev_trend = (vals[0] - vals[1]) / vals[1] if vals[1] and vals[1] != 0 else None
    except Exception:
        q_rev_trend = None
    metrics["revenue_qtr_trend"] = q_rev_trend

    return metrics


# -----------------------
# CHART-BASED ADVICE
# -----------------------
def generate_chart_advice(price_history_df, derived_returns, fundamentals, news_sentiment):
    adv = []
    r1 = derived_returns.get("1m")
    r3 = derived_returns.get("3m")
    r6 = derived_returns.get("6m")
    r1_pct = (r1 or 0) * 100
    r6_pct = (r6 or 0) * 100

    if r6 is not None and r6_pct > 25:
        adv.append(f"Strong 6-month momentum (~{r6_pct:.1f}%) — momentum strategies may favor riding the trend, but size positions cautiously.")
    if (r1 is not None and r1_pct < -5) and (r6 is not None and r6 > 0):
        adv.append(f"Short-term pullback (~{r1_pct:.1f}% in 1 month) inside a positive 6-month trend — consider 'buy the dip' with tight stops.")
    if r1 is not None and r1_pct > 30 and r6 is not None and r6_pct > 60:
        adv.append("Very rapid recent run-up — risk of short-term correction. Consider trimming size and set stop-losses.")

    beta = fundamentals.get("beta")
    if beta is not None:
        try:
            beta = float(beta)
            if beta >= 1.5:
                adv.append(f"High beta (~{beta:.2f}) — expect larger swings. Use smaller position sizing or hedges.")
            elif beta <= 0.7:
                adv.append(f"Low beta (~{beta:.2f}) — less volatile, might suit conservative allocations.")
        except Exception:
            pass

    pe = fundamentals.get("trailingPE")
    if pe:
        try:
            pe = float(pe)
            if pe < 8:
                adv.append(f"Low P/E (~{pe:.1f}) vs market — could be value opportunity; verify quality and balance-sheet health.")
            elif pe > 30:
                adv.append(f"High P/E (~{pe:.1f}) — priced for growth; ensure growth expectations are realistic.")
        except Exception:
            pass

    agg = news_sentiment.get("aggregate", 0)
    if agg < -0.3 and (r1 is not None and r1_pct < -3):
        adv.append("Negative news plus short-term price weakness — avoid initiating new positions until clarity improves.")
    if agg > 0.3 and (r1 is not None and r1_pct > 3):
        adv.append("Positive news and price strength — momentum reinforced; consider adding on confirmed breakouts.")

    try:
        if price_history_df is not None and not price_history_df.empty:
            df = price_history_df.copy()
            col = next((c for c in ["Close", "close", "Adj Close", "Adj Close**"] if c in df.columns), None)
            if col:
                s = df[col].dropna()
                if len(s) >= 30:
                    sma30 = s.rolling(30).mean().iloc[-1]
                    latest = s.iloc[-1]
                    if latest < sma30 * 0.9:
                        adv.append("Price below 30-day moving average by >10% — short-term weakness; confirm support levels.")
    except Exception:
        pass

    seen = set()
    out = []
    for item in adv:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


# -----------------------
# SWOT ENGINE (improved)
# -----------------------
def swot_engine(metrics, shareholding, news_sentiment, fundamentals, extra_fin=None):
    strengths = []
    weaknesses = []
    opportunities = []
    threats = []
    advice = []

    dy = metrics.get("dividend_yield") or fundamentals.get("dividendYield") or metrics.get("computed_yield")
    years_paid = metrics.get("years_paid_last_5")
    if (years_paid and years_paid >= DIVIDEND_YEARS_THRESHOLD) and (dy and dy >= DIVIDEND_YIELD_THRESHOLD):
        strengths.append(f"Consistent dividend payer: paid dividends {years_paid}/5 recent years; yield ~{dy:.2%}")
        advice.append("Income-oriented investors: dividend consistency is a positive — consider allocation sized to income goals.")
    elif years_paid and years_paid >= DIVIDEND_YEARS_THRESHOLD:
        strengths.append(f"Consistent dividend history ({years_paid}/5 years) but yield is low ({(dy or 0):.2%})")

    # ROE / ROCE
    if extra_fin:
        roe = extra_fin.get("roe")
        roce = extra_fin.get("roce")
        if roe is not None:
            try:
                if roe > 0.15:
                    strengths.append(f"High ROE (~{roe:.2%}) — efficient at generating returns on equity.")
                elif roe < 0.05:
                    weaknesses.append(f"Low ROE (~{roe:.2%}) — poor equity returns; investigate margins and capital allocation.")
            except Exception:
                pass
        if roce is not None:
            try:
                if roce > 0.12:
                    strengths.append(f"Healthy ROCE (~{roce:.2%}) indicating efficient capital use.")
                elif roce < 0.06:
                    weaknesses.append(f"Weak ROCE (~{roce:.2%}) — low operating returns vs capital employed.")
            except Exception:
                pass

    # Revenue trends
    if extra_fin:
        rev_yoy = extra_fin.get("revenue_yoy")
        rev_qtr = extra_fin.get("revenue_qtr_trend")
        if rev_yoy is not None:
            try:
                if rev_yoy >= 0.08:
                    strengths.append(f"Strong annual revenue growth (~{rev_yoy:.1%} YoY).")
                elif rev_yoy <= -0.05:
                    weaknesses.append(f"Revenue decline YoY (~{rev_yoy:.1%}) — business may be contracting.")
            except Exception:
                pass
        if rev_qtr is not None:
            try:
                if rev_qtr >= 0.05:
                    strengths.append(f"Quarterly revenue trend positive (~{rev_qtr:.1%} over comparable prior quarters).")
                elif rev_qtr <= -0.03:
                    weaknesses.append(f"Quarterly revenue trend negative (~{rev_qtr:.1%}) — recent slowdown.")
            except Exception:
                pass

    # 52-week checks
    if extra_fin:
        low = extra_fin.get("fiftyTwoWeekLow")
        high = extra_fin.get("fiftyTwoWeekHigh")
        cur = extra_fin.get("currentPrice") or fundamentals.get("regularMarketPrice") or fundamentals.get("previousClose")
        try:
            if low and cur:
                if cur <= low * 1.05:
                    weaknesses.append(f"Price trading near 52-week low (current {cur}, low {low}) — downside risk / market concern.")
            if high and cur:
                if cur >= high * 0.95:
                    strengths.append(f"Price trading near 52-week high (current {cur}, high {high}) — strong market performance recently.")
        except Exception:
            pass

    # Promoter pledge & shareholding basic
    pledge = None
    if shareholding:
        pledge = shareholding.get("pledge") or shareholding.get("Pledge") or None
        if pledge and pledge >= PROMOTER_PLEDGE_THRESHOLD:
            weaknesses.append(f"Promoter pledge at {pledge:.2%} — governance/financial risk.")
            advice.append("Pledge risk: consider waiting for pledge reduction or further disclosures before new purchases.")

    pos = news_sentiment.get("pos", 0)
    neg = news_sentiment.get("neg", 0)
    agg = news_sentiment.get("aggregate", 0.0)
    if pos > neg:
        strengths.append(f"More positive headlines than negative in last {NEWS_WINDOW_DAYS} days ({pos} vs {neg}).")
    if neg > pos:
        threats.append(f"More negative headlines than positive in last {NEWS_WINDOW_DAYS} days ({neg} vs {pos}).")
        advice.append("Negative news spike: investigate articles and regulatory filings before adding to positions.")
    if agg >= 0.2:
        strengths.append("Overall recent news sentiment is positive.")
    elif agg <= -0.2:
        threats.append("Overall recent news sentiment is negative.")

    pe = fundamentals.get("trailingPE")
    if pe:
        try:
            pe = float(pe)
            if pe < 12:
                opportunities.append(f"Low P/E (trailing) ~{pe:.1f} — potential relative value.")
            elif pe > 30:
                weaknesses.append(f"High P/E (trailing) ~{pe:.1f} — valuation risk.")
        except Exception:
            pass

    pr = metrics.get("price_returns")
    if pr:
        try:
            r6 = pr.get("6m")
            if r6 is not None and r6 > 0.25:
                strengths.append(f"Strong 6-month price momentum (~{r6:.1%}).")
        except Exception:
            pass

    # Final summary advice
    if strengths and not threats and not weaknesses:
        advice.append("Overall signal: mostly positive. Consider position sizing per risk profile.")
    if weaknesses and not strengths and threats:
        advice.append("Overall signal: risk-heavy. Consider avoiding new longs or reduce size.")
    if strengths and threats:
        advice.append("Mixed signals: if long, consider trimming into strength-driven rallies and setting stop-losses for downside risk.")

    return {
        "strengths": strengths,
        "weaknesses": weaknesses,
        "opportunities": opportunities,
        "threats": threats,
        "advice": advice,
    }


# -----------------------
# ANALYSIS ORCHESTRATOR
# -----------------------
def analyze(ticker, company_name=None, screener_slug=None, news_days=NEWS_WINDOW_DAYS):
    out = {"meta": {"ticker": ticker, "company_name": company_name, "analyzedAt": now_utc_iso()}}

    # fundamentals & dividends
    yres = fetch_fundamentals_yf(ticker)
    out["fundamentals"] = yres.get("info", {})
    out["dividend_list"] = yres.get("dividends", [])

    price_now = out["fundamentals"].get("regularMarketPrice") or out["fundamentals"].get("previousClose")
    dividend_metrics = derive_dividend_metrics(out["dividend_list"], current_price=price_now)
    computed_yield = dividend_metrics.get("computed_yield")
    dividend_metrics["dividend_yield"] = computed_yield or out["fundamentals"].get("dividendYield")
    out["derived"] = {"dividend_metrics": dividend_metrics}

    hist = yres.get("price_history")
    pr = price_returns(hist)
    out["derived"]["price_returns"] = pr

    shareholding = fetch_shareholding_screener(screener_slug) if screener_slug else {"note": "no screener slug provided"}
    out["shareholding"] = shareholding

    # extra financials
    extra_fin = fetch_additional_financials(ticker)
    out["extra_financials"] = extra_fin

    # news & sentiment
    news_items = []
    if company_name:
        try:
            news_items = fetch_news_google(company_name, days=news_days)
            time.sleep(0.5)
        except Exception:
            news_items = []
    else:
        try:
            news_items = fetch_news_google(ticker, days=news_days)
            time.sleep(0.5)
        except Exception:
            news_items = []
    out["news_items"] = news_items
    sentiment = score_headlines_vader(news_items)
    out["news_sentiment"] = sentiment

    metrics = {
        "dividend_yield": dividend_metrics.get("dividend_yield"),
        "years_paid_last_5": dividend_metrics.get("years_paid_last_5"),
        "computed_yield": dividend_metrics.get("computed_yield"),
        "price_returns": pr,
    }

    # chart advice
    chart_advice = generate_chart_advice(yres.get("price_history"), pr, out["fundamentals"], sentiment)
    out["chart_advice"] = chart_advice

    swot = swot_engine(metrics, shareholding, sentiment, out["fundamentals"], extra_fin)
    if chart_advice:
        swot.setdefault("advice", [])
        for a in chart_advice:
            if a not in swot["advice"]:
                swot["advice"].append(a)

    out["swot"] = swot
    return out


# -----------------------
# HUMAN-FRIENDLY OUTPUT
# -----------------------
def pretty_print_report(result):
    meta = result.get("meta", {})
    ticker = meta.get("ticker", "")
    comp = meta.get("company_name") or ""
    comp_label = f" - {comp}" if comp else ""
    print("=" * 80)
    print(f"SWOT Analysis — {ticker}{comp_label}")
    print(f"Analyzed at: {meta.get('analyzedAt')}")
    print("=" * 80)

    sw = result.get("swot", {})

    def print_section(title, items):
        print("\n" + title)
        print("-" * len(title))
        if not items:
            print("  (none)")
            return
        for i, it in enumerate(items, 1):
            print(f"  {i}. {it}")

    print_section("STRENGTHS", sw.get("strengths", []))
    print_section("WEAKNESSES", sw.get("weaknesses", []))
    print_section("OPPORTUNITIES", sw.get("opportunities", []))
    print_section("THREATS", sw.get("threats", []))

    print("\nADVICE")
    print("------")
    advice_list = sw.get("advice", [])
    if not advice_list:
        print("  (none)")
    else:
        for a in advice_list:
            print(" - " + a)

    print("\nEVIDENCE (key metrics):")
    print("-----------------------")
    fund = result.get("fundamentals", {})

    market_cap = fund.get("marketCap")
    print(f" Market Cap: { _format_currency_maybe_inr(market_cap, ticker=result.get('meta',{}).get('ticker')) }")

    pe = fund.get("trailingPE")
    pe_str = f"{pe:.2f}" if (pe is not None and isinstance(pe, (int, float))) else (str(pe) if pe else "N/A")
    print(f" P/E (trailing): {pe_str}")

    dy = result.get("derived", {}).get("dividend_metrics", {}).get("dividend_yield")
    if dy is None:
        dy = fund.get("dividendYield")
    print(f" Dividend yield (computed or reported): { _format_pct(dy) }")

    yrs = result.get("derived", {}).get("dividend_metrics", {}).get("years_paid_last_5")
    yrs_str = str(yrs) if yrs is not None else "N/A"
    print(f" Dividend years paid (last 5): {yrs_str}")

    pr = result.get("derived", {}).get("price_returns")
    print(" Price returns:")
    for line in _format_returns_dict(pr):
        print(line)

    # Extra financials
    extra = result.get("extra_financials", {})
    if extra:
        roe = extra.get("roe")
        roce = extra.get("roce")
        rev_yoy = extra.get("revenue_yoy")
        rev_qtr = extra.get("revenue_qtr_trend")
        f52h = extra.get("fiftyTwoWeekHigh")
        f52l = extra.get("fiftyTwoWeekLow")
        curp = extra.get("currentPrice")
        print("\nADDITIONAL FINANCIALS:")
        print(f" ROE: {roe:.2%}" if roe is not None else " ROE: N/A")
        print(f" ROCE (approx): {roce:.2%}" if roce is not None else " ROCE (approx): N/A")
        if rev_yoy is not None:
            try:
                print(f" Revenue YoY (latest): {rev_yoy:.2%}")
            except Exception:
                print(f" Revenue YoY (latest): {rev_yoy}")
        else:
            print(" Revenue YoY (latest): N/A")
        if rev_qtr is not None:
            try:
                print(f" Revenue recent quarter trend: {rev_qtr:.2%}")
            except Exception:
                print(f" Revenue recent quarter trend: {rev_qtr}")
        else:
            print(" Revenue recent quarter trend: N/A")
        print(f" 52-week low / high: {f52l} / {f52h}")
        print(f" Current price (source): {curp}")

    news = result.get("news_sentiment", {})
    pos = news.get("pos", 0)
    neg = news.get("neg", 0)
    neu = news.get("neutral", 0)
    total_news = pos + neg + neu
    if total_news == 0:
        print(" News sentiment: No recent headlines found (Google News fallback returned none).")
    else:
        print(f" News sentiment: {pos} positive, {neg} negative, {neu} neutral (aggregate: {news.get('aggregate', 0):+.2f})")

    chart_adv = result.get("chart_advice", [])
    if chart_adv:
        print("\nCHART-BASED SIGNALS")
        print("-------------------")
        for c in chart_adv:
            print(" - " + c)

    print("=" * 80)


# -----------------------
# CLI
# -----------------------
def main():
    parser = argparse.ArgumentParser(description="Simple rule-based SWOT analysis for a stock (MVP).")
    parser.add_argument("--ticker", required=True, help="Ticker symbol for yfinance (e.g., RELIANCE.NS or AAPL)")
    parser.add_argument("--company-name", required=False, help="Company name for news search (e.g., 'Reliance Industries')")
    parser.add_argument("--screener-slug", required=False, help="Screener.in company slug (e.g., reliance-industries-ltd)")
    parser.add_argument("--news-days", type=int, default=NEWS_WINDOW_DAYS, help="Days of news to fetch (default 7)")
    parser.add_argument("--out-file", required=False, help="Save full JSON output to file")
    args = parser.parse_args()

    try:
        res = analyze(args.ticker, company_name=args.company_name, screener_slug=args.screener_slug, news_days=args.news_days)
    except Exception as e:
        print("Error during analysis:", repr(e))
        raise

    pretty_print_report(res)
    if args.out_file:
        with open(args.out_file, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, default=str)
        print(f"\nSaved JSON to {args.out_file}")


if __name__ == "__main__":
    main()
