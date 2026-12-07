import pandas as pd
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from fredapi import Fred
import os
from dotenv import load_dotenv
import datetime
import io
import time
import re
import requests
import calendar
import math
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import logging
import collections

# ── Setup ─────────────────────────────────────────────────────────────────────
load_dotenv()

# FRED hard-limits each API key to 120 requests/minute - confirmed live: a 152-request burst got
# exactly 120 through and 31 "Too Many Requests" back (plus one malformed 429 page that fredapi
# surfaces as "mismatched tag: line 9, column 2" - the same ValueError-shaped "transient hiccup"
# the retry comments below describe). A full cold load needs ~150 FRED requests, and the old
# 1s/2s/4s retry backoff is far shorter than the 60s window, so exceeding it cascaded into a wall
# of "Could not load X" warnings (confirmed: moving the date slider did exactly that). This
# process-wide sliding-window limiter keeps every FRED request - fetch(), summary, SEP/ALFRED -
# under the cap, so requests queue briefly instead of failing. Lives in cache_resource so it
# survives reruns and is shared by every session and worker thread in this process.
FRED_MAX_PER_MIN = 110  # a little headroom under 120 for other dashboards sharing the key

class _SlidingWindowLimiter:
    def __init__(self, max_calls, period):
        self.max_calls, self.period = max_calls, period
        self.calls = collections.deque()
        self.lock = threading.Lock()
        self.blocked_until = 0.0

    def penalize(self, seconds):
        """FRED answered 429 anyway (another dashboard/session on the same key): pause ALL
        FRED requests together for a moment, so every thread waits out the same window in
        parallel instead of each series sleeping through its own stacked backoff."""
        with self.lock:
            self.blocked_until = max(self.blocked_until, time.monotonic() + seconds)

    def acquire(self):
        while True:
            with self.lock:
                now = time.monotonic()
                if now < self.blocked_until:
                    wait = self.blocked_until - now
                else:
                    while self.calls and now - self.calls[0] >= self.period:
                        self.calls.popleft()
                    if len(self.calls) < self.max_calls:
                        self.calls.append(now)
                        return
                    wait = self.period - (now - self.calls[0])
            time.sleep(max(wait, 0.05))

@st.cache_resource
def _fred_limiter():
    return _SlidingWindowLimiter(FRED_MAX_PER_MIN, 60.0)

class _RateLimitedFred(Fred):
    # every fredapi call (get_series, get_series_all_releases, vintage dates...) goes through
    # this one private method, so limiting here covers all of them
    def _Fred__fetch_data(self, url):
        _fred_limiter().acquire()
        return super()._Fred__fetch_data(url)

fred = _RateLimitedFred(api_key=os.getenv("FRED_API_KEY"))
EIA_API_KEY = os.getenv("EIA_API_KEY")

# ── Background prefetch ───────────────────────────────────────────────────────
# st.tabs renders every tab on every run (Streamlit has no lazy tabs), so a cold load used to
# walk all ~10 tabs' network calls one tab after another. Instead, the moment START/END are
# known, every independent loader is kicked off in background threads - the tabs then find
# their data already cached (or wait on the in-flight fetch; st.cache_data dedupes concurrent
# calls for the same key, confirmed live). ONLY side-effect-free loaders go through here: the
# threads have no ScriptRunContext, so an st.warning inside a prefetched function would be
# silently dropped instead of shown in its tab.
class _NoCtxWarningFilter(logging.Filter):
    # background cache fills log a harmless "missing ScriptRunContext" line per call
    def filter(self, record):
        return not (threading.current_thread().name.startswith("usa_bg")
                    and "missing ScriptRunContext" in record.getMessage())

@st.cache_resource
def _bg_pools():
    for name in ("streamlit.runtime.scriptrunner_utils.script_run_context",
                 "streamlit.runtime.scriptrunner.script_run_context"):
        logging.getLogger(name).addFilter(_NoCtxWarningFilter())
    # FRED gets its own pool so rate-limit queuing there can't starve the other sources
    return {"fred": ThreadPoolExecutor(max_workers=10, thread_name_prefix="usa_bg_fred"),
            "misc": ThreadPoolExecutor(max_workers=10, thread_name_prefix="usa_bg_misc")}

@st.cache_resource
def _bg_submitted():
    return {}

def _bg_call(fn, *args):
    try:
        fn(*args)
    except Exception:
        pass  # the tab's own call retries and surfaces the warning in the right place

def prefetch(fn, *args, pool="misc", every=1800):
    """Warm fn(*args)'s cache in the background, at most once per `every` seconds per key (so
    reruns don't keep re-submitting hundreds of cache hits that would compete for the GIL)."""
    key = (fn.__name__, args)
    seen = _bg_submitted()
    now = time.time()
    if now - seen.get(key, 0) < every:
        return
    seen[key] = now
    _bg_pools()[pool].submit(_bg_call, fn, *args)

# yf.download is NOT thread-safe: every call resets the module-global yfinance.shared._DFS
# dict it collects results into, so two overlapping downloads (a background prefetch and a tab,
# or two browser sessions) can hand one call the other's tickers. Serialize them process-wide.
@st.cache_resource
def _yf_lock():
    return threading.Lock()

def _yf_download(*args, **kwargs):
    with _yf_lock():
        return yf.download(*args, **kwargs)

st.set_page_config(page_title="US Macro Dashboard", layout="wide", page_icon="🇺🇸")

st.markdown("""
<style>
  .stApp { background-color: #0e1117; }
  .block-container { padding-top: 1rem; }
  .metric-card {
    background: #161b26; border: 1px solid #2a2f3e;
    border-radius: 8px; padding: 12px 16px; text-align: center;
  }
  .metric-label { font-size: 0.68rem; color: #8a94a6; letter-spacing: 0.08em;
                  text-transform: uppercase; margin-bottom: 3px; }
  .metric-value { font-size: 1.25rem; font-weight: 700; }
  .metric-delta { font-size: 0.72rem; margin-top: 2px; }
  .metric-asof { font-size: 0.6rem; color: #5f6b7e; margin-top: 3px; }
  .metric-z { font-size: 0.62rem; margin-top: 4px; padding-top: 4px;
              border-top: 1px solid #2a2f3e; display: flex; justify-content: center; gap: 8px; }
  .positive { color: #26a69a; }
  .negative { color: #ef5350; }
  .neutral  { color: #e0e0e0; }
  .section-header {
    font-size: 0.75rem; letter-spacing: 0.12em; text-transform: uppercase;
    color: #8a94a6; margin: 1.2rem 0 0.5rem;
    border-bottom: 1px solid #2a2f3e; padding-bottom: 4px;
  }
</style>
""", unsafe_allow_html=True)

TEMPLATE   = "plotly_dark"
PAPER_BG   = "#0e1117"
PLOT_BG    = "#161b26"
GRID_COLOR = "#2a2f3e"
RECESSION_COLOR = "rgba(180,60,60,0.12)"

# ── Helpers ───────────────────────────────────────────────────────────────────

def _fred_fetch_core(series_id: str, start: str, end: str = None):
    """Thread-safe core of fetch() - no Streamlit calls (st.warning isn't safe to call from a
    worker thread - it silently no-ops without a ScriptRunContext), so this is what fetch_many()
    below calls from inside a ThreadPoolExecutor. The download + retry lives in _fred_full(),
    which retries on ANY failure, not just rate-limit-shaped
    ones - fredapi occasionally raises a bare ValueError(None) (str(e) == "None") on a transient
    FRED-side hiccup (a malformed response during a brief server restart, a dropped connection),
    which is not a rate-limit message and would previously skip the retry entirely and fail on
    the very first attempt. Confirmed live: DGS1 (1-Year Treasury) failed this way once while
    being a completely healthy, currently-published series - a one-off transient issue, not a
    broken series. Returns (series_or_None, error_or_None)."""
    try:
        s = _fred_full(series_id)
    except Exception as e:
        return None, e
    return _slice_like_fred(s, start, end), None

def _slice_like_fred(s: pd.Series, start, end):
    """Cut a cached full history down to exactly what FRED's own observation_start/
    observation_end would have returned, so every downstream calc sees identical data. FRED
    rounds observation_start DOWN to the start of the period for monthly/quarterly/annual
    series (asking a monthly series for data from 2021-09-29 still returns the 2021-09-01
    point); daily and weekly series are a plain inclusive cut. Verified live against FRED's
    bounded responses: 112/112 identical across monthly, quarterly, weekly and daily series
    and awkward start dates (mid-month, 1st of month, Feb 29, a Sunday)."""
    idx = s.index
    pos = idx.searchsorted(pd.Timestamp(start)) if start else 0
    if start and pos > 0 and len(idx) > 2:
        step_days = pd.Series(idx[-25:]).diff().dt.days.median()
        if step_days >= 25:
            months = max(1, round(step_days / 30.44))
            if idx[pos - 1] + pd.DateOffset(months=months) > pd.Timestamp(start):
                pos -= 1
    out = s.iloc[pos:]
    return out.loc[:end] if end else out

def _is_fred_rate_limit(e):
    msg = str(e)
    return "Too Many Requests" in msg or "mismatched tag" in msg

FRED_FAILURE_MEMO_SECS = 120

@st.cache_resource
def _fred_recent_failures():
    return {}  # series_id -> (time, exception) of its last failed download

@st.cache_data(ttl=3600, show_spinner=False)
def _fred_full(series_id: str) -> pd.Series:
    """ONE cached full-history download per FRED series, shared by every caller: fetch(),
    fetch_many(), the summary cards and the FedWatch EFFR anchor. Callers slice to their own
    date range in memory, so (a) moving the date slider no longer re-downloads anything, and
    (b) a series used in several places (DGS10/DGS2/DGS30/M2SL were each downloaded up to 6x
    per cold load) is fetched once. Raises after 3 failed attempts - st.cache_data doesn't cache
    exceptions, so a transient failure is retried on the next call instead of being pinned as
    "no data" for the full TTL. Pure (no st.* calls), so it's safe to prefetch from a thread."""
    failures = _fred_recent_failures()
    recent = failures.get(series_id)
    if recent and time.time() - recent[0] < FRED_FAILURE_MEMO_SECS:
        # just failed (e.g. in the background prefetch) - fail fast with the same error instead
        # of making the tab sit through another full round of retries
        raise recent[1]
    last_exc = None
    for attempt in range(3):
        try:
            s = fred.get_series(series_id)
            failures.pop(series_id, None)
            return s
        except Exception as e:
            last_exc = e
            if attempt == 2:
                break
            if _is_fred_rate_limit(e):
                _fred_limiter().penalize(20)  # shared pause; acquire() waits it out
            else:
                time.sleep(2 ** attempt)  # 1s, 2s backoff for ordinary transient hiccups
    failures[series_id] = (time.time(), last_exc)
    raise last_exc

@st.cache_data(ttl=3600)
def fetch(series_id: str, label: str, start: str, end: str = None) -> pd.DataFrame:
    s, err = _fred_fetch_core(series_id, start, end)
    if err is not None:
        st.warning(f"Could not load {label} ({series_id}) after 3 attempts: {err}")
        return pd.DataFrame()
    df = pd.DataFrame({label: s.values}, index=pd.to_datetime(s.index))
    df.index.name = "date"
    return df

def fetch_many(jobs, max_workers=10):
    """Fetch several independent FRED series concurrently - drop-in for a dict comprehension of
    fetch() calls. `jobs` is a list of (series_id, label, start, end) tuples; returns
    {label: DataFrame}. Cached as a whole (it previously wasn't, so these ~70 series were
    re-downloaded on EVERY rerun - every widget click anywhere on the page)."""
    return _fetch_many_cached(tuple(tuple(j) for j in jobs), max_workers)

@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_many_cached(jobs, max_workers):
    results = {}
    # Workers only call the pure _fred_fetch_core; warnings are raised here on the calling
    # thread after all jobs finish (st.warning is a silent no-op inside a worker thread).
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="usa_bg_many") as pool:
        futures = {pool.submit(_fred_fetch_core, sid, start, end): (sid, label)
                   for sid, label, start, end in jobs}
        for fut in as_completed(futures):
            sid, label = futures[fut]
            s, err = fut.result()
            if err is not None:
                st.warning(f"Could not load {label} ({sid}) after 3 attempts: {err}")
                results[label] = pd.DataFrame()
            else:
                df = pd.DataFrame({label: s.values}, index=pd.to_datetime(s.index))
                df.index.name = "date"
                results[label] = df
    # as_completed order is nondeterministic; return in job order so any code iterating the
    # dict sees the same order every run
    return {label: results[label] for _sid, label, _s, _e in jobs}

@st.cache_data(ttl=3600)
def fetch_recessions(start: str, end: str) -> list:
    """Return list of (start, end) tuples for NBER recessions."""
    rec = fetch("USREC", "USREC", start, end)
    if rec.empty:
        return []
    periods, in_rec, rec_start = [], False, None
    for date, val in rec["USREC"].items():
        if val == 1 and not in_rec:
            in_rec, rec_start = True, date
        elif val == 0 and in_rec:
            periods.append((rec_start, date))
            in_rec = False
    if in_rec:
        periods.append((rec_start, rec.index[-1]))
    return periods

def add_recessions(fig, recessions, rows=None, cols=None):
    """Shade recession bands on a figure."""
    for r_start, r_end in recessions:
        if rows and cols:
            for row, col in zip(rows, cols):
                fig.add_vrect(x0=r_start, x1=r_end, fillcolor=RECESSION_COLOR,
                              layer="below", line_width=0, row=row, col=col)
        else:
            fig.add_vrect(x0=r_start, x1=r_end, fillcolor=RECESSION_COLOR,
                          layer="below", line_width=0)
    return fig

def add_ma_overlays(fig, full_df, col_name, start, end, row=None, col=None,
                     color_200d="#8a94a6", color_200w="#4fc3f7"):
    """200-day and 200-week moving average overlays. Computed off the FULL (unclipped) series so
    the rolling windows have enough trailing history regardless of the selected display range -
    same reasoning as the z-score windows elsewhere in this file - then clipped to [start, end]
    for display. The 200W MA resamples to weekly closes first (last close of each week), then
    takes a 200-period rolling mean of THAT - a 200-week MA is not the same as a 1400-day MA on
    daily data."""
    if full_df.empty or col_name not in full_df.columns:
        return fig
    s = full_df[col_name].dropna()
    ma_200d = s.rolling(200).mean()
    ma_200w = s.resample("W").last().dropna().rolling(200).mean()
    ma_200d = ma_200d[(ma_200d.index >= start) & (ma_200d.index <= end)]
    ma_200w = ma_200w[(ma_200w.index >= start) & (ma_200w.index <= end)]
    kwargs = dict(row=row, col=col) if row is not None and col is not None else {}
    if not ma_200d.empty:
        fig.add_trace(go.Scatter(x=ma_200d.index, y=ma_200d.values, name="200D MA",
                                  line=dict(color=color_200d, width=1.1, dash="dot")), **kwargs)
    if not ma_200w.empty:
        fig.add_trace(go.Scatter(x=ma_200w.index, y=ma_200w.values, name="200W MA",
                                  line=dict(color=color_200w, width=1.3, dash="dash")), **kwargs)
    return fig

def add_rolling_mean_trace(fig, series, window, name, color, yaxis="y", dash="dot", width=1.3):
    """Simple rolling-mean overlay for an already-computed series (e.g. 6M MA on a monthly YoY % column) - no resampling, unlike add_ma_overlays."""
    ma = series.dropna().rolling(window).mean()
    if ma.empty:
        return fig
    fig.add_trace(go.Scatter(x=ma.index, y=ma.values, name=name, mode="lines",
                              yaxis=yaxis, line=dict(color=color, width=width, dash=dash)))
    return fig

def base_layout(title="", height=480):
    return dict(
        template=TEMPLATE, paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=14)),
        height=height,
        margin=dict(l=50, r=50, t=45, b=30),
        legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center", font=dict(size=10)),
        xaxis=dict(gridcolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR),
    )

def dual_axis_layout(title, y1_title, y2_title, height=480):
    layout = base_layout(title, height)
    layout.update(
        yaxis =dict(title=y1_title, gridcolor=GRID_COLOR),
        yaxis2=dict(title=y2_title, overlaying="y", side="right", gridcolor=GRID_COLOR),
    )
    return layout

def mom_yoy(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if df.empty or col not in df.columns:
        return pd.DataFrame(columns=[f"{col} MoM %", f"{col} YoY %"])
    out = pd.DataFrame(index=df.index)
    out[f"{col} MoM %"] = (df[col].pct_change() * 100).round(3)
    out[f"{col} YoY %"] = (df[col].pct_change(12) * 100).round(3)
    return out

def nfp_change(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if df.empty or col not in df.columns:
        return pd.DataFrame(columns=[f"{col} MoM Change (k)"])
    out = pd.DataFrame(index=df.index)
    out[f"{col} MoM Change (k)"] = df[col].diff().round(3)
    return out

def csv_download(df: pd.DataFrame, label: str):
    buf = io.BytesIO()
    df.to_csv(buf)
    buf.seek(0)
    st.download_button(f"⬇ CSV", buf, file_name=f"{label}.csv",
                       mime="text/csv", key=f"dl_{label}_{id(df)}")

def render_two_col(charts):
    """Render (title, fig [, df]) tuples in 2-column layout. Explicit `key=` on every
    st.plotly_chart call - without it, Streamlit auto-generates an element ID from the figure's
    own content, and two DIFFERENT charts that both happen to render as an empty go.Figure() with
    no layout (e.g. two charts that both fall back to a bare go.Figure() when their shared
    upstream data is empty after a transient fetch failure) are then structurally identical and
    collide, crashing with StreamlitDuplicateElementId - confirmed live, triggered by a real
    transient FRED hiccup during testing. The title is already unique per render_two_col call."""
    n, i = len(charts), 0
    while i < n:
        if i == n - 1 and n % 2 != 0:
            item = charts[i]
            st.plotly_chart(item[1], use_container_width=True, key=f"chart_{item[0]}")
            if len(item) > 2 and item[2] is not None:
                csv_download(item[2], item[0])
            i += 1
        else:
            c1, c2 = st.columns(2)
            for col, item in [(c1, charts[i]), (c2, charts[i+1])]:
                with col:
                    st.plotly_chart(item[1], use_container_width=True, key=f"chart_{item[0]}")
                    if len(item) > 2 and item[2] is not None:
                        csv_download(item[2], item[0])
            i += 2

# ── Fed Funds implied-probability (WIRP/FedWatch-style) ────────────────────────
# Replicates CME's published Fed Funds futures methodology (not a scrape of CME's own
# tool - there's no public API for that). ZQ = CME 30-Day Fed Funds futures; a contract's
# price implies the average daily effective rate for its whole delivery month.
#
# Reading a meeting's OWN contract month requires solving a days-weighted split between
# the pre- and post-meeting rate, which is numerically unstable whenever the meeting falls
# close to month-end (a small "days after" denominator amplifies ordinary price noise into
# huge implied-rate swings - confirmed by inspecting raw prices, which are smooth; the
# instability is in that formula, not the data). Since FOMC meetings are always 5+ weeks
# apart, the calendar month right after any meeting is essentially always meeting-free, so
# its whole-month average price directly *is* the implied post-meeting rate - no division,
# no instability, and each meeting is read independently instead of chained (so one bad
# read can't cascade into every later meeting).

FOMC_MONTH_CODE = {1:"F",2:"G",3:"H",4:"J",5:"K",6:"M",7:"N",8:"Q",9:"U",10:"V",11:"X",12:"Z"}
RATE_STEP = 0.25  # standard FOMC move size, in percentage points (A.R.M. in Bloomberg's WIRP)

# FOMC decision dates (2nd day of each 2-day meeting). The Fed only confirms each date at
# the meeting immediately prior - there's no formula for these, so *something* has to be
# the source of truth. The Fed publishes no calendar API/feed, only this HTML page, so
# FOMC_DATES_FALLBACK below is a seed used only if the live fetch fails (network error, or
# the page's markup changes enough to break the parser) - refresh it by hand from
# https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm every year or two.
FOMC_CALENDAR_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FOMC_MONTH_NUM = {"January":1,"February":2,"March":3,"April":4,"May":5,"June":6,"July":7,
                   "August":8,"September":9,"October":10,"November":11,"December":12}
FOMC_DATES_FALLBACK = [
    "2026-09-16", "2026-10-28", "2026-12-09",
    "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28", "2027-09-15", "2027-10-27", "2027-12-08",
]

@st.cache_data(ttl=604800)  # the Fed's calendar changes at most a few times a year
def get_fomc_dates():
    """Scrape the Fed's own FOMC calendar page. Falls back to FOMC_DATES_FALLBACK on any
    failure (network error, empty/garbled result) so a live-site hiccup can't take down
    the whole section."""
    try:
        resp = requests.get(FOMC_CALENDAR_URL, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        html = resp.text
        pair_re = re.compile(
            r'fomc-meeting__month[^>]*><strong>(\w+)</strong></div>\s*'
            r'<div class="fomc-meeting__date[^"]*">([\d\-\*]+)<'
        )
        dates = []
        for year_str, panel_html in zip(*[iter(re.split(r'<h4><a id="\d+">(\d{4}) FOMC Meetings</a></h4>', html)[1:])] * 2):
            year = int(year_str)
            for month_name, day_range in pair_re.findall(panel_html):
                days = re.findall(r'\d+', day_range)
                month_num = FOMC_MONTH_NUM.get(month_name)
                if not days or not month_num:
                    continue
                decision_day = int(days[-1])
                if decision_day > calendar.monthrange(year, month_num)[1]:
                    continue  # cross-month meeting (e.g. "Jan 31-Feb 1") - skip rather than misattribute
                dates.append(f"{year:04d}-{month_num:02d}-{decision_day:02d}")
        dates = sorted(set(dates))
        if len(dates) < 10:  # sanity floor - a near-empty result means the parser broke
            raise ValueError(f"only parsed {len(dates)} meetings, expected 10+")
        return dates
    except Exception:
        return FOMC_DATES_FALLBACK

def _zq_ticker(date):
    return f"ZQ{FOMC_MONTH_CODE[date.month]}{date.strftime('%y')}.CBT"

def _month_after(date):
    return pd.Timestamp(year=date.year + (date.month == 12), month=1 if date.month == 12 else date.month + 1, day=1)

def _zq_price(ticker):
    hist = _yf_download(ticker, period="5d", progress=False, auto_adjust=False)
    if hist.empty:
        return None
    return float(hist["Close"].iloc[-1].iloc[0] if hasattr(hist["Close"].iloc[-1], "iloc") else hist["Close"].iloc[-1])

def _zq_close_series(ticker, period="4mo"):
    hist = _yf_download(ticker, period=period, progress=False, auto_adjust=False)
    if hist.empty:
        return None
    close = hist["Close"]
    return close.iloc[:, 0] if hasattr(close, "columns") else close

SNAPSHOT_OFFSETS = {"Today": 0, "1W Ago": -5, "1M Ago": -21, "3M Ago": -63}
SNAPSHOT_COLORS = {"Today": "cyan", "1W Ago": "orange", "1M Ago": "green", "3M Ago": "magenta"}

@st.cache_data(ttl=21600)
def get_fedwatch_history(years_ahead=2, full_period="2y"):
    # Same meetings/clean-month read as get_fedwatch_probabilities (no day-weighted fallback -
    # that's only worth solving for "today", not for every historical day), but pulls each
    # contract's own price history to snapshot the implied curve at past points in time - i.e.
    # what the market was pricing for these same meetings, as of each snapshot date.
    #
    # Returns (snapshot_df, full_df): snapshot_df keeps the original 4 fixed-offset columns
    # (Today/1W/3M/1M Ago) for the "Snapshots" chart; full_df is date-indexed with one column
    # per meeting and every trading day the contract has priced, so a slider can scrub through
    # any date instead of just those 4. A meeting whose contract wasn't listed yet on some early
    # date just has NaN there - same "missing point" behavior the 3M-ago snapshot already has.
    today = pd.Timestamp.today().normalize()
    window_end = today + pd.DateOffset(years=years_ahead)
    meetings = [pd.Timestamp(d) for d in get_fomc_dates() if today <= pd.Timestamp(d) <= window_end]

    # Fetch every meeting's contract in ONE batched yfinance call instead of one at a time -
    # same batching win as fetch_yf_close_batch() uses for MARKET_INDICES/SECTOR_ETFS. These are
    # all different ZQ contract-month tickers, but yfinance batches an arbitrary ticker list
    # just as well as a list of equities/ETFs.
    tickers = [_zq_ticker(_month_after(m)) for m in meetings]
    try:
        hist = _yf_retry(lambda: _yf_download(tickers, period=full_period, progress=False,
                                             auto_adjust=False, group_by="ticker"))
    except Exception:
        hist = pd.DataFrame()

    rows, full_cols = [], {}
    for meeting, ticker in zip(meetings, tickers):
        meeting_label = meeting.strftime("%Y-%m-%d")
        series = None
        if not hist.empty:
            try:
                close = hist["Close"] if len(tickers) == 1 else hist[ticker]["Close"]
                s = close.dropna()
                series = s if not s.empty else None
            except (KeyError, TypeError):
                series = None
        row = {"Meeting": meeting_label}
        if series is not None:
            implied = (100 - series).dropna()
            full_cols[meeting_label] = implied
            for label, offset in SNAPSHOT_OFFSETS.items():
                idx = len(implied) - 1 + offset
                row[label] = float(implied.iloc[idx]) if idx >= 0 else None
        rows.append(row)
    full_df = pd.DataFrame(full_cols) if full_cols else pd.DataFrame()
    return pd.DataFrame(rows), full_df

@st.cache_data(ttl=21600)
def get_effr_history():
    return _fred_full("EFFR").dropna()

SEP_SERIES = {"med": "FEDTARMD", "lo": "FEDTARRL", "hi": "FEDTARRH", "ctl": "FEDTARCTL", "cth": "FEDTARCTH"}

@st.cache_data(ttl=21600)
def get_sep_data():
    """Fed SEP (dot plot) summary stats from FRED/ALFRED. Each series has one row per (release
    vintage, projection year), so the projections in force on any past date can be rebuilt.
    Returns ({key: all-releases DataFrame}, longer-run median Series, vintage dates) or None on failure."""
    try:
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {k: ex.submit(fred.get_series_all_releases, sid) for k, sid in SEP_SERIES.items()}
            lr_fut = ex.submit(lambda: _fred_full("FEDTARMDLR").dropna())
            vd_fut = ex.submit(fred.get_series_vintage_dates, "FEDTARMD")
            sep = {k: f.result() for k, f in futs.items()}
            return sep, lr_fut.result(), [pd.Timestamp(d) for d in vd_fut.result()]
    except Exception:
        return None

def _sep_in_force(df, as_of):
    d = df[df["realtime_start"] <= pd.Timestamp(as_of)].sort_values("realtime_start").groupby("date").last()
    return d["value"]

def build_dot_plot_fig(sep_bundle, as_of, as_of_row, as_of_effr, as_of_label, meetings):
    """Median dots / range / central tendency for the SEP in force on `as_of`, against the
    futures-implied rate after each year's December meeting (read from that date's row of the
    fed funds futures history). Returns None if no SEP was in force yet."""
    sep, lr_series, vintages = sep_bundle
    as_of = pd.Timestamp(as_of)
    in_force = max([v for v in vintages if v <= as_of], default=None)
    if in_force is None:
        return None
    med, lo, hi = (_sep_in_force(sep[k], as_of) for k in ("med", "lo", "hi"))
    ctl, cth = _sep_in_force(sep["ctl"], as_of), _sep_in_force(sep["cth"], as_of)
    years = [d.year for d in med.index if d.year >= as_of.year and d in lo.index and d in hi.index]
    if not years:
        return None
    yr_key = {y: pd.Timestamp(f"{y}-01-01") for y in years}
    xs = [str(y) for y in years]
    lr_hist = lr_series[lr_series.index <= as_of]
    lr = float(lr_hist.iloc[-1]) if len(lr_hist) else None

    def _ranges(lo_s, hi_s):
        x, y = [], []
        for yr in years:
            k = yr_key[yr]
            if k in lo_s.index and k in hi_s.index:
                x += [str(yr), str(yr), None]; y += [lo_s[k], hi_s[k], None]
        return x, y

    fig = go.Figure()
    cx, cy = _ranges(ctl, cth)
    fig.add_trace(go.Scatter(x=cx, y=cy, mode="lines", name="Central tendency", connectgaps=False,
                             line=dict(color="#4fc3f7", width=14), opacity=0.45, hoverinfo="skip"))
    rx, ry = _ranges(lo, hi)
    fig.add_trace(go.Scatter(x=rx, y=ry, mode="lines+markers", name="Range (low-high)", connectgaps=False,
                             line=dict(color="#8a94a6", width=2), marker=dict(symbol="line-ew", size=12, line=dict(width=2, color="#8a94a6")),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=[med[yr_key[y]] for y in years], mode="markers+text", name="Median dot",
                             marker=dict(color="#ff9800", symbol="diamond", size=13, line=dict(width=1, color="#ffffff")),
                             text=[f"{med[yr_key[y]]:.1f}" for y in years], textposition="middle right",
                             hovertemplate="%{x} median: %{y:.2f}%<extra></extra>"))
    if lr is not None:
        fig.add_trace(go.Scatter(x=["Longer run"], y=[lr], mode="markers+text", name="Longer-run median",
                                 marker=dict(color="#ff9800", symbol="diamond-open", size=13, line=dict(width=2)),
                                 text=[f"{lr:.1f}"], textposition="middle right",
                                 hovertemplate="Longer run: %{y:.2f}%<extra></extra>"))
    mk_x, mk_y = [], []
    for y in years:
        dec = [m for m in meetings if str(m).startswith(f"{y}-12")]
        if dec and pd.notna(as_of_row[dec[-1]]):
            mk_x.append(str(y)); mk_y.append(float(as_of_row[dec[-1]]))
    if mk_x:
        fig.add_trace(go.Scatter(x=mk_x, y=mk_y, mode="markers+text", name="Futures-implied (after Dec meeting)",
                                 marker=dict(color="#26a69a", size=11, line=dict(width=1, color="#ffffff")),
                                 text=[f"{v:.2f}" for v in mk_y], textposition="middle left",
                                 hovertemplate="%{x} futures-implied: %{y:.3f}%<extra></extra>"))
    fig.add_hline(y=as_of_effr, line_dash="dash", line_color="#e0e0e0",
                  annotation_text=f"EFFR ({as_of_effr:.2f}%)", annotation_position="bottom left")
    fig.update_layout(**base_layout(f"Fed Dot Plot vs Market-Implied Path — As Of {as_of_label}", height=440))
    fig.update_xaxes(title=f"Year-end (SEP of {in_force.strftime('%b %d, %Y')})", type="category", categoryorder="array",
                     categoryarray=xs + (["Longer run"] if lr is not None else []))
    fig.update_yaxes(title="Fed funds rate", ticksuffix="%")
    return fig

@st.cache_data(ttl=21600)
def get_fedwatch_probabilities(years_ahead=2):
    effr = get_effr_history()
    current_rate = float(effr.iloc[-1])

    today = pd.Timestamp.today().normalize()
    window_end = today + pd.DateOffset(years=years_ahead)
    meetings = [pd.Timestamp(d) for d in get_fomc_dates() if today <= pd.Timestamp(d) <= window_end]

    # Batch-fetch every meeting's clean next-month contract in ONE call instead of one at a
    # time - the day-weighted fallback path below still fetches individually, since it's rare
    # (only triggered when the cleaner next-month contract isn't available) and depends on the
    # previous meeting's already-computed implied rate, so it can't be batched the same way.
    clean_tickers = [_zq_ticker(_month_after(m)) for m in meetings]
    try:
        _fw_batch = _yf_retry(lambda: _yf_download(clean_tickers, period="5d", progress=False,
                                                   auto_adjust=False, group_by="ticker"))
    except Exception:
        _fw_batch = pd.DataFrame()

    def _price_from_batch(ticker):
        if _fw_batch.empty:
            return None
        try:
            close = _fw_batch["Close"] if len(clean_tickers) == 1 else _fw_batch[ticker]["Close"]
            c = close.dropna()
            return float(c.iloc[-1]) if not c.empty else None
        except (KeyError, TypeError):
            return None

    implied = {}  # meeting -> implied post-meeting rate, computed independently per meeting
    for meeting, clean_ticker in zip(meetings, clean_tickers):
        price = _price_from_batch(clean_ticker)
        if price is None:
            # fall back to the meeting's own contract month (day-weighted solve) only if the
            # cleaner next-month contract isn't available
            price = _zq_price(_zq_ticker(meeting))
            if price is None:
                continue
            days_in_month = calendar.monthrange(meeting.year, meeting.month)[1]
            days_before, days_after = meeting.day, days_in_month - meeting.day
            prior = implied.get(meetings[meetings.index(meeting) - 1], current_rate) if meeting != meetings[0] else current_rate
            avg_rate = 100 - price
            implied[meeting] = avg_rate if days_after <= 0 else (avg_rate * days_in_month - days_before * prior) / days_after
        else:
            implied[meeting] = 100 - price

    rows = []
    prior_rate = current_rate
    for meeting in meetings:
        if meeting not in implied:
            continue
        implied_rate = implied[meeting]

        # This-meeting-only move, relative to the previous meeting's implied rate
        # (Bloomberg's "%Hike/Cut") ...
        meeting_delta_bps = (implied_rate - prior_rate) * 100
        step_bps = int(RATE_STEP * 100)
        lower = math.floor(meeting_delta_bps / step_bps) * step_bps
        upper = lower + step_bps
        frac_upper = 0.0 if upper == lower else min(max((meeting_delta_bps - lower) / step_bps, 0), 1)
        probs = {lower: 1 - frac_upper} if frac_upper == 0 else {lower: 1 - frac_upper, upper: frac_upper}

        # ... vs. cumulative move from today (Bloomberg's "Imp. Rate Δ" / "#Hikes/Cuts")
        cum_delta = implied_rate - current_rate

        rows.append({
            "Meeting": meeting.strftime("%Y-%m-%d"), "Implied Rate": implied_rate,
            "Imp. Rate Delta": cum_delta, "Hikes/Cuts": cum_delta / RATE_STEP,
            "This-Meeting Move (bps)": meeting_delta_bps, "Probabilities": probs,
        })
        prior_rate = implied_rate  # this meeting's own (independently-read) rate anchors the next delta

    return pd.DataFrame(rows), current_rate

# ── Treasury auctions (issuance / maturity / outstanding / bid-to-cover) ───────

AUCTIONS_URL = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"

def _get_json(url, retries=5, backoff=2, timeout=30):
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 200 and r.text.strip():
                return r.json()
        except requests.exceptions.RequestException:
            pass
        time.sleep(backoff * (attempt + 1))
    raise RuntimeError(f"Treasury API failed after {retries} retries: {url}")

def _download_all_auctions():
    # Cutoff at 1990 (the global date-range slider's own DATE_MIN, so the issuance-over-time
    # chart never loses data a user could actually select), or 32 years back if that's ever
    # later - confirmed live this cuts the API's own response time roughly in half (~15s -> ~10s)
    # by collapsing the result to a single page instead of two (the API's page-size cap is
    # 10,000 records; "since 1900" returns just over that, "since 1990" comfortably under it).
    # 32 years of margin safely covers any security that could still be outstanding today,
    # including the longest-dated 30-Year Bond issued as far back as it can be and not yet matured.
    cutoff_year = min(1990, pd.Timestamp.today().year - 32)
    data, result = [], _get_json(f"{AUCTIONS_URL}?filter=record_date:gt:{cutoff_year}-01-01&page[size]=10000")
    data.extend(result["data"])
    while result["links"]["next"] is not None:
        # next link is "&page[number]=N..." with no leading "?" - must not be
        # concatenated onto a bare url or it 404s past page 1.
        result = _get_json(f'{AUCTIONS_URL}?{result["links"]["next"].lstrip("&")}')
        data.extend(result["data"])
        time.sleep(0.2)
    return pd.DataFrame(data)

# Standard Treasury note/bond original-issuance tenors (years) - 2/3/5/7/10-Year Notes and
# 20/30-Year Bonds are the current program; 4-Year existed as a standalone historical
# program (42 real records, distinct from the 2/3/5/7/10 cycle). Used below to snap
# sub-year-precision original_security_term values (e.g. "29-Year 9-Month") to the actual
# program they belong to.
NOTE_BOND_TENORS = [2, 3, 4, 5, 7, 10, 20, 30]

def _parse_year_month(term):
    m = re.match(r"(\d+)-Year(?:\s+(\d+)-Month)?", term)
    if not m:
        return None
    return int(m.group(1)) + (int(m.group(2)) / 12 if m.group(2) else 0)

def _normalize_tenor_bucket(row):
    # Treasury's security_term_week_year is the REMAINING maturity as of each individual
    # auction event, not the security's true original tenor - a 26-week bill reopened with
    # 4 weeks left gets labeled "4-Week", and a 10-year note reopened with 9 years left gets
    # labeled "9-Year", fragmenting one program's outstanding total across multiple buckets.
    # original_security_term is the correct field, but has its own two quirks: Cash
    # Management Bills carry an arbitrary day-count original term (e.g. "119-Day" - real,
    # tactical, irregular issuances, not a disguised standard week-tenor), and month-precision
    # entries (e.g. "29-Year 9-Month", "6-Year 11-Month") are NOT a distinct product - verified
    # live against the Treasury API: the same CUSIP carries the identical original_security_term
    # across every one of its reopenings, so this is a fixed attribute of the security (a
    # genuine 29y9m issue-to-maturity span from Treasury's fixed quarterly refunding calendar),
    # not an auction-event artifact. Truncating to the leading integer (the old approach) split
    # these into spurious standalone buckets - e.g. "29-Year 9-Month" (29.75y) got its own
    # "29-Year" bucket instead of merging into the 30-Year program it actually belongs to.
    # Snapping to the nearest real Treasury program fixes this correctly.
    term = row["original_security_term"]
    if not isinstance(term, str) or term in ("null", ""):
        return row["security_term_week_year"]  # fallback for the small number of true nulls
    if "Day" in term:
        return "CMB"
    if "Week" in term:
        return term  # clean week-denominated bills (8/13/17/26/52-Week) - no drift observed
    decimal_years = _parse_year_month(term)
    if decimal_years is None:
        return term
    nearest = min(NOTE_BOND_TENORS, key=lambda t: abs(t - decimal_years))
    return f"{nearest}-Year"

TD_BASE = "https://www.treasurydirect.gov/TA_WS/securities"

def _term_offset(term):
    # "13-Week" / "7-Year" / "29-Year 11-Month" / "42-Day" -> DateOffset (for maturity of new issues)
    y = re.search(r"(\d+)-Year", term or ""); m = re.search(r"(\d+)-Month", term or "")
    w = re.search(r"(\d+)-Week", term or ""); d = re.search(r"(\d+)-Day", term or "")
    if not any([y, m, w, d]):
        return None
    return pd.DateOffset(years=int(y.group(1)) if y else 0, months=int(m.group(1)) if m else 0,
                         weeks=int(w.group(1)) if w else 0, days=int(d.group(1)) if d else 0)

def _treasurydirect_recent_and_upcoming():
    """TreasuryDirect's own auction feed (same Treasury source, different API). Used to fill the
    gap when FiscalData's auctions_query lags - in Nov-2026 it stopped updating after the
    22-Oct auctions (no rows issued after 30-Oct, and some late-Oct auctions never appeared),
    so the 'Upcoming Issuances' table went empty. Field mapping verified against overlapping
    CUSIPs: competitiveAuctionCloseDate = auction_date, grandTotalParAwarded = total_accepted."""
    rows = []
    for path in ("auctioned?format=json&days=120", "upcoming?format=json"):
        try:
            r = requests.get(f"{TD_BASE}/{path}", timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            rows.extend(r.json())
        except Exception:
            continue
    if not rows:
        return pd.DataFrame()
    nz = lambda v: v if v not in ("", None) else None
    td = pd.DataFrame([{
        "cusip": x.get("cusip"),
        "security_type": "CMB" if x.get("cashManagementBill") == "Yes" else x.get("securityType"),
        "security_term": x.get("securityTerm") + (" TIPS" if x.get("inflationProtected") == "Yes" else ""),
        "security_term_week_year": x.get("securityTerm"),
        "original_security_term": nz(x.get("originalSecurityTerm")),
        "auction_date": nz(x.get("auctionDate")) or nz(x.get("competitiveAuctionCloseDate")),
        "issue_date": nz(x.get("issueDate")),
        "maturity_date": nz(x.get("maturityDate")),
        "offering_amt": nz(x.get("offeringAmount")),
        "total_accepted": nz(x.get("grandTotalParAwarded")),
        "bid_to_cover_ratio": nz(x.get("bidToCoverRatio")),
        "source": "TreasuryDirect",
    } for x in rows])
    return td.drop_duplicates(["cusip", "issue_date", "security_term"], keep="first")

@st.cache_data(ttl=21600)  # Treasury auction calendar only changes a few times/week
def load_auctions_data():
    df = _download_all_auctions()
    td = _treasurydirect_recent_and_upcoming()
    for col in ["issue_date", "auction_date", "maturity_date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")
        if not td.empty:
            td[col] = pd.to_datetime(td[col], errors="coerce")
    if not td.empty:
        # only add auctions FiscalData doesn't have yet (same CUSIP + issue date = same auction)
        have = set(zip(df["cusip"], df["issue_date"]))
        td = td[[(c, d) not in have for c, d in zip(td["cusip"], td["issue_date"])]].copy()
        # upcoming reopenings: inherit maturity/original term from the CUSIP's earlier issue;
        # brand-new issues: maturity = issue date + term
        both = pd.concat([df, td])
        mat = both.dropna(subset=["maturity_date"]).drop_duplicates("cusip", keep="last").set_index("cusip")["maturity_date"]
        orig = both.dropna(subset=["original_security_term"])
        orig = orig[orig["original_security_term"] != "null"].drop_duplicates("cusip", keep="last").set_index("cusip")["original_security_term"]
        miss = td["maturity_date"].isna()
        td.loc[miss, "maturity_date"] = td.loc[miss, "cusip"].map(mat)
        miss = td["maturity_date"].isna()
        td.loc[miss, "maturity_date"] = [d + o if (o := _term_offset(t)) is not None and pd.notna(d) else pd.NaT
                                         for d, t in zip(td.loc[miss, "issue_date"], td.loc[miss, "security_term"])]
        td["original_security_term"] = td["original_security_term"].fillna(td["cusip"].map(orig)).fillna(td["security_term"])
        df = pd.concat([df, td], ignore_index=True)
    for col in ["offering_amt", "total_accepted", "bid_to_cover_ratio"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Bucket by true original tenor everywhere downstream, not remaining-maturity-at-auction.
    df["security_term_week_year"] = df.apply(_normalize_tenor_bucket, axis=1)
    return df

def _parse_tenor(term):
    num = re.findall(r"\d+\.?\d*", term)
    unit = "W" if "Week" in term else "M" if "Month" in term else "Y"
    return (float(num[0]) if num else 0), unit

def _sort_by_tenor(df, col):
    df = df.copy()
    parsed = df[col].apply(_parse_tenor)
    df["_wk"] = [v * (1 if u == "W" else 4 if u == "M" else 52) for v, u in parsed]
    return df.sort_values("_wk").drop(columns="_wk")

def get_issuance_by_tenor_over_time(df, start, end):
    # How much of each tenor Treasury has actually issued (auction-settled amount) each
    # quarter, over the selected date range - shows both total issuance growth and how the
    # tenor mix has shifted (e.g. more bills during a cash-management-heavy phase, more
    # coupons when terming out debt). Quarterly matches the cadence of Treasury's own
    # refunding announcements, and smooths out the lumpiness of e.g. monthly 10Y/30Y auctions
    # vs weekly bills.
    window = df[(df["issue_date"] >= pd.Timestamp(start)) & (df["issue_date"] <= pd.Timestamp(end))].copy()
    if window.empty:
        return pd.DataFrame()
    window["amt_bil"] = window["total_accepted"].fillna(window["offering_amt"]) / 1e9
    window["period"] = window["issue_date"].dt.to_period("Q")
    pivot = window.pivot_table(index="period", columns="security_term_week_year", values="amt_bil", aggfunc="sum").fillna(0)
    pivot.index = pivot.index.to_timestamp()
    tenor_order = _sort_by_tenor(pd.DataFrame({"security_term_week_year": pivot.columns}), "security_term_week_year")["security_term_week_year"]
    return pivot[tenor_order]

def get_upcoming_issuances(df, days_ahead):
    today = pd.Timestamp.today().normalize()
    cutoff = today + pd.Timedelta(days=days_ahead)
    upcoming = df[(df["issue_date"] >= today) & (df["issue_date"] <= cutoff)].copy()
    # No early return on an empty window: the steps below work on an empty frame and keep the
    # columns the tables need (returning the raw slice crashed the Offering ($B) column with a
    # KeyError whenever Treasury hadn't posted any auctions inside the window yet).
    upcoming["offering_amt_bil"] = upcoming["offering_amt"] / 1e9
    # auction_term = what is actually being auctioned (e.g. a 4-Week reopening); the bucket column
    # keeps the original-program tenor used by the summary charts
    upcoming["auction_term"] = upcoming["security_term"].fillna(upcoming["security_term_week_year"]) if "security_term" in upcoming else upcoming["security_term_week_year"]
    upcoming = upcoming[["auction_date", "issue_date", "security_type", "auction_term", "security_term_week_year", "cusip", "offering_amt_bil"]].sort_values(["issue_date", "auction_date"])
    summary = upcoming.groupby("security_term_week_year")["offering_amt_bil"].sum().reset_index()
    summary = summary.rename(columns={"offering_amt_bil": "Total Issuance (Billion $)"})
    return upcoming, _sort_by_tenor(summary, "security_term_week_year")

def get_maturing_treasuries(df, days_ahead):
    # Amount of previously-issued debt whose maturity_date falls in the same forward
    # window - i.e. what needs to be rolled over/refinanced alongside new issuance.
    today = pd.Timestamp.today().normalize()
    cutoff = today + pd.Timedelta(days=days_ahead)
    maturing = df[(df["maturity_date"] >= today) & (df["maturity_date"] <= cutoff)].copy()
    maturing["maturing_amt_bil"] = maturing["total_accepted"].fillna(maturing["offering_amt"]) / 1e9
    maturing_out = maturing[["maturity_date", "security_type", "security_term_week_year", "cusip", "maturing_amt_bil"]].sort_values("maturity_date")
    summary = maturing.groupby("security_term_week_year")["maturing_amt_bil"].sum().reset_index()
    summary = summary.rename(columns={"maturing_amt_bil": "Total Maturing (Billion $)"})
    return maturing_out, _sort_by_tenor(summary, "security_term_week_year")

# Remaining-maturity ladder: buckets every currently-outstanding security by years left to
# maturity (maturity_date - today), snapped to the NEAREST tenor on this ladder - answers "how
# much comes due around year X from now" rather than "how much was originally issued as a
# 10-Year". Its finer 20-30Y granularity (22.5Y/25Y/27.5Y) is exactly what original-tenor
# bucketing can't show, since Treasury has never issued a standalone 22.5/25/27.5-Year original
# tenor - those buckets only make sense as remaining-maturity midpoints.
MATURITY_LADDER = {
    "3M": 0.25, "6M": 0.5, "12M": 1, "2Y": 2, "3Y": 3, "4Y": 4, "5Y": 5, "7Y": 7,
    "10Y": 10, "12Y": 12, "15Y": 15, "20Y": 20, "22.5Y": 22.5, "25Y": 25, "27.5Y": 27.5, "30Y": 30,
}
_MATURITY_LADDER_ITEMS = list(MATURITY_LADDER.items())
_MATURITY_LADDER_ORDER = {label: i for i, label in enumerate(MATURITY_LADDER)}

def _nearest_maturity_bucket(years_left):
    return min(_MATURITY_LADDER_ITEMS, key=lambda kv: abs(kv[1] - years_left))[0]

def get_outstanding_by_remaining_maturity(df):
    today = pd.Timestamp.today().normalize()
    outstanding = df[(df["issue_date"] <= today) & (df["maturity_date"] > today)].copy()
    outstanding["years_to_maturity"] = (outstanding["maturity_date"] - today).dt.days / 365.25
    outstanding["amt_bil"] = outstanding["total_accepted"].fillna(outstanding["offering_amt"]) / 1e9
    outstanding["maturity_bucket"] = outstanding["years_to_maturity"].apply(_nearest_maturity_bucket)
    summary = outstanding.groupby("maturity_bucket")["amt_bil"].sum().reset_index()
    summary = summary.rename(columns={"amt_bil": "Outstanding (Billion $)"})
    summary = summary.iloc[summary["maturity_bucket"].map(_MATURITY_LADDER_ORDER).argsort()]
    return outstanding, summary

def get_upcoming_issuance_by_maturity_bucket(df, days_ahead):
    # Same remaining-maturity-ladder bucketing as get_outstanding_by_remaining_maturity, applied
    # to not-yet-issued securities - so a 17-Week bill (maturity ~17 weeks from today, since
    # issue_date falls within the forward window) lands in the 3M bucket, a 26-Week bill in 6M,
    # etc. Uses maturity_date - today() (not issue_date), same reference point as the
    # outstanding side, so the two are directly stackable/addable bucket-for-bucket.
    today = pd.Timestamp.today().normalize()
    cutoff = today + pd.Timedelta(days=days_ahead)
    upcoming = df[(df["issue_date"] >= today) & (df["issue_date"] <= cutoff)].copy()
    if upcoming.empty:
        return pd.DataFrame(columns=["maturity_bucket", "Total Issuance (Billion $)"])
    upcoming["years_to_maturity"] = (upcoming["maturity_date"] - today).dt.days / 365.25
    upcoming["offering_amt_bil"] = upcoming["offering_amt"] / 1e9
    upcoming["maturity_bucket"] = upcoming["years_to_maturity"].apply(_nearest_maturity_bucket)
    summary = upcoming.groupby("maturity_bucket")["offering_amt_bil"].sum().reset_index()
    summary = summary.rename(columns={"offering_amt_bil": "Total Issuance (Billion $)"})
    summary = summary.iloc[summary["maturity_bucket"].map(_MATURITY_LADDER_ORDER).argsort()]
    return summary

# Yield-curve maturities FRED actually quotes (DGS series), in years - used to interpolate an
# estimated yield at the MATURITY_LADDER's tenors that FRED doesn't directly quote (4Y, 12Y,
# 15Y, 22.5Y, 25Y, 27.5Y). Standard practitioner technique (linear interpolation between real
# quoted points), not fabricated data.
YIELD_CURVE_MATURITY_YEARS = {"1M":1/12,"3M":0.25,"6M":0.5,"1Y":1,"2Y":2,"3Y":3,"5Y":5,"7Y":7,"10Y":10,"20Y":20,"30Y":30}

def _interp_yield_curve(row_vals, target_years):
    pairs = sorted((YIELD_CURVE_MATURITY_YEARS[lbl], row_vals[lbl]) for lbl in row_vals.index
                   if lbl in YIELD_CURVE_MATURITY_YEARS and pd.notna(row_vals[lbl]))
    if not pairs:
        return [None] * len(target_years)
    xs, ys = zip(*pairs)
    return list(np.interp(target_years, xs, ys))

@st.cache_data(ttl=3600)
def compute_rolldown_series(yc: pd.DataFrame, tenors: tuple) -> pd.DataFrame:
    """1Y outright rolldown - Rolldown(T) = InterpolatedYield(T) - InterpolatedYield(T-1) on
    that SAME date's own curve - computed for every date in yc so rolldown can be charted as
    its own time series (how the curve's rolldown profile itself has shifted), not just a
    single latest snapshot. One combined interpolation call per row (tenors + tenors-1
    together) instead of two, since sorting/interpolating is the expensive part."""
    combined = list(tenors) + [t - 1 for t in tenors]
    n = len(tenors)
    rows = []
    for _, row in yc.iterrows():
        vals = _interp_yield_curve(row, combined)
        if vals[0] is None:
            rows.append({f"{t}Y": np.nan for t in tenors})
            continue
        now_vals, less_vals = vals[:n], vals[n:]
        rows.append({f"{t}Y": (nv - lv) * 100 for t, nv, lv in zip(tenors, now_vals, less_vals)})
    return pd.DataFrame(rows, index=yc.index)

@st.cache_data(ttl=3600)
def compute_spread_rolldown_series(yc: pd.DataFrame, legs: tuple) -> pd.DataFrame:
    """1Y rolldown for an arbitrary weighted combination of curve points - a plain 2-point
    spread like 2s10s is {2: -1, 10: 1}; a butterfly like 2s5s10s Fly is {2: -1, 5: 2, 10: -1},
    the exact same weights as the Treasury Spreads chart's own Fly definition (2x the belly
    minus both wings). For weights w on tenors t: [sum(w * Yield(t-1))] - [sum(w * Yield(t))]
    on that date's curve - i.e. the combination's own projected 1Y-forward value (same static
    curve) minus its actual value today. Positive = rolldown alone is expected to widen/steepen
    the combination over the year. Computed across every date in yc, one combined interpolation
    call per row covering every tenor (and tenor-1) any leg needs."""
    all_tenors = sorted(set(t for _, weights in legs for tenor in weights for t in (tenor, tenor - 1)))
    rows = []
    for _, row in yc.iterrows():
        vals = _interp_yield_curve(row, all_tenors)
        if vals[0] is None:
            rows.append({name: np.nan for name, _ in legs})
            continue
        lookup = dict(zip(all_tenors, vals))
        row_out = {}
        for name, weights in legs:
            now_val = sum(w * lookup[t] for t, w in weights.items())
            fwd_val = sum(w * lookup[t - 1] for t, w in weights.items())
            row_out[name] = (fwd_val - now_val) * 100
        rows.append(row_out)
    return pd.DataFrame(rows, index=yc.index)

# ── Fiscal accounts (TGA, debt limit, interest expense, MTS, spending by category) ─────

FISCAL_BASE = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service"

def _get_json_params(url, params, retries=5, backoff=2, timeout=30):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200 and r.text.strip():
                return r.json()
        except requests.exceptions.RequestException:
            pass
        time.sleep(backoff * (attempt + 1))
    raise RuntimeError(f"Treasury Fiscal Data API failed after {retries} retries: {url}")

@st.cache_data(ttl=21600)
def get_tga_balance(start, end):
    j = _get_json_params(f"{FISCAL_BASE}/v1/accounting/dts/operating_cash_balance", {
        "filter": f"account_type:eq:Treasury General Account (TGA) Closing Balance,record_date:gte:{start},record_date:lte:{end}",
        "fields": "record_date,open_today_bal",
        "sort": "record_date", "page[size]": 10000,
    })
    data = j.get("data", [])
    if not data:
        return pd.DataFrame()
    df = pd.DataFrame(data)
    df["record_date"] = pd.to_datetime(df["record_date"])
    df["TGA Balance (Billion $)"] = pd.to_numeric(df["open_today_bal"], errors="coerce") / 1000
    df = df.set_index("record_date")[["TGA Balance (Billion $)"]]
    df.index.name = "date"
    return df

@st.cache_data(ttl=21600)
def get_debt_subject_to_limit(start, end):
    j = _get_json_params(f"{FISCAL_BASE}/v1/accounting/dts/debt_subject_to_limit", {
        "filter": f"record_date:gte:{start},record_date:lte:{end}",
        "fields": "record_date,debt_catg,close_today_bal",
        "sort": "record_date", "page[size]": 10000,
    })
    data = j.get("data", [])
    if not data:
        return pd.DataFrame()
    df = pd.DataFrame(data)
    df["record_date"] = pd.to_datetime(df["record_date"])
    df["close_today_bal"] = pd.to_numeric(df["close_today_bal"], errors="coerce")
    pivot = df.pivot_table(index="record_date", columns="debt_catg", values="close_today_bal", aggfunc="last")
    out = pd.DataFrame(index=pivot.index)
    out["Debt Subject to Limit ($T)"] = (
        pivot.get("Debt Held by the Public", 0) + pivot.get("Intragovernmental Holdings", 0)
        + pivot.get("Other Debt Subject to Limit", 0)
    ) / 1e6
    out["Statutory Limit ($T)"] = pivot.get("Statutory Debt Limit", pd.Series(dtype=float)) / 1e6
    # During a debt-ceiling suspension Treasury reports the statutory limit as 0 - that means
    # "not currently in effect," not "zero headroom." Drop those rows rather than chart a fake breach.
    out.loc[out["Statutory Limit ($T)"] <= 0, "Statutory Limit ($T)"] = np.nan
    out.index.name = "date"
    return out

MTS_MONTH_ORDER = ["October","November","December","January","February","March","April","May","June",
                    "July","August","September"]

@st.cache_data(ttl=21600)
def get_mts_monthly():
    # Each MTS "vintage" (record_date) carries the full current + prior fiscal year table -
    # find the latest vintage first, then pull that one vintage's monthly rows.
    latest_j = _get_json_params(f"{FISCAL_BASE}/v1/accounting/mts/mts_table_1", {
        "fields": "record_date", "sort": "-record_date", "page[size]": 1,
    })
    latest_data = latest_j.get("data", [])
    if not latest_data:
        return pd.DataFrame()
    latest_date = latest_data[0]["record_date"]

    j = _get_json_params(f"{FISCAL_BASE}/v1/accounting/mts/mts_table_1", {
        "filter": f"record_date:eq:{latest_date}", "page[size]": 500,
    })
    mts = pd.DataFrame(j.get("data", []))
    if mts.empty:
        return pd.DataFrame()
    headers_df = mts[mts["data_type_cd"] == "S"][["classification_id", "classification_desc"]].rename(
        columns={"classification_id": "parent_id", "classification_desc": "fy_label"})
    months = mts[mts["record_type_cd"] == "MTH"].merge(headers_df, on="parent_id", how="left")
    months = months.drop_duplicates(subset=["fy_label", "classification_desc"])
    for c in ["current_month_gross_rcpt_amt", "current_month_gross_outly_amt", "current_month_dfct_sur_amt"]:
        months[c] = pd.to_numeric(months[c], errors="coerce") / 1e9  # billions
    months["month_idx"] = months["classification_desc"].apply(lambda m: MTS_MONTH_ORDER.index(m) if m in MTS_MONTH_ORDER else -1)
    fy_num = months["fy_label"].str.extract(r"(\d+)").astype(float)[0]
    months["sort_key"] = fy_num * 100 + months["month_idx"]
    months = months[months["month_idx"] >= 0].sort_values("sort_key")
    months["Period"] = months["classification_desc"].str[:3] + " " + months["fy_label"].str.extract(r"(\d+)")[0].str[-2:]
    return months[["Period", "current_month_gross_rcpt_amt", "current_month_gross_outly_amt",
                    "current_month_dfct_sur_amt"]].reset_index(drop=True)

# Salient spending programs, grouped from their real (fragmented) DTS transaction_catg line
# items - e.g. defense pay, health and retirement are three separate rows in the raw data.
FISCAL_SPEND_GROUPS = {
    "Interest on Debt": ["Interest on Treasury Securities"],
    "Defense": ["Dept of Defense (DoD) - misc", "DoD - Health", "DoD - Military Active Duty Pay", "DoD - Military Retirement"],
    "Medicare": ["HHS - Federal Hospital Insr Trust Fund", "HHS - Federal Supple Med Insr Trust Fund",
                 "HHS - Medicare Prescription Drugs", "HHS - Othr Cent Medicare & Medicaid Serv"],
    "Medicaid": ["HHS - Grants to States for Medicaid"],
    "Social Security": ["SSA - Benefits Payments", "SSA - Supplemental Security Income", "Social Security Admin (SSA) - misc"],
    "Veterans Affairs": ["Dept of Veterans Affairs (VA)", "VA - Benefits"],
    "Unemployment Insurance": ["DOL - Unemployment Benefits"],
    "Food Assistance (SNAP/WIC)": ["USDA - Supp Nutrition Assist Prog (SNAP)", "USDA - Supp Nutrition Assist Prog (WIC)"],
}

@st.cache_data(ttl=21600)
def get_category_spend(categories: tuple, start: str):
    # A transaction_catg value containing its own parentheses (e.g. "...(SNAP)") breaks the
    # API's :in:(...) list filter once a SECOND parenthesised value joins the same list -
    # confirmed live: SNAP+WIC combined silently returns 0 rows, each alone returns data fine.
    # Fetching each category separately via :eq: and summing client-side sidesteps this for
    # every group, not just the ones with parens in the name.
    per_cat = []
    for cat in categories:
        j = _get_json_params(f"{FISCAL_BASE}/v1/accounting/dts/deposits_withdrawals_operating_cash", {
            "fields": "record_date,transaction_fytd_amt",
            "filter": f"transaction_catg:eq:{cat},record_date:gte:{start}",
            "sort": "record_date", "page[size]": 10000,
        })
        data = j.get("data", [])
        if not data:
            continue
        df = pd.DataFrame(data)
        df["record_date"] = pd.to_datetime(df["record_date"])
        df["transaction_fytd_amt"] = pd.to_numeric(df["transaction_fytd_amt"], errors="coerce")
        per_cat.append(df.set_index("record_date")["transaction_fytd_amt"].resample("ME").last().rename(cat))
    if not per_cat:
        return pd.DataFrame()
    combined = pd.concat(per_cat, axis=1).sum(axis=1, min_count=1).dropna()
    out = pd.DataFrame({"FYTD (Billion $)": combined / 1000})
    out["YoY %"] = (combined / combined.shift(12) - 1) * 100
    out.index.name = "date"
    return out

# ── US Markets (equities, cross-asset, via yfinance) ────────────────────────────
# yfinance/Yahoo Finance is well known to rate-limit or transiently block requests more
# readily than a residential/dev IP - confirmed live on a different dashboard in this same
# project (a ticker silently vanished from a ranking for a full day because one failed fetch
# got cached as "no data"). Retry with backoff, and keep the cache TTL short (1hr) so any
# fetch that does fail all retries self-heals quickly instead of persisting all day.

def _yf_retry(fn, retries=3, backoff=1.5):
    last_exc = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            last_exc = e
            time.sleep(backoff * (attempt + 1))
    raise last_exc if last_exc else RuntimeError("yfinance call failed")

# Raw download layers for fetch_yf_close / fetch_yf_close_batch: pure (raise on failure, no
# st.* calls), so the background prefetch can warm them - the wrappers below keep all of the
# original parsing and warning behavior, run on the script thread.
@st.cache_data(ttl=3600, show_spinner=False)
def _yf_close_raw(ticker: str, start: str, end: str = None) -> pd.DataFrame:
    return _yf_retry(lambda: _yf_download(ticker, start=start, end=end, progress=False,
                                          auto_adjust=True))

@st.cache_data(ttl=3600, show_spinner=False)
def _yf_batch_raw(tickers: tuple, start: str) -> pd.DataFrame:
    return _yf_retry(lambda: _yf_download(list(tickers), start=start, progress=False,
                                          auto_adjust=True, group_by="ticker"))

# Live snapshot reads for the US Markets tab (VIX term structure, SPY P/E). These used to be
# uncached, so every rerun anywhere on the page paid for 3 Yahoo round-trips; a 15-minute cache
# keeps them far fresher than the tab's own 1hr-cached price history. Failures raise (not cached).
@st.cache_data(ttl=900, show_spinner=False)
def _yf_last_close(ticker: str) -> float:
    def _hist():
        with _yf_lock():  # Ticker.history also writes yfinance.shared._DFS on its error paths
            return yf.Ticker(ticker).history(period="5d")
    return float(_yf_retry(_hist)["Close"].iloc[-1])

@st.cache_data(ttl=900, show_spinner=False)
def _yf_trailing_pe(ticker: str):
    return _yf_retry(lambda: yf.Ticker(ticker).info.get("trailingPE"))

@st.cache_data(ttl=3600)
def fetch_yf_close(ticker: str, label: str, start: str, end: str = None) -> pd.DataFrame:
    try:
        hist = _yf_close_raw(ticker, start, end)
        if hist.empty:
            return pd.DataFrame()
        close = hist["Close"]
        s = close.iloc[:, 0] if hasattr(close, "columns") else close
        df = pd.DataFrame({label: s.values}, index=pd.to_datetime(s.index).tz_localize(None))
        df.index.name = "date"
        return df.dropna()
    except Exception as e:
        st.warning(f"Could not load {label} ({ticker}): {e}")
        return pd.DataFrame()

# Full daily history for Cboe vol indices (VIX3M etc.) - unlike yfinance's Ticker.history, the
# Cboe CDN serves the whole series (VIX3M since 2009-09; the 307 redirect must be followed).
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_cboe_index(symbol: str) -> pd.Series:
    r = requests.get(f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv", timeout=20)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text))
    d.columns = [c.strip().upper() for c in d.columns]
    return pd.Series(d["CLOSE"].astype(float).values, index=pd.to_datetime(d["DATE"], format="%m/%d/%Y"), name=symbol)

# ── Bottom-signal tracker ─────────────────────────────────────────────────────
# Four "local bottom" signals that held up in a 2026-11 backtest of 28 candidates on SPX and NDX
# back to 1985: each beat its own base rate on both indices and in both halves of its history.
# Trigger = first day a signal fires after 10 quiet trading days; hit = index higher 21 trading
# days later. Top/overbought signals were tested too and none worked (strength tends to persist),
# so only bottoms are tracked. Stats below are from that backtest; the live readings are computed here.
BOTTOM_SIGNAL_INDICES = {"^GSPC": "SPX", "^NDX": "NDX"}
BOTTOM_SIGNALS = {
    "move": "Bond fear: MOVE spike",
    "pullback": "Uptrend pullback",
    "vixfade": "VIX spike fading",
    "low_inv": "20D low + VIX > VIX3M",
}
# (hit % up after 21d, base %, independent triggers, data since, median 21d return %)
BOTTOM_SIGNAL_STATS = {
    "SPX": {"move": (81, 66, 43, 2002, 2.4), "pullback": (80, 64, 51, 1986, 3.0),
            "vixfade": (72, 64, 68, 1990, 2.1), "low_inv": (73, 66, 60, 2006, 3.1)},
    "NDX": {"move": (74, 65, 43, 2002, 3.1), "pullback": (72, 63, 54, 1986, 2.8),
            "vixfade": (75, 63, 68, 1990, 2.6), "low_inv": (72, 67, 55, 2006, 3.2)},
}
# >=3 of 4 active within the last 5 trading days, since 2006: (n, hit5, hit21, base21, worst21 %)
BOTTOM_CONFLUENCE_STATS = {"SPX": (29, 54, 82, 66, -20.9), "NDX": (23, 50, 77, 67, -18.3)}


def _rsi(s: pd.Series, n: int) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def compute_bottom_signals(px: pd.Series, vix: pd.Series, vix3m: pd.Series, move: pd.Series) -> pd.DataFrame:
    """Daily flags for the four bottom signals on px's dates, plus the readings behind them.
    VIX/MOVE features are built on their own calendars, then aligned (ffill <= 3 days)."""
    px = px.dropna()
    idx = px.index
    al = lambda s: s.reindex(idx, method="ffill", limit=3)
    vma = vix.rolling(20).mean()
    vix_fade = (vix.shift() >= 1.25 * vma.shift()) & (vix.pct_change() <= -0.10)
    term = vix / vix3m.reindex(vix.index, method="ffill", limit=3) if not vix3m.empty else vix * np.nan
    move_pct = move.rolling(252, min_periods=200).rank(pct=True) * 100 if not move.empty else pd.Series(dtype=float)
    ma200, rsi14, lo20 = px.rolling(200).mean(), _rsi(px, 14), px.rolling(20).min()
    out = pd.DataFrame({
        "px": px, "ma200": ma200, "rsi14": rsi14, "lo20": lo20,
        "vix": al(vix), "vix_vs_avg": al(vix / vma - 1) * 100, "vix_chg": al(vix.pct_change()) * 100,
        "vix_prev_vs_avg": al((vix / vma - 1).shift()) * 100,
        "term": al(term), "move_lvl": al(move), "move_pct": al(move_pct),
    })
    out["move"] = out["move_pct"].ge(90)
    out["pullback"] = (px > ma200) & (rsi14 < 35)
    out["vixfade"] = al(vix_fade.astype(float)).fillna(0).astype(bool)
    out["low_inv"] = (px <= lo20) & out["term"].gt(1)
    recent = out[list(BOTTOM_SIGNALS)].rolling(5, min_periods=1).max().astype(bool)
    out["score"] = recent.sum(axis=1)
    for k in BOTTOM_SIGNALS:
        out[f"{k}_recent"] = recent[k]
    return out


def bottom_confluence_triggers(sig: pd.DataFrame, thr: int = 3) -> pd.DataFrame:
    """First day the 5-day score reaches thr after 10 quiet days, with forward returns from that close."""
    m = sig["score"] >= thr
    prev = m.shift(1, fill_value=False).rolling(10, min_periods=1).max().astype(bool)
    px = sig["px"]
    rows = []
    for d in sig.index[m & ~prev]:
        i = px.index.get_loc(d)
        row = {"Date": d.date(), "Close": round(px.iloc[i], 1), "Active": int(sig["score"].iloc[i])}
        for h in (5, 10, 21):
            row[f"{h}D %"] = (px.iloc[i + h] / px.iloc[i] - 1) * 100 if i + h < len(px) else np.nan
        win = px.iloc[i + 1:i + 22]  # only reported once the full 21-day window has printed
        row["21D trough %"] = (win.min() / px.iloc[i] - 1) * 100 if len(win) == 21 else np.nan
        row["21D peak %"] = (win.max() / px.iloc[i] - 1) * 100 if len(win) == 21 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ── S&P 500 breadth ───────────────────────────────────────────────────────────
# % of S&P 500 members above their 20/50/200-day moving averages, built from every constituent's
# daily close (current members from Wikipedia - so there is survivorship bias in older history).
# The "thrust" signal is the green-bar breadth signal traders post: the 20D breadth washes out
# below an oversold level, then recovers through a trigger level. Default 20 -> 25 fired 36 times
# since 2015 (20-day cooldown); SPX was higher 21 trading days later 74% of the time (+2.2% mean
# vs +1.0% base), but 5 days later it was below a random day's hit rate (retests are common), so
# it marks washouts, not the exact low.
BREADTH_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "breadth_cache", "sp500_close.pkl")
BREADTH_WINDOWS = (20, 50, 200)


@st.cache_data(ttl=604800, show_spinner=False)
def get_sp500_tickers() -> tuple:
    html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                        headers={"User-Agent": "Mozilla/5.0 (macro-dashboard)"}, timeout=30).text
    syms = pd.read_html(io.StringIO(html))[0]["Symbol"].astype(str)
    return tuple(syms.str.replace(".", "-", regex=False))  # BRK.B -> BRK-B on Yahoo


@st.cache_data(ttl=21600, show_spinner=False)
def get_sp500_breadth(start: str) -> pd.DataFrame:
    """Daily % of constituents above each MA in BREADTH_WINDOWS, plus member count. Downloads in
    chunks (each under the yfinance lock, so other tabs' downloads can interleave); falls back to
    the last good close panel on disk if Yahoo or Wikipedia fails. Pure: raises if neither works."""
    import pickle
    try:
        tickers = list(get_sp500_tickers())
        parts = []
        for i in range(0, len(tickers), 100):
            chunk = tickers[i:i + 100]
            raw = _yf_retry(lambda: _yf_download(chunk, start=start, progress=False,
                                                 auto_adjust=True, threads=True))
            parts.append(raw["Close"])
        close = pd.concat(parts, axis=1)
        close.index = pd.to_datetime(close.index).tz_localize(None)
        close = close.loc[:, close.notna().any()]
        if close.shape[1] < 400:
            raise RuntimeError(f"only {close.shape[1]} constituents downloaded")
        os.makedirs(os.path.dirname(BREADTH_CACHE), exist_ok=True)
        with open(BREADTH_CACHE, "wb") as f:
            pickle.dump(close, f)
    except Exception:
        if not os.path.exists(BREADTH_CACHE):
            raise
        with open(BREADTH_CACHE, "rb") as f:
            close = pickle.load(f)
    out = pd.DataFrame(index=close.index)
    for n in BREADTH_WINDOWS:
        ma = close.rolling(n, min_periods=n).mean()
        valid = ma.notna() & close.notna()
        out[f"pct{n}"] = (close > ma).where(valid).sum(axis=1) / valid.sum(axis=1).replace(0, np.nan) * 100
    out["members"] = close.notna().sum(axis=1)
    return out.dropna(subset=[f"pct{BREADTH_WINDOWS[0]}"])


def breadth_thrust_signals(pct: pd.Series, oversold: float, trigger: float,
                           lookback: int = 10, cooldown_days: int = 20) -> pd.DatetimeIndex:
    """Days pct crosses up through `trigger` after printing below `oversold` within the prior
    `lookback` sessions; repeats within `cooldown_days` calendar days are dropped."""
    washed = (pct.rolling(lookback, min_periods=1).min() < oversold).shift(fill_value=False)
    cross = (pct >= trigger) & (pct.shift() < trigger) & washed
    keep, last = [], None
    for d in pct.index[cross]:
        if last is None or (d - last).days > cooldown_days:
            keep.append(d)
        last = d
    return pd.DatetimeIndex(keep)


@st.cache_data(ttl=3600)
def fetch_yf_close_batch(tickers_map: dict, start: str) -> dict:
    """Fetch Close prices for several tickers in ONE yfinance request instead of one request per
    ticker - yfinance batches multi-ticker downloads far more efficiently than N separate calls
    (shared connection handling internally), so this cuts N network round-trips down to 1 for a
    fixed group like MARKET_INDICES or SECTOR_ETFS. tickers_map is {ticker: friendly_label};
    returns {ticker: DataFrame}, each with a single column named by that ticker's friendly_label
    - the exact per-ticker shape fetch_yf_close() returns, so this is a drop-in replacement for a
    dict comprehension of individual fetch_yf_close() calls."""
    tickers = list(tickers_map.keys())
    try:
        hist = _yf_batch_raw(tuple(tickers), start)
    except Exception as e:
        st.warning(f"Could not load batch {tickers}: {e}")
        return {t: pd.DataFrame() for t in tickers}
    if hist.empty:
        return {t: pd.DataFrame() for t in tickers}
    result = {}
    for t, label in tickers_map.items():
        try:
            close = hist["Close"] if len(tickers) == 1 else hist[t]["Close"]
            s = close.dropna()
            df = pd.DataFrame({label: s.values}, index=pd.to_datetime(s.index).tz_localize(None))
            df.index.name = "date"
            result[t] = df
        except (KeyError, TypeError):
            result[t] = pd.DataFrame()
    return result

Z_SCORE_WINDOWS = {"1M": 21, "3M": 63, "1Y": 252}  # trading days - same convention as the CIX
                                                     # backtester's dependent-variable z-score

def calculate_price_zscores(series: pd.Series, windows=Z_SCORE_WINDOWS) -> dict:
    """Latest rolling z-score of a price level against its own trailing history, per window -
    how stretched a ticker is relative to its own recent range, not a return z-score."""
    out = {}
    for label, window in windows.items():
        roll_mean = series.rolling(window).mean()
        roll_std = series.rolling(window).std()
        z = (series - roll_mean) / roll_std
        out[label] = float(z.iloc[-1]) if pd.notna(z.iloc[-1]) else None
    return out

def calculate_period_returns(series: pd.Series, windows=Z_SCORE_WINDOWS) -> dict:
    """% return over each trailing window (1M/3M/1Y trading days), independent of the global
    date-range slider - same fixed-window convention as calculate_price_zscores, so the return
    and z-score bars for the same ticker are directly comparable side by side."""
    out = {}
    for label, window in windows.items():
        if len(series) <= window:
            out[label] = None
            continue
        past = series.iloc[-1 - window]
        out[label] = float((series.iloc[-1] / past - 1) * 100) if past else None
    return out

SECTOR_ETFS = {
    "XLK": "Technology", "XLF": "Financials", "XLE": "Energy", "XLV": "Health Care",
    "XLY": "Cons. Discretionary", "XLP": "Cons. Staples", "XLI": "Industrials",
    "XLB": "Materials", "XLU": "Utilities", "XLRE": "Real Estate", "XLC": "Comm. Services",
}
MARKET_INDICES = {"^GSPC": "S&P 500", "^IXIC": "Nasdaq", "^RUT": "Russell 2000", "^DJI": "Dow Jones"}
# Extra series for the cross-asset correlation matrix (one batched download). ^MOVE is the ICE
# BofA MOVE index - Yahoo's metadata name for it is wrong, but its history matches MOVE (verified:
# 163.7 on 2020-03-09, 160.7 on 2022-10-12, 182.6 on 2023-03-20).
CORR_EXTRA_TICKERS = {"BZ=F": "Brent", "BTC-USD": "BTC", "^MOVE": "MOVE"}
MARKETS_HIST_START = "2015-01-01"  # independent of the global slider - z-scores need a
                                    # trailing window regardless of the selected display range

# ── Oil & Gas (EIA) ──────────────────────────────────────────────────────────────
EIA_BASE = "https://api.eia.gov/v2"

def _eia_get(path, params, retries=3, backoff=1.5):
    params = {**params, "api_key": EIA_API_KEY}
    last_exc = None
    for attempt in range(retries):
        try:
            r = requests.get(f"{EIA_BASE}/{path}", params=params, timeout=20)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_exc = e
            time.sleep(backoff * (attempt + 1))
    raise last_exc

@st.cache_data(ttl=21600, show_spinner=False)
def _eia_weekly_rows(path: str, series_id: str) -> list:
    """Full weekly history for one EIA series (paged 5000 rows at a time). Pure - raises on
    failure, no st.* calls - so the background prefetch can warm it; the get_* wrappers below
    keep their own parsing and warnings."""
    all_rows, offset = [], 0
    while True:
        j = _eia_get(path, {
            "frequency": "weekly", "data[0]": "value", "facets[series][]": series_id,
            "sort[0][column]": "period", "sort[0][direction]": "asc",
            "length": 5000, "offset": offset,
        })
        rows = j["response"]["data"]
        all_rows.extend(rows)
        if len(rows) < 5000:
            break
        offset += 5000
    return all_rows

@st.cache_data(ttl=21600)  # SPR data only updates weekly
def get_spr_level() -> pd.DataFrame:
    """U.S. Strategic Petroleum Reserve crude oil ending stocks, weekly, full history since
    1982 - EIA series WCSSTUS1 (thousand barrels, converted to million barrels here)."""
    if not EIA_API_KEY:
        st.warning("EIA_API_KEY not set - Oil & Gas tab needs a free key from eia.gov/opendata/register.php")
        return pd.DataFrame()
    try:
        all_rows = _eia_weekly_rows("petroleum/stoc/wstk/data/", "WCSSTUS1")
        df = pd.DataFrame(all_rows)
        df["date"] = pd.to_datetime(df["period"])
        df["SPR (Million Barrels)"] = pd.to_numeric(df["value"], errors="coerce") / 1000
        out = df.set_index("date")[["SPR (Million Barrels)"]].sort_index()
        return out
    except Exception as e:
        st.warning(f"Could not load SPR data: {e}")
        return pd.DataFrame()

# Statutory floor for the SPR's non-emergency ("routine") drawdown authority - 42 U.S.C.
# 6241(h): petroleum cannot be drawn down under this authority "if there are fewer than
# 252,400,000 barrels ... in the Reserve", and a drawdown under this specific subsection
# additionally requires "the Secretary of Defense has found that action taken under this
# subsection will not impair national security" - the "SecDef-authorized floor". This does
# NOT apply to the President's separate emergency drawdown authority (subsection (d)), which
# has no statutory minimum. Verified live against the US Code (Cornell Law, 42 USC 6241).
SPR_SECDEF_FLOOR = 252.4  # million barrels

def estimate_time_to_floor(series: pd.Series, floor: float, freq: str = "weekly") -> dict:
    """Projects weeks (or months) until `series` reaches `floor` at the current drawdown pace.
    Weekly series: drawdown rate = 4-period moving average of the period-over-period change
    (smooths weekly noise). Monthly series: drawdown rate = latest single month's change only
    (no averaging - one data point per month is already a smoothed read). Returns
    periods_to_floor=None if the series isn't currently declining (undefined ETA)."""
    diffs = series.diff().dropna()
    if diffs.empty:
        return {"rate_per_period": None, "periods_to_floor": None, "eta_date": None}
    rate = diffs.tail(4).mean() if freq == "weekly" else diffs.iloc[-1]
    current = series.iloc[-1]
    if rate >= 0:  # flat or refilling - no defined time-to-floor
        return {"rate_per_period": float(rate), "periods_to_floor": None, "eta_date": None}
    periods = max((current - floor) / abs(rate), 0)
    unit_days = 7 if freq == "weekly" else 30
    eta_date = series.index[-1] + pd.Timedelta(days=periods * unit_days)
    return {"rate_per_period": float(rate), "periods_to_floor": float(periods), "eta_date": eta_date}

@st.cache_data(ttl=21600)
def get_crude_inventories() -> pd.DataFrame:
    """U.S. commercial crude oil inventories, excluding SPR - the market/demand-driven weekly
    number (distinct from the SPR level, which is policy-driven), EIA series WCESTUS1, thousand
    barrels converted to million barrels. This is the number behind the Wednesday 10:30am ET
    EIA inventory report, one of the most market-moving weekly commodity releases."""
    if not EIA_API_KEY:
        return pd.DataFrame()
    try:
        all_rows = _eia_weekly_rows("petroleum/stoc/wstk/data/", "WCESTUS1")
        df = pd.DataFrame(all_rows)
        df["date"] = pd.to_datetime(df["period"])
        df["Crude Stocks ex-SPR (Million Barrels)"] = pd.to_numeric(df["value"], errors="coerce") / 1000
        return df.set_index("date")[["Crude Stocks ex-SPR (Million Barrels)"]].sort_index()
    except Exception as e:
        st.warning(f"Could not load crude inventory data: {e}")
        return pd.DataFrame()

@st.cache_data(ttl=21600)
def get_refinery_utilization() -> pd.DataFrame:
    """% of operable US refining capacity actively running, weekly, EIA series WPULEUS3.
    Dips during spring/fall maintenance ("turnaround") season are normal; utilization near the
    high-90s means refiners are running near-max with little slack for an unplanned outage."""
    if not EIA_API_KEY:
        return pd.DataFrame()
    try:
        all_rows = _eia_weekly_rows("petroleum/pnp/wiup/data/", "WPULEUS3")
        df = pd.DataFrame(all_rows)
        df["date"] = pd.to_datetime(df["period"])
        df["Refinery Utilization (%)"] = pd.to_numeric(df["value"], errors="coerce")
        return df.set_index("date")[["Refinery Utilization (%)"]].sort_index()
    except Exception as e:
        st.warning(f"Could not load refinery utilization data: {e}")
        return pd.DataFrame()

def get_crack_spreads(start: str, end: str = None) -> pd.DataFrame:
    """3:2:1 crack spread (and the two single-product cracks) from WTI/RBOB/Heating-Oil futures
    - simulates a refiner buying 3 barrels of crude and selling 2 barrels of gasoline + 1 barrel
    of diesel: ((2 x RBOB + 1 x HO) x 42 - 3 x WTI) / 3, in $/bbl. RBOB/HO are quoted $/gallon,
    hence x42 (gallons per barrel) to convert to the same $/bbl basis as WTI."""
    wti  = fetch_yf_close("CL=F", "WTI", start, end)
    rbob = fetch_yf_close("RB=F", "RBOB", start, end)
    ho   = fetch_yf_close("HO=F", "HO", start, end)
    df = pd.concat([wti, rbob, ho], axis=1).dropna()
    if df.empty:
        return pd.DataFrame()
    df["3:2:1 Crack ($/bbl)"] = (2 * df["RBOB"] * 42 + 1 * df["HO"] * 42 - 3 * df["WTI"]) / 3
    df["Gasoline Crack ($/bbl)"] = df["RBOB"] * 42 - df["WTI"]
    df["Heating Oil Crack ($/bbl)"] = df["HO"] * 42 - df["WTI"]
    return df

# ── Date range ────────────────────────────────────────────────────────────────
st.title("🇺🇸 US Macro Dashboard")

DATE_MIN = datetime.date(1990, 1, 1)
DATE_MAX = datetime.date.today()

# date_range_slider is the single source of truth. Once a widget's key is written to via a
# callback (as the two date_inputs below do), Streamlit warns if that SAME widget is also given
# a `value=` on the next render ("created with a default value but also had its value set via
# the Session State API") - so seed it once via setdefault, then never pass `value=` to the
# slider itself.
st.session_state.setdefault("date_range_slider", (DATE_MAX.replace(year=DATE_MAX.year - 5), DATE_MAX))

def _sync_date_range_start():
    _, hi = st.session_state.date_range_slider
    st.session_state.date_range_slider = (st.session_state.date_range_start_input, hi)

def _sync_date_range_end():
    lo, _ = st.session_state.date_range_slider
    st.session_state.date_range_slider = (lo, st.session_state.date_range_end_input)

col_d1, col_d2, col_d3 = st.columns([3, 1, 1])
with col_d1:
    date_range = st.slider(
        "Date Range", min_value=DATE_MIN, max_value=DATE_MAX,
        format="YYYY-MM-DD", key="date_range_slider",
    )
with col_d2:
    st.date_input("Start (exact)", value=date_range[0], min_value=DATE_MIN, max_value=DATE_MAX,
                   key="date_range_start_input", on_change=_sync_date_range_start)
with col_d3:
    st.date_input("End (exact)", value=date_range[1], min_value=DATE_MIN, max_value=DATE_MAX,
                   key="date_range_end_input", on_change=_sync_date_range_end)
date_range = st.session_state.date_range_slider
START = date_range[0].strftime("%Y-%m-%d")
END   = date_range[1].strftime("%Y-%m-%d")

recessions = fetch_recessions(START, END)

# ── Summary bar ───────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Latest Readings & Z-Scores</div>', unsafe_allow_html=True)

Z_WINDOWS_DAILY = {"1M": 21, "3M": 63, "12M": 252}      # trading days
Z_WINDOWS_MONTHLY = {"3M": 3, "12M": 12, "36M": 36}      # months - a literal 1-month rolling
# window can't produce a std (needs >=2 points), so monthly-frequency cards use 3M/12M/36M
# instead of 1M/3M/12M - the closest honest equivalent to the daily convention.

def _zscores(series, windows):
    out = {}
    series = series.dropna()
    for label, window in windows.items():
        if len(series) <= window + 1:
            out[label] = None
            continue
        roll_mean = series.rolling(window).mean()
        roll_std = series.rolling(window).std()
        z = (series - roll_mean) / roll_std
        v = z.iloc[-1]
        out[label] = float(v) if pd.notna(v) else None
    return out

def _z1y(series: pd.Series) -> np.ndarray:
    """Full rolling 1Y (252-trading-day) z-score time series, reindexed back to `series`'s own
    original index - used as hover customdata so a chart can show each point's own trailing-1Y
    z-score alongside its value. Unlike _zscores() above (which only returns the single latest
    reading, for the summary cards), this keeps the whole history so every point on a line
    chart gets its own z-score on hover."""
    clean = series.dropna()
    roll_mean = clean.rolling(252).mean()
    roll_std = clean.rolling(252).std()
    z = (clean - roll_mean) / roll_std
    return z.reindex(series.index).values

# Cards where a MoM/DoD delta reads more naturally in bps than in raw percentage-point terms
# - matches the convention already used for 2s10s/2s5s10s Fly/5s30s. The headline VALUE stays
# in "%" (e.g. "4.75%"); only the delta line switches to bps (e.g. "+2bps" instead of "+0.02%").
YIELD_BPS_DELTA = {"10Y Yield", "2Y Yield", "Fed Funds"}

def _fred_series_retry_core(sid):
    """Thread-safe core of _fred_series_retry() - no Streamlit calls, safe to run in a worker
    thread. Retry on any exception (see _fred_series_retry's docstring for why). Returns
    (series, error_or_None)."""
    try:
        return _fred_full(sid).dropna(), None
    except Exception as e:
        return pd.Series(dtype=float), e

def _fred_series_retry(sid, label):
    """Same retry-on-any-exception + surfaced-warning pattern as fetch(), but returns a raw,
    full-history Series (no start/end bound) instead of a DataFrame - used by
    get_summary_metrics(), whose z-score windows (up to 252 trading days / 36 months) need more
    history than the user's date-range slider might cover. Confirmed live: T10Y2Y going N/A in
    the summary card while still working fine in the Treasury Spreads chart was this exact bug -
    a raw fred.get_series() call with a bare `except:` silently caching a transient FRED hiccup
    as None for the full 1hr TTL, with no retry and no warning, unlike fetch() everywhere else."""
    s, err = _fred_series_retry_core(sid)
    if err is not None:
        st.warning(f"Could not load {label} ({sid}) after 3 attempts: {err}")
    return s

def _value_one_month_ago(s: pd.Series):
    """Value at the nearest trading/reporting date at-or-before exactly one calendar month
    before the series' latest date (e.g. latest = Sep 25 -> looks up Aug 25, or the closest
    earlier date if Aug 25 wasn't a trading day). For a DAILY series, a naive .iloc[-2] is just
    the previous DAY, not a month ago - that was a real bug (confirmed live: 2Y/10Y/2s10s/
    2s5s10s Fly/5s30s "MoM" deltas were actually day-over-day). Returns None if the target
    predates the series' own history."""
    target = s.index[-1] - pd.DateOffset(months=1)
    v = s.asof(target)
    return float(v) if pd.notna(v) else None

@st.cache_data(ttl=3600)
def get_summary_metrics(end):
    metrics = {
        "CPI YoY":       ("CPIAUCSL",   "pct_yoy",  "%",   "M"),
        "Core CPI YoY":  ("CPILFESL",   "pct_yoy",  "%",   "M"),
        "Core PCE YoY":  ("PCEPILFE",   "pct_yoy",  "%",   "M"),
        "Unemp":         ("UNRATE",     "level",     "%",  "M"),
        "NFP MoM":       ("PAYEMS",     "diff_k",    "k",  "M"),
        "10Y Yield":     ("DGS10",      "level",     "%",  "D"),
        "2Y Yield":      ("DGS2",       "level",     "%",  "D"),
        "2s10s":         ("T10Y2Y",     "level_bps","bps", "D"),
        "Fed Funds":     ("FEDFUNDS",   "level",     "%",  "M"),
        "M2 YoY":        ("M2SL",       "pct_yoy",  "%",   "M"),
    }
    # DGS5/DGS30 are only needed for the Fly/5s30s block below; DGS2/DGS10 are already in
    # `metrics` above and reused there instead of being fetched a second time. All distinct
    # series fetched concurrently instead of one at a time - independent network calls, nothing
    # gained from serializing them (this was several seconds to tens of seconds of pure waiting
    # on every cold-cache load before any series had even failed once).
    sid_to_label = {sid: name for name, (sid, *_rest) in metrics.items()}
    sid_to_label["DGS5"] = "5Y (for Fly/5s30s)"
    sid_to_label["DGS30"] = "30Y (for Fly/5s30s)"
    raw = {}
    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="usa_bg_summary") as pool:
        futures = {pool.submit(_fred_series_retry_core, sid): sid for sid in sid_to_label}
        for fut in as_completed(futures):
            sid = futures[fut]
            series, err = fut.result()
            raw[sid] = series
            if err is not None:
                st.warning(f"Could not load {sid_to_label[sid]} ({sid}) after 3 attempts: {err}")

    results = {}
    for name, (sid, calc, unit, freq) in metrics.items():
        s = raw[sid]
        if len(s) < 2:
            results[name] = (None, None, "", "", {}, "")
            continue
        try:
            latest = float(s.iloc[-1])
            if calc in ("level", "level_bps") and freq == "D":
                prev = _value_one_month_ago(s)  # true MoM for daily series - see helper docstring
            else:
                prev = float(s.iloc[-2])
            if calc == "pct_yoy":
                transformed = s.pct_change(12) * 100
                val = transformed.iloc[-1]
                delta = val - transformed.iloc[-2]
            elif calc == "diff_k":
                transformed = s.diff()
                val = transformed.iloc[-1]
                delta = val - transformed.iloc[-2]
            elif calc == "level_bps":
                # FRED reports this series in percentage points (e.g. 0.51 = 51bps)
                transformed = s * 100
                val = latest * 100
                delta = (latest - prev) * 100 if prev is not None else None
            else:
                transformed = s
                val = latest
                delta = (latest - prev) if prev is not None else None
            windows = Z_WINDOWS_DAILY if freq == "D" else Z_WINDOWS_MONTHLY
            z = _zscores(transformed, windows)
            if name in YIELD_BPS_DELTA and delta is not None:
                delta, delta_unit = delta * 100, "bps"
            else:
                delta_unit = unit
            # "as of" = date of the latest observation (monthly series are dated the 1st of their month)
            asof = s.index[-1].strftime("%b %Y") if freq == "M" else s.index[-1].strftime("%d %b %Y")
            results[name] = (val, delta, unit, delta_unit, z, asof)
        except Exception as e:
            st.warning(f"Could not compute {name}: {e}")
            results[name] = (None, None, "", "", {}, "")

    d2, d5, d10, d30 = raw["DGS2"], raw["DGS5"], raw["DGS10"], raw["DGS30"]
    if min(len(d2), len(d5), len(d10), len(d30)) < 2:
        results["2s5s10s Fly"] = (None, None, "", "", {}, "")
        results["5s30s"] = (None, None, "", "", {}, "")
    else:
        try:
            curve = pd.concat([d2, d5, d10, d30], axis=1, keys=["2Y", "5Y", "10Y", "30Y"]).ffill().dropna()
            fly = (2 * curve["5Y"] - curve["10Y"] - curve["2Y"]) * 100  # bps
            fly_prev = _value_one_month_ago(fly)
            results["2s5s10s Fly"] = (float(fly.iloc[-1]),
                                       float(fly.iloc[-1] - fly_prev) if fly_prev is not None else None,
                                       "bps", "bps", _zscores(fly, Z_WINDOWS_DAILY), curve.index[-1].strftime("%d %b %Y"))
            curve_5s30s = (curve["30Y"] - curve["5Y"]) * 100  # bps
            c5s30s_prev = _value_one_month_ago(curve_5s30s)
            results["5s30s"] = (float(curve_5s30s.iloc[-1]),
                                 float(curve_5s30s.iloc[-1] - c5s30s_prev) if c5s30s_prev is not None else None,
                                 "bps", "bps", _zscores(curve_5s30s, Z_WINDOWS_DAILY), curve.index[-1].strftime("%d %b %Y"))
        except Exception as e:
            st.warning(f"Could not compute 2s5s10s Fly / 5s30s: {e}")
            results["2s5s10s Fly"] = (None, None, "", "", {}, "")
            results["5s30s"] = (None, None, "", "", {}, "")

    return results

# ── ISM Manufacturing/Services PMI (scraped from ISM's own PR Newswire distribution) ────────
# ISM stopped feeding FRED years ago (confirmed live: the old NAPM/NAPMPI series no longer
# exist on FRED at all, and the ALFRED datalist that used to host "USA ISM Manufacturing - PMI
# Composite Index" now says "No series in this list"). Full ISM history is subscription-only
# via ismworld.org (their own report pages 404/redirect to an SSO login) and DBnomics' claimed
# ISM mirror (db.nomics.world/ISM/pmi) is broken - confirmed live, its values collapse from a
# real ~48.7 (Aug 2025) to an impossible 11.1 (Sep 2025) onward, clearly a broken scraper, not
# real PMI data (PMI has never printed anywhere near that low). What IS legitimately free: ISM
# distributes its own monthly headline press release via PR Newswire (a public newswire meant
# for redistribution, not a paywalled commercial data vendor like Trading Economics, which also
# carries the real number but under a data-resale license this app has no right to scrape) -
# confirmed live at prnewswire.com/news/institute-for-supply-management/, which lists each
# month's "Manufacturing PMI® at XX.X%; <Month> <Year> ISM® Manufacturing/Services PMI® Report"
# headline directly in the listing itself. History is limited to however far back that listing
# page's titles still match this exact phrasing (~13 months confirmed live 2026-09-28) - ISM
# doesn't publish a free full back-history the way it used to on FRED.
ISM_PR_NEWSWIRE_URL = "https://www.prnewswire.com/news/institute-for-supply-management/"
ISM_PR_PAGES_TO_SCAN = 10  # ~10 pages x 25 items/page comfortably covers the ~13 months found

def _ism_page(page):
    r = requests.get(ISM_PR_NEWSWIRE_URL, params={"page": page, "pagesize": 25},
                      headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                             "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"},
                      timeout=20)
    r.raise_for_status()
    return r.text

@st.cache_data(ttl=21600, show_spinner=False)
def _ism_pages_raw() -> list:
    """All listing pages' HTML, fetched concurrently - PR Newswire takes ~3-9s per page, so the
    old one-page-at-a-time loop was 35-90s (confirmed live: the single slowest thing on the
    whole dashboard). Returned in page order so fetch_ism_pmi's setdefault() still lets the
    newest page win, exactly as before. Pure (raises on failure), so safe to prefetch."""
    with ThreadPoolExecutor(max_workers=ISM_PR_PAGES_TO_SCAN, thread_name_prefix="usa_bg_ism") as pool:
        return list(pool.map(_ism_page, range(1, ISM_PR_PAGES_TO_SCAN + 1)))

@st.cache_data(ttl=21600)
def fetch_ism_pmi() -> pd.DataFrame:
    mfg_months, svc_months = {}, {}
    try:
        for page_html in _ism_pages_raw():
            for val, mon, yr in re.findall(r"Manufacturing PMI[\xae]*\s*at\s*([\d.]+)%;\s*(\w+)\s*(\d{4})\s*ISM", page_html):
                mfg_months.setdefault((mon, yr), float(val))
            for val, mon, yr in re.findall(r"Services PMI[\xae]*\s*at\s*([\d.]+)%;\s*(\w+)\s*(\d{4})\s*ISM", page_html):
                svc_months.setdefault((mon, yr), float(val))
        if not mfg_months and not svc_months:
            st.warning("Could not parse ISM Manufacturing/Services PMI from PR Newswire (page layout may have changed).")
            return pd.DataFrame()
        mfg_s = pd.Series({pd.Timestamp(f"{m} 1, {y}"): v for (m, y), v in mfg_months.items()}).sort_index()
        svc_s = pd.Series({pd.Timestamp(f"{m} 1, {y}"): v for (m, y), v in svc_months.items()}).sort_index()
        df = pd.concat([mfg_s.rename("ISM Manufacturing PMI"), svc_s.rename("ISM Services PMI")], axis=1)
        df.index.name = "date"
        return df
    except Exception as e:
        st.warning(f"Could not load ISM Manufacturing/Services PMI: {e}")
        return pd.DataFrame()

# Kick off every tab's independent loaders now, in the order the tabs render, so network time
# overlaps instead of adding up tab by tab. Only side-effect-free (pure) loaders go here - see
# prefetch(). A series/loader missing from these lists still loads normally in its tab, it
# just doesn't get the head start.
# In render order (header cards, then tab by tab) - ~142 series against FRED's 110/min budget
# here, so the first tabs' series go first and the last ~30 fill in as the rate window rolls.
# ── Truflation (daily alternative US CPI) via TRUF.NETWORK ─────────────────────────────
# Truflation's own REST API needs a paid key, but the same index is published on-chain. Until late
# Oct-2026 the gateway answered raw read-only SQL (`user.query`); it now rejects that with HTTP 403
# "adhoc query not allowed", so reads go through the official SDK (`trufnetwork-sdk-py`, free signed
# reads with a throwaway key). The SDK only ships Python 3.12 wheels, so it runs in-process when it's
# importable, otherwise in a 3.12 venv (TRUF_PYTHON env var, or python_folder/.venv_truf). The last
# good pull is kept on disk so an outage shows stale data rather than nothing.
# One print a day (~12:30-13:50 UTC), daily YoY %. History before ~Aug 2025 was bulk-loaded
# on-chain, so it is not point-in-time.
TRUF_GATEWAY = "https://gateway.mainnet.truf.network"
TRUF_STREAM, TRUF_PROVIDER = "st1e321de22ece39a258bc2588dd2871", "0x4710a8d8f0d845da110086812a32de6d90d7ff5c"
TRUF_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "usa_macro", "truflation_yoy.parquet")
TRUF_VENV_PY = os.environ.get("TRUF_PYTHON") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".venv_truf", "bin", "python")
_TRUF_SDK_SCRIPT = f"""
import json, secrets, time
from trufnetwork_sdk_py.client import TNClient
c = TNClient("{TRUF_GATEWAY}", secrets.token_hex(32))
r = c.get_records(stream_id="{TRUF_STREAM}", data_provider="{TRUF_PROVIDER}", date_from=1262304000,
                  date_to=int(time.time()), use_cache=False)
print(json.dumps([[int(x["EventTime"]), float(x["Value"])] for x in getattr(r, "data", r)]))
"""

def _truflation_sdk_records():
    import importlib.util, subprocess, sys, json as _json
    py = sys.executable if importlib.util.find_spec("trufnetwork_sdk_py") else TRUF_VENV_PY
    if not os.path.exists(py):
        raise RuntimeError("TRUF.NETWORK no longer allows keyless SQL reads (403 'adhoc query not allowed') and the "
                           "trufnetwork-sdk-py Python 3.12 venv isn't set up")
    out = subprocess.run([py, "-c", _TRUF_SDK_SCRIPT], capture_output=True, text=True, timeout=90)
    if out.returncode != 0:
        raise RuntimeError(f"TRUF SDK failed: {(out.stderr or out.stdout).strip().splitlines()[-1][:200]}")
    return _json.loads(out.stdout)

@st.cache_data(ttl=21600, show_spinner=False)
def truflation_headline() -> pd.Series:
    try:
        df = pd.DataFrame(_truflation_sdk_records(), columns=["event_time", "value"])
        df["date"] = pd.to_datetime(df["event_time"], unit="s").dt.normalize()
        s = df.sort_values("event_time").groupby("date")["value"].last().rename("Truflation YoY %")
        s = s[s.index >= "2010-01-01"]
        os.makedirs(os.path.dirname(TRUF_CACHE), exist_ok=True)
        s.to_frame().to_parquet(TRUF_CACHE)
        return s
    except Exception as e:
        if not os.path.exists(TRUF_CACHE):
            raise
        s = pd.read_parquet(TRUF_CACHE).iloc[:, 0].rename("Truflation YoY %")
        s.attrs["stale_note"] = f"Truflation live fetch failed ({e}) - showing the cached history to {s.index[-1]:%d %b %Y}."
        return s

# ── Cleveland Fed inflation nowcast (daily, keyless) ─────────────────────────────────────
# The Cleveland Fed's model nowcasts the MoM % change of CPI / core CPI / PCE / core PCE for the
# current and next unreleased months, updated each business day (oil + gasoline prices + past
# inflation). Same JSON its own chart uses.
@st.cache_data(ttl=21600, show_spinner=False)
def cleveland_inflation_nowcast():
    r = requests.get("https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_month.json",
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    months, asof = {}, None
    for e in r.json():
        vals = {}
        for ds in e.get("dataset", []):
            v = [float(x["value"]) for x in ds.get("data", []) if x.get("value") not in ("", None)]
            if v:
                vals[ds["seriesname"]] = v[-1]
        months[pd.Timestamp(e["chart"]["subcaption"] + "-01")] = vals
        asof = e["chart"].get("_comment", asof)
    return {"asof": pd.Timestamp(asof) if asof else None, "months": months}

def truflation_cpi_nowcast(truf: pd.Series, cpi_level: pd.Series):
    """Where the next headline CPI print (CPIAUCSL, SA) is heading, from Truflation.
    YoY: last CPI YoY + a + b x (change in Truflation's monthly average) - fitted on changes over the
    last 36 prints. Scored out-of-sample on the last 24 prints it beat both "same as last print" and a
    levels regression (RMSE ~0.29 vs 0.32 vs 0.59pp, checked 2026-10-26): Truflation tracks CPI's
    direction far better than its level (housing ~23% of its basket vs ~35% of CPI's).
    MoM: implied by the YoY nowcast and the index level 12 months earlier."""
    lvl = cpi_level.copy()
    yoy = ((lvl / lvl.reindex(lvl.index - pd.DateOffset(months=12)).values - 1) * 100)   # by date: Oct-2025 is missing
    tm = truf.resample("MS").mean()
    d = pd.concat([tm.rename("t"), yoy.rename("c")], axis=1).dropna()
    if len(d) < 40:
        return None
    def bridge(h):
        dd = h.diff().dropna().iloc[-36:]
        b, a = np.polyfit(dd["t"], dd["c"], 1)
        return a, b
    errs = []
    for i in range(len(d) - 24, len(d)):
        a, b = bridge(d.iloc[:i])
        errs.append(d["c"].iloc[i] - (d["c"].iloc[i - 1] + a + b * (d["t"].iloc[i] - d["t"].iloc[i - 1])))
    rmse = float(np.sqrt(np.mean(np.square(errs))))
    a, b = bridge(d)
    last_m = lvl.dropna().index[-1]
    nxt = last_m + pd.DateOffset(months=1)
    if nxt not in tm.index:
        return None
    y = d["c"].iloc[-1] + a + b * (tm[nxt] - d["t"].iloc[-1])
    base_m = nxt - pd.DateOffset(months=12)
    base = lvl.get(base_m, np.nan)
    interp = False
    if pd.isna(base):   # missing month (Oct-2025, shutdown): geometric mean of its neighbours
        lo, hi = lvl.get(base_m - pd.DateOffset(months=1), np.nan), lvl.get(base_m + pd.DateOffset(months=1), np.nan)
        base, interp = np.sqrt(lo * hi), True
    mom = (base * (1 + y / 100) / lvl[last_m] - 1) * 100
    return {"month": nxt, "yoy": float(y), "mom": float(mom), "band": 1.28 * rmse, "rmse": rmse,
            "days": int(truf[(truf.index >= nxt) & (truf.index < nxt + pd.DateOffset(months=1))].count()), "base_interpolated": interp, "beta": float(b)}

PREFETCH_FRED_SERIES = [
    "USREC", "EFFR", "FEDTARMDLR", "CPIAUCSL", "CPILFESL", "PCEPILFE", "UNRATE", "PAYEMS",
    "DGS10", "DGS2", "T10Y2Y", "FEDFUNDS", "M2SL", "DGS5", "DGS30", "WALCL", "TREAST", "SOFR",
    "IORB", "RRPONTSYAWARD", "SRFTSYD", "DFII5", "DFII10", "T5YIE", "T10YIE", "BAMLC0A0CM", "BAMLH0A0HYM2",
    "DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS3", "DGS7", "DGS20", "PCEPI", "PPIACO", "RSAFS",
    "IQ", "IR", "UMCSENT", "MICH", "EXPINF5YR", "CPIUFDSL", "CPIENGSL", "CUSR0000SAH1",
    "CPIAPPSL", "CPITRNSL", "CPIMEDSL", "CPIRECSL", "CPIEDUSL", "CPIOGSSL", "DMOTRG3Q086SBEA",
    "DFDHRG3Q086SBEA", "DREQRG3Q086SBEA", "DODGRG3Q086SBEA", "DFXARG3Q086SBEA",
    "DCLORG3Q086SBEA", "DGOERG3Q086SBEA", "DONGRG3Q086SBEA", "DHUTRG3Q086SBEA",
    "DHLCRG3Q086SBEA", "DTRSRG3Q086SBEA", "DRCARG3Q086SBEA", "DFSARG3Q086SBEA",
    "DIFSRG3Q086SBEA", "DOTSRG3Q086SBEA", "DNPIRG3Q086SBEA", "DMOTRC1Q027SBEA",
    "DFDHRC1Q027SBEA", "DREQRC1Q027SBEA", "DODGRC1Q027SBEA", "DFXARC1Q027SBEA",
    "DCLORC1Q027SBEA", "DGOERC1Q027SBEA", "DONGRC1Q027SBEA", "DHUTRC1Q027SBEA",
    "DHLCRC1Q027SBEA", "DTRSRC1Q027SBEA", "DRCARC1Q027SBEA", "DFSARC1Q027SBEA",
    "DIFSRC1Q027SBEA", "DOTSRC1Q027SBEA", "DNPIRC1Q027SBEA", "DDURRG3M086SBEA",
    "DNDGRG3M086SBEA", "DSERRG3M086SBEA", "PCE", "PCEDG", "PCEND", "PCES", "GASREGW", "GASDESW",
    "CES0500000003", "CIVPART", "LNS11300060", "ICSA", "JTSJOL", "UNEMPLOY", "JTSQUR", "JTSLDR", "JTSHIR",
    "U1RATE", "U2RATE", "U4RATE", "U5RATE", "U6RATE", "CGBD25O", "LNS14000003", "LNS14000002",
    "LNS14000006", "LNS14000009", "LNS14000012", "LNS14027662", "ADPWINDCONNERSA",
    "ADPWINDINFONERSA", "ADPWINDPROBUSNERSA", "ADPWINDLSHPNERSA", "ADPWINDEDHLTNERSA",
    "ADPWINDTTUNERSA", "ADPWINDFINNERSA", "GDPC1", "GDP", "GDPNOW", "CFSBCACTIVITYMFG",
    "CFSBCACTIVITYNMFG", "EXHOSLUSM495S", "HSN1F", "HOUST", "PERMIT", "COMPUTSA", "CSUSHPINSA",
    "MORTGAGE30US", "MORTGAGE15US", "MSACSR", "HOSSUPUSM673N", "MSPUS", "RHORUSQ156N", "FIXHAI",
    "RRPONTSYD", "CFNAI", "WEI", "RECPROUSM156N", "GACDFSA066MSFRBPHI", "GAFDISA066MSFRBNY",
]

for _sid in PREFETCH_FRED_SERIES:
    prefetch(_fred_full, _sid, pool="fred", every=3000)
prefetch(get_fedwatch_probabilities, 2)
prefetch(get_fedwatch_history, 2)
prefetch(get_sep_data)
prefetch(load_auctions_data)
prefetch(_ism_pages_raw)
if EIA_API_KEY:
    prefetch(_eia_weekly_rows, "petroleum/stoc/wstk/data/", "WCSSTUS1")
    prefetch(_eia_weekly_rows, "petroleum/stoc/wstk/data/", "WCESTUS1")
    prefetch(_eia_weekly_rows, "petroleum/pnp/wiup/data/", "WPULEUS3")
for _tkr in ("CL=F", "RB=F", "HO=F"):  # crack spreads - follow the date slider
    prefetch(_yf_close_raw, _tkr, START, END)
prefetch(get_tga_balance, START, END)
prefetch(truflation_headline)
prefetch(cleveland_inflation_nowcast)
prefetch(get_debt_subject_to_limit, START, END)
prefetch(get_mts_monthly)
prefetch(get_category_spend, tuple(FISCAL_SPEND_GROUPS[next(iter(FISCAL_SPEND_GROUPS))]), "2022-01-01")
for _tkr in ("SPY", "TLT", "^VIX", "DX-Y.NYB", "GC=F"):
    prefetch(_yf_close_raw, _tkr, MARKETS_HIST_START, None)
prefetch(_yf_batch_raw, tuple(MARKET_INDICES), MARKETS_HIST_START)
prefetch(_yf_batch_raw, tuple(SECTOR_ETFS), MARKETS_HIST_START)
prefetch(_yf_batch_raw, tuple(CORR_EXTRA_TICKERS), MARKETS_HIST_START)
prefetch(_yf_batch_raw, tuple(BOTTOM_SIGNAL_INDICES), MARKETS_HIST_START)
prefetch(get_sp500_breadth, MARKETS_HIST_START, every=10800)
prefetch(_yf_last_close, "^VIX9D", every=600)
prefetch(_yf_last_close, "^VIX3M", every=600)
prefetch(_yf_trailing_pe, "SPY", every=600)

with st.spinner("Loading summary metrics…"):
    summary = get_summary_metrics(END)

summary_items = list(summary.items())
ROW_SIZE = 6
for row_start in range(0, len(summary_items), ROW_SIZE):
    row_items = summary_items[row_start:row_start + ROW_SIZE]
    cols = st.columns(ROW_SIZE)
    for col, (name, (val, delta, unit, delta_unit, z, asof)) in zip(cols, row_items):
        with col:
            if val is None:
                st.markdown(f'<div class="metric-card"><div class="metric-label">{name}</div><div class="metric-value neutral">N/A</div></div>', unsafe_allow_html=True)
                continue
            val_str   = f"{val:+.0f}{unit}" if unit in ("k", "bps") else f"{val:.2f}{unit}"
            if delta is None:
                delta_str = ""
            else:
                delta_str = f"{delta:+.0f}{delta_unit}" if delta_unit in ("k", "bps") else f"{delta:+.2f}{delta_unit}"
            delta_cls = "positive" if (delta or 0) > 0 else "negative" if (delta or 0) < 0 else "neutral"

            z_spans = []
            for zlabel, zval in (z or {}).items():
                if zval is None:
                    z_spans.append(f'<span class="neutral">{zlabel} n/a</span>')
                else:
                    zcls = "positive" if zval > 0 else "negative" if zval < 0 else "neutral"
                    z_spans.append(f'<span class="{zcls}">{zlabel} {zval:+.1f}</span>')
            z_line = "".join(z_spans)

            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">{name}</div>
              <div class="metric-value neutral">{val_str}</div>
              <div class="metric-delta {delta_cls}">{delta_str} MoM</div>
              <div class="metric-z">{z_line}</div>
              <div class="metric-asof">as of {asof}</div>
            </div>""", unsafe_allow_html=True)
    st.markdown("<div style='margin-top:8px'></div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Rates Monitor (outrights / spreads / flies) ─────────────────────────────────
# Uses each series' FULL history via _fred_full (not the date-slider slice), so z-scores and
# 5Y percentiles don't change when the user narrows the date range.
RM_TENORS = {"1M": ("DGS1MO", 1 / 12), "3M": ("DGS3MO", 0.25), "6M": ("DGS6MO", 0.5), "1Y": ("DGS1", 1),
             "2Y": ("DGS2", 2), "3Y": ("DGS3", 3), "5Y": ("DGS5", 5), "7Y": ("DGS7", 7), "10Y": ("DGS10", 10),
             "20Y": ("DGS20", 20), "30Y": ("DGS30", 30)}
# spread/fly = Σ weight × yield (bp). "Long" the spread = steepener / long fly = pay the positive-weight legs.
RM_SPREADS = {"2s5s": {"5Y": 1, "2Y": -1}, "2s10s": {"10Y": 1, "2Y": -1}, "5s10s": {"10Y": 1, "5Y": -1},
              "5s30s": {"30Y": 1, "5Y": -1}, "10s30s": {"30Y": 1, "10Y": -1}, "3M10Y": {"10Y": 1, "3M": -1}}
RM_FLIES = {"2s5s10s": {"5Y": 2, "2Y": -1, "10Y": -1}, "5s10s30s": {"10Y": 2, "5Y": -1, "30Y": -1},
            "10s20s30s": {"20Y": 2, "10Y": -1, "30Y": -1}, "1s10s20s": {"10Y": 2, "1Y": -1, "20Y": -1}}

def _rm_series():
    ids = [sid for sid, _ in RM_TENORS.values()] + ["EFFR", "SOFR"]
    out = {}
    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="usa_bg_rm") as pool:
        for sid, (s, err) in zip(ids, pool.map(lambda i: _fred_series_retry_core(i), ids)):
            out[sid] = s
    return out

def _rm_pctile(s, years):
    w = s[s.index >= s.index[-1] - pd.DateOffset(years=years)]
    return float((w <= w.iloc[-1]).mean() * 100) if len(w) > 20 else np.nan

def _rm_chg(s, offset):
    prev = s.asof(s.index[-1] - offset)
    return float(s.iloc[-1] - prev) if pd.notna(prev) else np.nan

def build_rates_monitor():
    """Returns (outrights_df, spreads_df, flies_df, sofr_level, sofr_date, legs)."""
    raw = _rm_series()
    curve = pd.concat({t: raw[sid] for t, (sid, _) in RM_TENORS.items()}, axis=1).dropna(how="all")
    sofr = raw["SOFR"].dropna()
    fund, fund_dt = float(sofr.iloc[-1]), sofr.index[-1]
    last = curve.ffill().iloc[-1].dropna()
    xs = np.array([RM_TENORS[t][1] for t in last.index]); o = np.argsort(xs)
    xs, ys = xs[o], last.values[o]

    def _mdur(y, T):
        """Modified duration of a par bond (semi-annual coupons) with T years left; 0 once it has matured."""
        return 0.0 if T <= 0 else (1 - (1 + y / 200) ** (-2 * T)) / (y / 100)

    # Everything in bp of yield per unit of TODAY's DV01, so DV01-neutral spread/fly legs simply add:
    #   breakeven carry = (yield − SOFR) / D(T)
    #   roll            = [y(T) − y(T−1)] × D(T−1) / D(T)
    # Roll uses the duration the bond will have a year from now: the yield drop from rolling down the curve is
    # earned on a bond that is one year shorter (valuing it at today's duration overstated short legs - a 2Y's
    # roll by ~2x). A 1Y held for a year matures at par: its whole excess return is carry and its roll is 0.
    # Tenors under 1Y mature before the 1Y horizon (the result depends on reinvestment), so they stay blank.
    legs = {}
    for t, (_, T) in RM_TENORS.items():
        if t not in last:
            continue
        y = float(last[t])
        running = (y - fund) * 100                               # bp/yr of notional, receiving the tenor funded at SOFR
        if T < 1:
            legs[t] = (running, np.nan, np.nan, y, np.nan)
            continue
        y_h = float(np.interp(T - 1, xs, ys)) if T > 1 else y    # T−1 point on today's curve (a 1Y simply matures)
        d_now, d_h = _mdur(y, T), _mdur(y_h, T - 1)
        be = running / d_now
        roll = (y - y_h) * 100 * d_h / d_now
        legs[t] = (running, be, roll, y, d_now)

    def row(name, s, unit, running=np.nan, be=np.nan, roll=np.nan):
        s = s.dropna()
        m = 100 if unit == "%" else 1
        z = _zscores(s, Z_WINDOWS_DAILY)
        vol = s.diff().iloc[-252:].std() * m * np.sqrt(252)
        cr = be + roll
        return {"Instrument": name, "Level": float(s.iloc[-1]), "_unit": unit,
                "Δ1D (bp)": (s.iloc[-1] - s.iloc[-2]) * m, "Δ1W (bp)": _rm_chg(s, pd.Timedelta(days=7)) * m,
                "Δ1M (bp)": _rm_chg(s, pd.DateOffset(months=1)) * m, "Δ3M (bp)": _rm_chg(s, pd.DateOffset(months=3)) * m,
                "Z 1M": z["1M"], "Z 3M": z["3M"], "Z 12M": z["12M"], "1Y %ile": _rm_pctile(s, 1), "5Y %ile": _rm_pctile(s, 5),
                "Carry (bp/yr)": running, "Breakeven carry (bp yld/yr)": be, "Roll 1Y (bp)": roll,
                "Carry+Roll (bp yld/yr)": cr, "1Y vol (bp)": vol,
                "C+R / Vol": cr / vol if pd.notna(cr) and vol else np.nan, "As of": s.index[-1]}

    outr = [row("SOFR", sofr, "%"), row("EFFR", raw["EFFR"], "%")]
    outr += [row(f"{t} UST", curve[t], "%", *legs[t][:3]) for t in RM_TENORS if t in legs]

    def combo(defs):
        rows = []
        for n, w in defs.items():
            s = sum(curve[k] * v for k, v in w.items()).dropna() * 100
            be = -sum(v * legs[k][1] for k, v in w.items())       # DV01-neutral legs add in bp of yield
            roll = -sum(v * legs[k][2] for k, v in w.items())
            rows.append(row(n, s, "bp", np.nan, be, roll))
        return rows
    spr = combo(RM_SPREADS) + [row("EFFR − SOFR", ((raw["EFFR"] - sofr) * 100).dropna(), "bp")]
    fly = combo(RM_FLIES)
    return pd.DataFrame(outr), pd.DataFrame(spr), pd.DataFrame(fly), fund, fund_dt, legs

def _rm_zcolor(v):
    if pd.isna(v):
        return "color: #5f6b7e"
    a = min(abs(v) / 2.5, 1.0)
    return f"background-color: rgba({'38,166,154' if v > 0 else '239,83,80'},{0.10 + 0.5 * a:.2f}); color: #e0e0e0"

def _rm_signcolor(v):
    return "color: #8a94a6" if pd.isna(v) or v == 0 else ("color: #26a69a" if v > 0 else "color: #ef5350")

def _rm_pctcolor(v):
    return "color: #5f6b7e" if pd.isna(v) else _rm_zcolor((v - 50) / 20)

def render_rates_monitor_table(df, key, show_running):
    """One monitor table with its own multi-column sort controls (priority order + per-column direction)."""
    if not show_running:
        df = df.drop(columns="Carry (bp/yr)")
    sortable = [c for c in df.columns if not c.startswith("_")]
    s1, s2 = st.columns([3, 2])
    sort_cols = s1.multiselect("Sort by (priority order — first pick sorts first)", sortable, default=[],
                               key=f"rm_sort_{key}", placeholder="Default order")
    asc = []
    if sort_cols:
        for dc, col in zip(s2.columns(len(sort_cols)), sort_cols):
            asc.append(dc.radio(col, ["↓ Desc", "↑ Asc"], key=f"rm_dir_{key}_{col}") == "↑ Asc")
    else:
        s2.caption("Pick one or more columns to sort by, or click a column header for a quick single-column sort.")
    if sort_cols:
        df = df.sort_values(sort_cols, ascending=asc, na_position="last", kind="mergesort")
    view = df.copy()
    view["Level"] = [f"{v:.3f}%" if u == "%" else f"{v:+.1f}bp" for v, u in zip(view["Level"], view["_unit"])]
    view["As of"] = view["As of"].dt.strftime("%d %b")
    view = view.drop(columns="_unit")
    chg = ["Δ1D (bp)", "Δ1W (bp)", "Δ1M (bp)", "Δ3M (bp)"]
    carry = [c for c in ["Carry (bp/yr)", "Breakeven carry (bp yld/yr)", "Roll 1Y (bp)", "Carry+Roll (bp yld/yr)"] if c in view]
    # Display values are pre-formatted text ("—" for missing): st.dataframe ignores a Styler's formatting for
    # missing values and prints "None" (verified 2026-10-09). Colours are computed from the numbers.
    formats = {**{c: "+.1f" for c in chg + carry}, "Z 1M": "+.2f", "Z 3M": "+.2f", "Z 12M": "+.2f",
               "1Y %ile": ".0f", "5Y %ile": ".0f", "1Y vol (bp)": ".0f", "C+R / Vol": "+.2f"}
    num = view.copy()
    for c, f in formats.items():
        if c in view:
            num[c] = pd.to_numeric(num[c], errors="coerce")
            view[c] = ["—" if pd.isna(v) else format(v, f) for v in num[c]]
    def _colors(fn, cols):
        return lambda col: [fn(v) for v in num[col.name]] if col.name in cols else [""] * len(col)
    zc = ["Z 1M", "Z 3M", "Z 12M", "C+R / Vol"]
    pc = ["1Y %ile", "5Y %ile"]
    styled = (view.style.apply(_colors(_rm_signcolor, chg + carry), subset=[c for c in chg + carry if c in view])
              .apply(_colors(_rm_zcolor, zc), subset=zc).apply(_colors(_rm_pctcolor, pc), subset=pc))
    st.dataframe(styled, hide_index=True, use_container_width=True, height=36 * (len(view) + 1))
    csv_download(df.drop(columns="_unit"), f"rates_monitor_{key}")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "Treasury & Rates",
    "US Markets",
    "Prices",
    "Oil & Gas",
    "Labour Market",
    "Economic Activity",
    "Housing",
    "Fiscal",
    "Indicators",
    "Economic Calendar",
])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — Monetary & Rates
# ════════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.header("Monetary Policy & Rates")

    with st.expander("Rates Monitor — outrights, spreads & flies", expanded=True):
        with st.spinner("Building rates monitor…"):
            try:
                rm_out, rm_spr, rm_fly, rm_fund, rm_fund_dt, rm_legs = build_rates_monitor()
            except Exception as e:
                st.warning(f"Could not build the rates monitor: {e}")
                rm_out = None
        if rm_out is not None:
            st.caption(f"Carry is for receiving each tenor funded at SOFR ({rm_fund:.2f}%, {rm_fund_dt:%d %b}). "
                       "Carry (bp/yr) = (yield − SOFR) × 100, annualised running carry. Breakeven carry = that ÷ modified "
                       "duration. Roll 1Y = the yield drop from rolling one year down today's curve × the bond's duration a year "
                       "from now ÷ today's duration (a 1Y simply matures, so all its return is carry and its roll is 0). Both are "
                       "in bp of yield per unit of today's DV01, so DV01-neutral spread/fly legs add straight up. "
                       "C+R / Vol = (breakeven carry + roll) ÷ 1Y realised vol. Tenors under 1Y (and spreads using them) are blank, "
                       "since they mature before the 1Y horizon. Use the toggle below for steepener vs flattener, and the leg "
                       "breakdown to see how each spread nets. Z-scores and percentiles use full history, "
                       "independent of the date slider.")
            with st.expander("Outright Rates", expanded=True):
                render_rates_monitor_table(rm_out, "outright", show_running=True)

            # Position toggle + leg breakdown (same as indonesia_macro.py)
            rm_side = st.radio("Spreads & flies shown for", ["Steepener / long fly", "Flattener / short fly"], horizontal=True,
                               key="us_rm_side",
                               help="Steepener = receive the short leg, pay the long leg (profits if the spread widens). "
                                    "Flattener = the reverse. Long fly = pay the belly, receive the wings. Level, changes and "
                                    "z-scores describe the spread itself and don't change; carry and roll flip sign.")
            rm_sign = 1 if rm_side.startswith("Steepener") else -1

            def _rm_side_view(df):
                df = df.copy()
                for c in ["Breakeven carry (bp yld/yr)", "Roll 1Y (bp)", "Carry+Roll (bp yld/yr)", "C+R / Vol"]:
                    if c in df:
                        df[c] = df[c] * rm_sign
                return df
            with st.expander("Spreads", expanded=True):
                render_rates_monitor_table(_rm_side_view(rm_spr), "spreads", show_running=False)
            with st.expander("Flies", expanded=True):
                render_rates_monitor_table(_rm_side_view(rm_fly), "flies", show_running=False)
            with st.expander("Leg breakdown — how a spread's carry & roll nets out", expanded=False):
                _combos = {**RM_SPREADS, **RM_FLIES}
                _avail = [n for n, w in _combos.items() if all(k in rm_legs and pd.notna(rm_legs[k][1]) for k in w)]
                if _avail:
                    _pick = st.selectbox("Spread or fly", _avail, key="us_rm_leg_pick")
                    _w = _combos[_pick]
                    _ref = max(_w, key=lambda k: {k: v[1] for k, v in RM_TENORS.items()}[k])
                    _rows = []
                    for k, wt in sorted(_w.items(), key=lambda kv: {k: v[1] for k, v in RM_TENORS.items()}[kv[0]]):
                        running, be, roll, y, d_now = rm_legs[k]
                        pos = -1 * np.sign(wt) * rm_sign                    # +1 = receive (long bond), -1 = pay
                        _rows.append({"Leg": k, "Yield": f"{y:.3f}%", "Position": "Receive (long bond)" if pos > 0 else "Pay (short bond)",
                                       "DV01 weight": abs(wt), "Notional vs longest leg": abs(wt) / d_now / (abs(_w[_ref]) / rm_legs[_ref][4]),
                                       "Carry (bp yld/yr)": pos * abs(wt) * be, "Roll (bp)": pos * abs(wt) * roll,
                                       "Carry+Roll (bp)": pos * abs(wt) * (be + roll)})
                    _ldf = pd.DataFrame(_rows)
                    _ldf = pd.concat([_ldf, pd.DataFrame([{"Leg": "Net", "Yield": "", "Position": rm_side, "DV01 weight": np.nan,
                                                           "Notional vs longest leg": np.nan,
                                                           **{c: _ldf[c].sum() for c in ["Carry (bp yld/yr)", "Roll (bp)", "Carry+Roll (bp)"]}}])],
                                     ignore_index=True)
                    _disp = _ldf.copy()
                    for c, f in [("DV01 weight", ".0f"), ("Notional vs longest leg", ".2f"), ("Carry (bp yld/yr)", "+.1f"),
                                 ("Roll (bp)", "+.1f"), ("Carry+Roll (bp)", "+.1f")]:
                        _disp[c] = ["" if pd.isna(v) else format(v, f) for v in _ldf[c]]
                    st.table(_disp.set_index("Leg"))
                    st.caption("Each leg is sized to its DV01 weight (spreads 1:1, flies 1:2:1), so a parallel move nets to "
                               "zero - which needs a much larger notional in the short leg. Carry and roll are in bp of yield "
                               "per unit of DV01, so the legs add straight up to the net.")
    with st.spinner("Loading monetary data…"):
        maturities = {
            "1M":"DGS1MO","3M":"DGS3MO","6M":"DGS6MO","1Y":"DGS1",
            "2Y":"DGS2","3Y":"DGS3","5Y":"DGS5","7Y":"DGS7",
            "10Y":"DGS10","20Y":"DGS20","30Y":"DGS30"
        }
        # 24 independent FRED series fetched concurrently instead of one at a time - this block
        # alone was a large share of this tab's cold-load time when done sequentially.
        _rates_jobs = [
            ("WALCL", "Fed Total Assets (M)"), ("TREAST", "Fed Treasuries (M)"), ("M2SL", "M2"),
            ("SOFR", "SOFR"), ("IORB", "IORB"), ("RRPONTSYAWARD", "ON RRP"), ("EFFR", "EFFR"),
            ("SRFTSYD", "SRF"),
            ("DFII5", "5Y Real Yield"), ("DFII10", "10Y Real Yield"),
            ("T5YIE", "5Y Breakeven"), ("T10YIE", "10Y Breakeven"),
            ("BAMLC0A0CM", "IG OAS"), ("BAMLH0A0HYM2", "HY OAS"),
        ] + [(code, label) for label, code in maturities.items()]
        _rates_raw = fetch_many([(sid, label, START, END) for sid, label in _rates_jobs])

        fed_total  = _rates_raw["Fed Total Assets (M)"]
        fed_tres   = _rates_raw["Fed Treasuries (M)"]
        m2         = _rates_raw["M2"]
        sofr       = _rates_raw["SOFR"]
        iorb       = _rates_raw["IORB"]
        rrp        = _rates_raw["ON RRP"]
        srf        = _rates_raw["SRF"]
        effr       = _rates_raw["EFFR"]
        tips_5y    = _rates_raw["5Y Real Yield"]
        tips_10y   = _rates_raw["10Y Real Yield"]
        be_5y2     = _rates_raw["5Y Breakeven"]
        be_10y2    = _rates_raw["10Y Breakeven"]
        ig_oas     = _rates_raw["IG OAS"]
        hy_oas     = _rates_raw["HY OAS"]
        yc = pd.concat([_rates_raw[label] for label in maturities.keys()], axis=1)

    # Fed balance sheet breakdown
    fed_total_T = fed_total["Fed Total Assets (M)"] / 1e6 if not fed_total.empty else pd.Series()
    fig_fed = go.Figure()
    if not fed_total.empty:
        fig_fed.add_trace(go.Scatter(x=fed_total.index, y=fed_total_T,
                                     name="Total Assets", line=dict(color="#90a4d4", width=2)))
    if not fed_tres.empty:
        fig_fed.add_trace(go.Scatter(x=fed_tres.index, y=fed_tres["Fed Treasuries (M)"] / 1e6,
                                     name="Treasuries", fill="tozeroy",
                                     line=dict(color="#42a5f5"), fillcolor="rgba(66,165,245,0.15)"))
    fig_fed.update_layout(**base_layout("Fed Balance Sheet ($T)"))
    fig_fed.update_yaxes(ticksuffix="T")
    add_recessions(fig_fed, recessions)

    # M2
    m2_data = pd.DataFrame(index=m2.index) if not m2.empty else pd.DataFrame()
    if not m2.empty:
        # M2SL is published in Billions of Dollars - /1e3 converts to Trillions (M2 is
        # currently ~$22T, so /1e3 on a ~22,000 billions reading is correct; the column/axis
        # just need to say Trillions, not Billions).
        m2_data["M2 (Trillions)"] = m2["M2"] / 1e3
        m2_data["YoY %"] = (m2["M2"].pct_change(12) * 100).round(3)
        m2_data["MoM %"] = (m2["M2"].pct_change() * 100).round(3)
    fig_m2 = go.Figure()
    if not m2_data.empty:
        fig_m2.add_trace(go.Scatter(x=m2_data.index, y=m2_data["M2 (Trillions)"],
                                    name="M2 Level", line=dict(color="#26a69a"), yaxis="y"))
        fig_m2.add_trace(go.Scatter(x=m2_data.index, y=m2_data["YoY %"],
                                    name="YoY %", line=dict(color="#ff9800"), yaxis="y2"))
    fig_m2.update_layout(**dual_axis_layout("M2 Money Supply", "Trillions $", "YoY %"))
    add_recessions(fig_m2, recessions)

    # Policy rates
    fig_rates = go.Figure()
    # SRF = Standing Repo Facility minimum bid rate (FRED SRFTSYD, from its July 2021 launch) -
    # the ceiling of the corridor, set at the top of the fed funds target range, just as ON RRP
    # is the floor - so SOFR printing at/above it flags repo-market stress.
    for df_r, col, color, dash in [(effr,"EFFR","#ef5350",None),(sofr,"SOFR","#26a69a",None),
                                   (iorb,"IORB","#ff9800",None),(rrp,"ON RRP","#ab47bc",None),
                                   (srf,"SRF","#eda100","dash")]:
        if not df_r.empty:
            fig_rates.add_trace(go.Scatter(x=df_r.index, y=df_r.iloc[:,0],
                                           name=col, line=dict(color=color, dash=dash)))
    fig_rates.update_layout(**base_layout("Policy Rates"))
    add_recessions(fig_rates, recessions)

    # Yield curve snapshots
    if not yc.empty:
        latest_date = yc.dropna(how="all").index[-1]
        snap_labels = {"Latest": 0, "1D Ago": -1, "1W Ago": -5, "1M Ago": -21}
        snap_colors = {"Latest":"cyan","1D Ago":"magenta","1W Ago":"orange","1M Ago":"green"}
        fig_yc = go.Figure()
        for label, offset in snap_labels.items():
            idx = max(0, len(yc) - 1 + offset)
            snap_date = yc.index[idx]
            row_vals  = yc.iloc[idx]
            fig_yc.add_trace(go.Scatter(
                x=list(maturities.keys()), y=row_vals.values,
                mode="lines+markers", name=f"{label} ({snap_date.date()})",
                line=dict(color=snap_colors[label],
                          width=2 if label=="Latest" else 1,
                          dash="solid" if label=="Latest" else "dash"),
            ))
        fig_yc.update_layout(**base_layout(f"US Treasury Yield Curve — Snapshots"))
        fig_yc.update_xaxes(title="Maturity", gridcolor=GRID_COLOR)
        fig_yc.update_yaxes(title="Yield (%)", ticksuffix="%", gridcolor=GRID_COLOR)

        # Yield curve changes (bar)
        latest_row = yc.iloc[-1]
        fig_yc_chg = go.Figure()
        for label, offset in [("1D Ago",-1),("1W Ago",-5),("1M Ago",-21)]:
            idx = max(0, len(yc) - 1 + offset)
            chg = (latest_row - yc.iloc[idx]) * 100  # in bps
            colors_bar = ["#26a69a" if v >= 0 else "#ef5350" for v in chg]
            fig_yc_chg.add_trace(go.Bar(
                x=list(maturities.keys()), y=chg,
                name=label, marker_color=snap_colors[label], opacity=0.8,
            ))
        fig_yc_chg.update_layout(**base_layout("Yield Curve Changes (bps)"), barmode="group")
        fig_yc_chg.update_yaxes(ticksuffix=" bps")
    else:
        fig_yc = fig_yc_chg = go.Figure()

    # Treasury spreads
    spreads = pd.DataFrame()
    if not yc.empty:
        # yc is in percentage points (e.g. 4.15 = 4.15%); *100 converts the spread to bps
        spreads["2s10s"]   = (yc.get("10Y",pd.Series()) - yc.get("2Y",pd.Series())) * 100
        spreads["10Y-3M"]  = (yc.get("10Y",pd.Series()) - yc.get("3M",pd.Series())) * 100
        spreads["2s5s"]    = (yc.get("5Y",pd.Series())  - yc.get("2Y",pd.Series())) * 100
        spreads["10s30s"]  = (yc.get("30Y",pd.Series()) - yc.get("10Y",pd.Series())) * 100
        spreads["5s30s"]   = (yc.get("30Y",pd.Series()) - yc.get("5Y",pd.Series())) * 100
        # Butterfly: 2x the belly minus both wings - same definition as the "2s5s10s Fly"
        # summary metric above, just as a full time series instead of a single latest figure.
        spreads["2s5s10s Fly"] = (2 * yc.get("5Y",pd.Series()) - yc.get("10Y",pd.Series()) - yc.get("2Y",pd.Series())) * 100
        spreads = spreads.dropna(how="all")
    fig_spreads = go.Figure()
    for col in spreads.columns:
        fig_spreads.add_trace(go.Scatter(
            x=spreads.index, y=spreads[col], name=col, mode="lines",
            customdata=_z1y(spreads[col]),
            hovertemplate=f"%{{x|%Y-%m-%d}}<br>{col}: %{{y:.1f}} bps<br>Z (1Y): %{{customdata:.2f}}<extra></extra>"))
    fig_spreads.add_hline(y=0, line_dash="dot", line_color="#555")
    fig_spreads.update_layout(**base_layout("Treasury Yield Spreads (bps)"))
    fig_spreads.update_yaxes(ticksuffix=" bps")
    add_recessions(fig_spreads, recessions)

    # 1Y Rolldown, as a time series - Rolldown(T) = InterpolatedYield(T) - InterpolatedYield(T-1)
    # on EACH date's own curve (see compute_rolldown_series docstring), so this shows how the
    # curve's rolldown profile has itself evolved, not just where it stands today. Skips the 1Y
    # tenor since its T-1 (0Y) sits right at the edge of the curve's interpolation range.
    ROLLDOWN_TENORS = (2, 3, 5, 7, 10, 20, 30)
    SPREAD_ROLLDOWN_LEGS = (
        ("2s5s", {2: -1, 5: 1}), ("2s10s", {2: -1, 10: 1}),
        ("5s30s", {5: -1, 30: 1}), ("10s30s", {10: -1, 30: 1}),
        ("2s5s10s Fly", {2: -1, 5: 2, 10: -1}),  # same weights as the Treasury Spreads Fly
    )
    fig_rolldown_yields = go.Figure()
    fig_rolldown_spreads = go.Figure()
    rolldown_df = pd.DataFrame()
    rolldown_spread_df = pd.DataFrame()
    if not yc.empty:
        rolldown_df = compute_rolldown_series(yc, ROLLDOWN_TENORS)
        for col in rolldown_df.columns:
            fig_rolldown_yields.add_trace(go.Scatter(
                x=rolldown_df.index, y=rolldown_df[col], name=col, mode="lines",
                customdata=_z1y(rolldown_df[col]),
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>{col} Rolldown: %{{y:.1f}} bps<br>Z (1Y): %{{customdata:.2f}}<extra></extra>"))
        fig_rolldown_yields.add_hline(y=0, line_dash="dot", line_color="#555")
        fig_rolldown_yields.update_layout(**base_layout("Outright Yields — 1Y Rolldown (bps)"))
        fig_rolldown_yields.update_yaxes(ticksuffix=" bps")
        add_recessions(fig_rolldown_yields, recessions)

        # Spread rolldown = the spread's own projected 1Y-forward value (on that date's static
        # curve) minus that date's actual spread - i.e. how much rolldown alone is widening or
        # narrowing the spread over time, independent of any actual level/shape change.
        rolldown_spread_df = compute_spread_rolldown_series(yc, SPREAD_ROLLDOWN_LEGS)
        for col in rolldown_spread_df.columns:
            fig_rolldown_spreads.add_trace(go.Scatter(
                x=rolldown_spread_df.index, y=rolldown_spread_df[col], name=col, mode="lines",
                customdata=_z1y(rolldown_spread_df[col]),
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>{col} Rolldown: %{{y:.1f}} bps<br>Z (1Y): %{{customdata:.2f}}<extra></extra>"))
        fig_rolldown_spreads.add_hline(y=0, line_dash="dot", line_color="#555")
        fig_rolldown_spreads.update_layout(**base_layout("Yield Spreads — 1Y Rolldown (bps)"))
        fig_rolldown_spreads.update_yaxes(ticksuffix=" bps")
        add_recessions(fig_rolldown_spreads, recessions)

    # Real yields vs Breakevens
    fig_real = go.Figure()
    for df_r, col, color in [
        (tips_5y, "5Y Real Yield","#26a69a"), (tips_10y,"10Y Real Yield","#42a5f5"),
        (be_5y2,  "5Y Breakeven","#ff9800"),  (be_10y2, "10Y Breakeven","#ef5350"),
    ]:
        if not df_r.empty:
            real_series = df_r.iloc[:, 0]
            fig_real.add_trace(go.Scatter(
                x=df_r.index, y=real_series, name=col, line=dict(color=color),
                customdata=_z1y(real_series),
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>{col}: %{{y:.2f}}%<br>Z (1Y): %{{customdata:.2f}}<extra></extra>"))
    fig_real.add_hline(y=0, line_dash="dot", line_color="#555")
    fig_real.update_layout(**base_layout("Real Yields vs Breakevens"))
    add_recessions(fig_real, recessions)

    # Credit spreads - FRED reports these OAS series in percentage points, not bps.
    # IG and HY now share one axis (both bps, directly comparable); the HY-IG differential
    # gets its own axis since it moves on a much smaller scale than either level.
    fig_credit = go.Figure()
    if not ig_oas.empty:
        ig_series = ig_oas["IG OAS"] * 100
        fig_credit.add_trace(go.Scatter(
            x=ig_oas.index, y=ig_series, name="IG OAS", line=dict(color="#26a69a"), yaxis="y",
            customdata=_z1y(ig_series),
            hovertemplate="%{x|%Y-%m-%d}<br>IG OAS: %{y:.0f} bps<br>Z (1Y): %{customdata:.2f}<extra></extra>"))
    if not hy_oas.empty:
        hy_series = hy_oas["HY OAS"] * 100
        fig_credit.add_trace(go.Scatter(
            x=hy_oas.index, y=hy_series, name="HY OAS", line=dict(color="#ef5350"), yaxis="y",
            customdata=_z1y(hy_series),
            hovertemplate="%{x|%Y-%m-%d}<br>HY OAS: %{y:.0f} bps<br>Z (1Y): %{customdata:.2f}<extra></extra>"))
    credit_diff_df = pd.DataFrame()
    if not ig_oas.empty and not hy_oas.empty:
        credit_diff = ((hy_oas["HY OAS"] - ig_oas["IG OAS"]) * 100).dropna()
        credit_diff_df = pd.DataFrame({"HY-IG Diff (bps)": credit_diff})
        fig_credit.add_trace(go.Scatter(
            x=credit_diff.index, y=credit_diff.values, name="HY − IG Differential",
            line=dict(color="#ff9800", dash="dot"), yaxis="y2",
            customdata=_z1y(credit_diff),
            hovertemplate="%{x|%Y-%m-%d}<br>HY−IG Diff: %{y:.0f} bps<br>Z (1Y): %{customdata:.2f}<extra></extra>"))
    fig_credit.update_layout(**dual_axis_layout("Credit Spreads — IG & HY OAS vs. HY−IG Differential (bps)", "IG & HY OAS (bps)", "HY − IG Differential (bps)"))
    add_recessions(fig_credit, recessions)

    monetary_charts = [
        ("Fed Balance Sheet", fig_fed, pd.concat([fed_total, fed_tres], axis=1)),
        ("M2 Money Supply",   fig_m2,  m2_data),
        ("Policy Rates",      fig_rates, pd.concat([effr, sofr, iorb, rrp, srf], axis=1)),
        ("Yield Curve",       fig_yc,  yc),
        ("Yield Curve Changes", fig_yc_chg, None),
        ("Treasury Spreads",  fig_spreads, spreads),
        ("Outright Yields 1Y Rolldown", fig_rolldown_yields, rolldown_df),
        ("Yield Spreads 1Y Rolldown", fig_rolldown_spreads, rolldown_spread_df),
        ("Real Yields vs Breakevens", fig_real, pd.concat([tips_5y, tips_10y, be_5y2, be_10y2], axis=1)),
        ("Credit Spreads",    fig_credit, pd.concat([ig_oas, hy_oas, credit_diff_df], axis=1)),
    ]
    render_two_col(monetary_charts)

    # ── Fed Funds implied-probability (WIRP/FedWatch-style) ─────────────────────
    st.markdown('<div class="section-header">Fed Funds Implied Probabilities</div>', unsafe_allow_html=True)
    with st.spinner("Loading Fed Funds futures…"):
        # get_fedwatch_probabilities needs the EFFR anchor from FRED; if FRED is throttling the
        # key it raises - show a warning for this section instead of crashing the whole page
        # (which previously stopped every tab after this point from rendering).
        try:
            fedwatch_df, current_effr = get_fedwatch_probabilities(years_ahead=2)
        except Exception as e:
            st.warning(f"Could not load Fed Funds implied probabilities: {e}")
            fedwatch_df, current_effr = pd.DataFrame(), None

    if not fedwatch_df.empty:
        st.markdown(f"**Current EFFR:** {current_effr:.2f}%  |  **Meetings shown:** next {len(fedwatch_df)} (through {fedwatch_df['Meeting'].iloc[-1]})")

        # How the implied path for these same meetings has shifted over time - same clean-month
        # read as get_fedwatch_probabilities (no day-weighted fallback; see get_fedwatch_history's
        # own docstring), but with the FULL daily history per meeting so the "As Of" slider below
        # can scrub through any trading day, not just 4 fixed offsets.
        with st.spinner("Loading historical Fed Funds futures…"):
            fedwatch_hist_df, fedwatch_full_df = get_fedwatch_history(years_ahead=2)
        fedwatch_hist_df = fedwatch_hist_df.round(3)
        fedwatch_full_df = fedwatch_full_df.round(3)

        if fedwatch_full_df.empty:
            st.info("Historical Fed Funds futures data unavailable - showing today's snapshot only.")
            bar_colors = ["#26a69a" if r > current_effr else "#ef5350" if r < current_effr else "#8a94a6"
                          for r in fedwatch_df["Implied Rate"]]
            fig_fedwatch = go.Figure(go.Bar(
                x=fedwatch_df["Meeting"], y=fedwatch_df["Implied Rate"], marker_color=bar_colors,
                text=fedwatch_df["Implied Rate"].round(3), textposition="outside"
            ))
            fig_fedwatch.add_hline(y=current_effr, line_dash="dash", line_color="#e0e0e0",
                                    annotation_text=f"Current EFFR ({current_effr:.2f}%)", annotation_position="top left")
            fig_fedwatch.update_layout(**base_layout("Market-Implied Fed Funds"))
            y_vals = list(fedwatch_df["Implied Rate"]) + [current_effr]
            y_min, y_max = min(y_vals), max(y_vals)
            y_pad = (y_max - y_min) * 0.15 or 0.25
            fig_fedwatch.update_yaxes(ticksuffix="%", title="Implied Rate", range=[y_min - y_pad, y_max + y_pad * 1.6])
            fig_fedwatch.update_xaxes(title="FOMC Meeting Date")
            st.plotly_chart(fig_fedwatch, use_container_width=True, key="chart_fedwatch_fallback")
        else:
            meetings = list(fedwatch_full_df.columns)
            effr_hist = get_effr_history().reindex(fedwatch_full_df.index, method="ffill")

            st.session_state.setdefault("fedwatch_as_of_slider", fedwatch_full_df.index[-1])

            def _sync_fedwatch_from_picker():
                picked = st.session_state.fedwatch_as_of_picker
                idx = fedwatch_full_df.index.get_indexer([pd.Timestamp(picked)], method="nearest")[0]
                st.session_state.fedwatch_as_of_slider = fedwatch_full_df.index[idx]

            col_fw_slider, col_fw_date = st.columns([3, 1])
            with col_fw_slider:
                as_of = st.select_slider(
                    "As of date (For snapshot comparison)", options=list(fedwatch_full_df.index),
                    format_func=lambda d: d.strftime("%b %d, %Y"), key="fedwatch_as_of_slider",
                )
            with col_fw_date:
                st.date_input(
                    "Or pick a date", value=as_of.date(),
                    min_value=fedwatch_full_df.index.min().date(), max_value=fedwatch_full_df.index.max().date(),
                    key="fedwatch_as_of_picker", on_change=_sync_fedwatch_from_picker,
                )
            as_of = st.session_state.fedwatch_as_of_slider
            today_row = fedwatch_full_df.iloc[-1]
            as_of_row = fedwatch_full_df.loc[as_of]
            as_of_effr = float(effr_hist.loc[as_of])
            as_of_label = as_of.strftime("%b %d, %Y")

            # Single slider-driven bar chart: today's bars ghosted behind for reference,
            # colored bars (vs that date's own EFFR) for the selected date.
            fig_fedwatch = go.Figure()
            fig_fedwatch.add_trace(go.Bar(
                x=meetings, y=[today_row[m] for m in meetings], name="Today",
                marker_color="rgba(230,233,240,0.16)", hoverinfo="skip",
            ))
            asof_colors = ["#26a69a" if as_of_row[m] > as_of_effr else "#ef5350" if as_of_row[m] < as_of_effr else "#8a94a6"
                           for m in meetings]
            fig_fedwatch.add_trace(go.Bar(
                x=meetings, y=[as_of_row[m] for m in meetings], name=as_of_label,
                marker_color=asof_colors, text=[round(as_of_row[m], 3) for m in meetings], textposition="outside",
                # Explicit hovertemplate so the tooltip matches the on-bar text label instead of
                # showing Plotly's default full-precision float (e.g. "4.169998%") stacked right
                # next to the rounded "4.17" label.
                hovertemplate="%{x}<br>Implied Rate: %{y:.3f}%<extra></extra>",
            ))
            fig_fedwatch.add_hline(y=as_of_effr, line_dash="dash", line_color="#e0e0e0",
                                    annotation_text=f"EFFR on {as_of.strftime('%b %d')} ({as_of_effr:.2f}%)", annotation_position="top left")
            fig_fedwatch.update_layout(**base_layout(f"Market-Implied Fed Funds — As Of {as_of_label}"))
            fig_fedwatch.update_layout(barmode="overlay")
            # Same zero-avoiding y-range logic as before, widened to cover both Today and the
            # selected date so the ghost bars never clip off the top/bottom.
            y_vals = list(today_row[meetings]) + [as_of_row[m] for m in meetings] + [as_of_effr, current_effr]
            y_min, y_max = min(y_vals), max(y_vals)
            y_pad = (y_max - y_min) * 0.15 or 0.25
            fig_fedwatch.update_yaxes(ticksuffix="%", title="Implied Rate", range=[y_min - y_pad, y_max + y_pad * 1.6])
            fig_fedwatch.update_xaxes(title="FOMC Meeting Date")

            # Snapshots chart: the original Today/1W/1M/3M Ago fixed lines, plus a 5th
            # slider-driven "As Of" line shaded against Today the same way the bar chart
            # shades its selected date against today's ghost bars.
            fig_fedwatch_hist = go.Figure()
            fig_fedwatch_hist.add_trace(go.Scatter(
                x=meetings, y=[today_row[m] for m in meetings], mode="lines+markers", name="Today",
                line=dict(color=SNAPSHOT_COLORS["Today"], width=2),
            ))
            fig_fedwatch_hist.add_trace(go.Scatter(
                x=meetings, y=[as_of_row[m] for m in meetings], mode="lines+markers", name=f"As of {as_of_label}",
                line=dict(color="#ffffff", width=2.2), fill="tonexty", fillcolor="rgba(255,255,255,0.08)",
            ))
            for label in ["1W Ago", "1M Ago", "3M Ago"]:
                if label not in fedwatch_hist_df.columns:
                    continue
                fig_fedwatch_hist.add_trace(go.Scatter(
                    x=fedwatch_hist_df["Meeting"], y=fedwatch_hist_df[label], mode="lines+markers", name=label,
                    line=dict(color=SNAPSHOT_COLORS[label], width=1, dash="dash"),
                ))
            fig_fedwatch_hist.update_layout(**base_layout("Fed Funds Rate — Snapshots"))
            fig_fedwatch_hist.update_xaxes(title="Dates")
            fig_fedwatch_hist.update_yaxes(title="Implied Rate", ticksuffix="%")

            render_two_col([
                (f"Market-Implied Fed Funds Rate — As Of {as_of_label}", fig_fedwatch,
                 pd.DataFrame({"Meeting": meetings, "Today": [today_row[m] for m in meetings],
                               as_of_label: [as_of_row[m] for m in meetings]})),
                ("Market-Implied Fed Funds Rate Snapshots", fig_fedwatch_hist, fedwatch_hist_df),
            ])

            # Full history over calendar time, one line per meeting, with a marker at the
            # slider date - shown beside the probability/hikes-cuts detail table below.
            fig_fedwatch_full = go.Figure()
            meeting_colors = ["#4fc3f7", "#ffa726", "#26a69a", "#ba68c8", "#5c9eff", "#ff8a65", "#9ccc65"]
            for i, m in enumerate(meetings):
                fig_fedwatch_full.add_trace(go.Scatter(
                    x=fedwatch_full_df.index, y=fedwatch_full_df[m], mode="lines", name=m,
                    line=dict(color=meeting_colors[i % len(meeting_colors)], width=1.6),
                ))
            fig_fedwatch_full.add_trace(go.Scatter(
                x=effr_hist.index, y=effr_hist.values, mode="lines", name="EFFR",
                line=dict(color="#e0e0e0", width=1.2, dash="dot"),
            ))
            fig_fedwatch_full.add_vline(x=as_of, line_dash="solid", line_color="#4fc3f7", line_width=1.5)
            fig_fedwatch_full.update_layout(**base_layout("Fed Funds Rate — Full History (marker = slider date)", height=440))
            fig_fedwatch_full.update_xaxes(title="Date")
            fig_fedwatch_full.update_yaxes(title="Implied Rate", ticksuffix="%")

            # Detail table, Bloomberg WIRP-style: implied rate path + cumulative and
            # this-meeting-only move sizes. Always "as of today" (unaffected by the slider),
            # matching the "Today" reference used throughout the rest of this section.
            detail = fedwatch_df[["Meeting", "Implied Rate", "Imp. Rate Delta", "Hikes/Cuts", "This-Meeting Move (bps)"]].copy()
            detail["Implied Rate"] = detail["Implied Rate"].round(3)
            detail["Imp. Rate Delta"] = detail["Imp. Rate Delta"].round(3)
            detail["Hikes/Cuts"] = detail["Hikes/Cuts"].round(2)
            detail["%Hike/Cut (this meeting)"] = (detail["This-Meeting Move (bps)"] / (RATE_STEP * 100) * 100).round(1)
            detail = detail.drop(columns="This-Meeting Move (bps)")
            detail = detail.rename(columns={"Imp. Rate Delta": "Imp. Rate Δ (cum.)", "Hikes/Cuts": "#Hikes/Cuts (cum.)"})

            sep_bundle = get_sep_data()
            fig_dots = (build_dot_plot_fig(sep_bundle, as_of, as_of_row, as_of_effr, as_of_label, meetings)
                        if sep_bundle else None)

            col_dots, col_detail = st.columns(2)
            with col_dots:
                if fig_dots is not None:
                    st.plotly_chart(fig_dots, use_container_width=True, key="chart_fed_dot_plot")
                else:
                    st.info("Fed dot plot (SEP) data unavailable for the selected date.")
            with col_detail:
                st.markdown("**Probabilities / Hikes-Cuts Detail**")
                st.dataframe(detail, use_container_width=True, hide_index=True, height=440)
            st.caption("A.R.M. (step size): 25bps. \"#Hikes/Cuts (cum.)\" and \"Imp. Rate Δ (cum.)\" are relative to today's "
                       "EFFR; \"%Hike/Cut (this meeting)\" is the incremental move priced in at that specific meeting only "
                       "(chained off the previous meeting's implied rate) - the same simplified 2-outcome-per-meeting view "
                       "as the chart above, not CME's full joint multi-meeting solve.")
            csv_download(detail, "fedwatch_probabilities")

            # Full history gets its own full-width row below the dot plot / probability table.
            st.plotly_chart(fig_fedwatch_full, use_container_width=True, key="chart_fedwatch_full")
    else:
        st.info("No FOMC meetings in the selected window, or Fed Funds futures data unavailable.")

    # ── Treasury issuance, maturity wall, outstanding & bid-to-cover ───────────
    st.markdown('<div class="section-header">Treasury Issuance & Supply</div>', unsafe_allow_html=True)

    days_ahead = st.select_slider("Forward-looking window (days)", options=[7, 30, 60, 90, 120], value=7, key="treasury_days_ahead")

    with st.spinner("Loading Treasury auction data…"):
        auctions = load_auctions_data()

    upcoming, issuance_summary = get_upcoming_issuances(auctions, days_ahead)
    if upcoming.empty:
        st.caption(f"No auctions with an issue date in the next {days_ahead} days have been posted yet - Treasury's "
                   f"auction dataset currently runs to {auctions['issue_date'].max():%d %b %Y}. Widen the window or check back later.")
    elif upcoming["offering_amt_bil"].isna().any():
        st.caption("Upcoming auctions marked TBA are on Treasury's tentative calendar but their size isn't announced "
                   "yet (sizes come out a few days before each auction), so they're excluded from the issuance totals. "
                   "Recent and upcoming auctions are filled from TreasuryDirect when Treasury's FiscalData feed lags.")
    maturing, maturity_summary = get_maturing_treasuries(auctions, days_ahead)
    outstanding_mat, outstanding_maturity_summary = get_outstanding_by_remaining_maturity(auctions)

    combined = pd.merge(issuance_summary, maturity_summary, on="security_term_week_year", how="outer").fillna(0)
    combined = _sort_by_tenor(combined, "security_term_week_year")
    combined["Net New Supply (Billion $)"] = combined["Total Issuance (Billion $)"] - combined["Total Maturing (Billion $)"]
    total_issuance, total_maturing = combined["Total Issuance (Billion $)"].sum(), combined["Total Maturing (Billion $)"].sum()

    # Upcoming issuances table
    fig_upcoming = go.Figure(go.Table(
        columnwidth=[100, 100, 60, 70, 90, 90],
        header=dict(values=["Auction Date", "Issue Date", "Type", "Term", "CUSIP", "Offering ($B)"],
                    fill_color=PLOT_BG, font=dict(color="white", size=12), align="center", height=28),
        cells=dict(values=[upcoming["auction_date"].dt.strftime("%Y-%m-%d"), upcoming["issue_date"].dt.strftime("%Y-%m-%d"),
                            upcoming["security_type"], upcoming["auction_term"], upcoming["cusip"],
                            upcoming["offering_amt_bil"].map(lambda v: "TBA" if pd.isna(v) else f"{v:,.2f}")],
                   fill_color=PAPER_BG, font=dict(color="#e0e0e0", size=11), align="center")
    ))
    fig_upcoming.update_layout(**base_layout(f"Upcoming Issuances — Next {days_ahead}d (${total_issuance:,.1f}B)", height=420))

    # Maturing treasuries table
    fig_maturing = go.Figure(go.Table(
        columnwidth=[110, 60, 70, 90, 90],
        header=dict(values=["Maturity Date", "Type", "Term", "CUSIP", "Maturing ($B)"],
                    fill_color=PLOT_BG, font=dict(color="white", size=12), align="center", height=28),
        cells=dict(values=[maturing["maturity_date"].dt.strftime("%Y-%m-%d"), maturing["security_type"],
                            maturing["security_term_week_year"], maturing["cusip"], maturing["maturing_amt_bil"].round(2)],
                   fill_color=PAPER_BG, font=dict(color="#e0e0e0", size=11), align="center")
    ))
    fig_maturing.update_layout(**base_layout(f"Maturing Treasuries — Next {days_ahead}d (${total_maturing:,.1f}B)", height=420))

    # Issuance vs. maturities by term
    fig_supply_bar = go.Figure()
    fig_supply_bar.add_trace(go.Bar(x=combined["security_term_week_year"], y=combined["Total Issuance (Billion $)"],
                                     name="Issuance", marker_color="#26a69a"))
    fig_supply_bar.add_trace(go.Bar(x=combined["security_term_week_year"], y=-combined["Total Maturing (Billion $)"],
                                     name="Maturing", marker_color="#ef5350"))
    fig_supply_bar.add_trace(go.Scatter(x=combined["security_term_week_year"], y=combined["Net New Supply (Billion $)"],
                                         name="Net New Supply", mode="lines+markers", line=dict(color="#90a4d4", width=2)))
    fig_supply_bar.update_layout(**base_layout(
        f"Issuance vs. Maturities by Term (Net: ${total_issuance - total_maturing:,.1f}B)"))
    fig_supply_bar.update_layout(barmode="relative")

    # Outstanding by remaining maturity (nearest-tenor ladder), with the yield curve overlaid
    # on a secondary axis so current supply can be read against where the curve sits at each
    # tenor. Reindexed to the full ladder (zero-filled) so the bars and the (interpolated)
    # yield-curve points always line up 1:1 on the shared x-axis, even if a bucket is empty.
    ladder_labels = list(MATURITY_LADDER.keys())
    outstanding_maturity_summary = (
        outstanding_maturity_summary.set_index("maturity_bucket")
        .reindex(ladder_labels, fill_value=0)
        .rename_axis("maturity_bucket").reset_index()
    )
    total_outstanding_maturity = outstanding_maturity_summary["Outstanding (Billion $)"].sum()

    fig_outstanding_maturity = go.Figure()
    fig_outstanding_maturity.add_trace(go.Bar(
        x=outstanding_maturity_summary["maturity_bucket"], y=outstanding_maturity_summary["Outstanding (Billion $)"],
        marker_color="#42a5f5", text=outstanding_maturity_summary["Outstanding (Billion $)"].round(0),
        textposition="outside", name="Outstanding (Billion $)", yaxis="y",
    ))
    if not yc.empty:
        target_years = list(MATURITY_LADDER.values())
        for label, offset in snap_labels.items():
            idx = max(0, len(yc) - 1 + offset)
            interp_yields = _interp_yield_curve(yc.iloc[idx], target_years)
            fig_outstanding_maturity.add_trace(go.Scatter(
                x=ladder_labels, y=interp_yields, mode="lines+markers", name=f"Yield: {label}",
                yaxis="y2", line=dict(color=snap_colors[label], width=2 if label == "Latest" else 1,
                                       dash="solid" if label == "Latest" else "dash"),
                marker=dict(size=4),
            ))
    fig_outstanding_maturity.update_layout(**dual_axis_layout(
        f"Outstanding Treasuries by Remaining Maturity (${total_outstanding_maturity:,.0f}B)",
        "Outstanding (Billion $)", "Yield (%)"))
    fig_outstanding_maturity.update_layout(yaxis2=dict(ticksuffix="%"))

    # Bid-to-cover trend - reuses the global date range instead of its own lookback control.
    # If END isn't today (user is looking at a past window), START may be an arbitrary date
    # rather than a meaningful lookback, so fall back to a default 5-year window before END.
    bc_type = st.selectbox("Bid-to-cover: security type", sorted(auctions["security_type"].dropna().unique()),
                            index=sorted(auctions["security_type"].dropna().unique()).index("Note")
                            if "Note" in auctions["security_type"].values else 0, key="bc_type")

    end_ts = pd.Timestamp(END)
    if end_ts.normalize() == pd.Timestamp.today().normalize():
        bc_cutoff = pd.Timestamp(START)
    else:
        bc_cutoff = end_ts - pd.DateOffset(years=5)

    bc_hist = auctions[(auctions["security_type"] == bc_type) & auctions["bid_to_cover_ratio"].notna() &
                        (auctions["auction_date"] >= bc_cutoff) & (auctions["auction_date"] <= end_ts)].sort_values("auction_date")
    fig_btc = go.Figure()
    for term in sorted(bc_hist["security_term_week_year"].dropna().unique(), key=lambda t: _parse_tenor(t)):
        term_df = bc_hist[bc_hist["security_term_week_year"] == term]
        fig_btc.add_trace(go.Scatter(x=term_df["auction_date"], y=term_df["bid_to_cover_ratio"],
                                      mode="lines+markers", name=term, marker=dict(size=4)))
    fig_btc.update_layout(**base_layout(f"Bid-to-Cover Ratio — {bc_type}s"))
    add_recessions(fig_btc, recessions)

    # Issuance by tenor over time - quarterly stacked area, selected date range. Answers "how
    # has the magnitude (and mix) of issuance across tenors changed over time" directly: total
    # stack height is total quarterly issuance, band thickness is that tenor's share.
    issuance_over_time = get_issuance_by_tenor_over_time(auctions, START, END)
    fig_issuance_time = go.Figure()
    TENOR_PALETTE = ["#42a5f5", "#29b6f6", "#26c6da", "#26a69a", "#66bb6a", "#9ccc65",
                      "#d4e157", "#ffee58", "#ffca28", "#ffa726", "#ff7043", "#ef5350",
                      "#ec407a", "#ab47bc", "#7e57c2", "#5c6bc0"]
    if not issuance_over_time.empty:
        # The latest quarter is usually still in progress, so its stack is a quarter-to-date total that
        # can look like a collapse (e.g. one day into Q4) - label it QTD in the hover and shade it.
        _cur_q = pd.Timestamp.today().to_period("Q").start_time
        _qtd = issuance_over_time.index[-1] == _cur_q
        _qlabels = [f"{d.year} Q{(d.month - 1) // 3 + 1}" + (" (QTD)" if _qtd and d == _cur_q else "")
                    for d in issuance_over_time.index]
        for i, tenor in enumerate(issuance_over_time.columns):
            fig_issuance_time.add_trace(go.Scatter(
                x=issuance_over_time.index, y=issuance_over_time[tenor], name=tenor,
                mode="lines", stackgroup="one", line=dict(width=0.5, color=TENOR_PALETTE[i % len(TENOR_PALETTE)]),
                customdata=_qlabels, hovertemplate=f"%{{customdata}}<br>{tenor}: $%{{y:,.1f}}B<extra></extra>",
            ))
        if _qtd and len(issuance_over_time) > 1:
            fig_issuance_time.add_vrect(x0=issuance_over_time.index[-2], x1=_cur_q, fillcolor="rgba(255,255,255,0.06)",
                                        line_width=0, annotation_text="QTD", annotation_position="top right",
                                        annotation_font=dict(size=11, color="#ffd54f"))
    fig_issuance_time.update_layout(**base_layout("Issuance by Tenor Over Time (Quarterly, Billion $)"))
    fig_issuance_time.update_yaxes(title="Issuance (Billion $)")
    add_recessions(fig_issuance_time, recessions)

    treasury_charts = [
        ("Upcoming Issuances", fig_upcoming, upcoming),
        ("Maturing Treasuries", fig_maturing, maturing),
        ("Issuance vs Maturity", fig_supply_bar, combined),
        ("Outstanding by Remaining Maturity", fig_outstanding_maturity, outstanding_maturity_summary),
        ("Bid-to-Cover Trend", fig_btc, bc_hist[["auction_date", "security_term_week_year", "bid_to_cover_ratio"]]),
        ("Issuance by Tenor Over Time", fig_issuance_time, issuance_over_time.reset_index()),
    ]
    render_two_col(treasury_charts)

    # Net issuance vs EFFR − SOFR. Net = accepted amounts settling that day (issue_date) minus accepted
    # amounts maturing that day (maturity_date), every marketable security in the auctions data (bills,
    # notes, bonds, TIPS, FRNs; since 1990, so every still-outstanding maturity is captured). Capped at
    # today - already-auctioned settlements a few days out would otherwise show with no maturities.
    st.markdown("**Net Issuance vs EFFR − SOFR**")
    ni_gran = st.radio("Granularity", ["Daily", "Weekly", "Monthly"], index=1, horizontal=True, key="ni_gran")
    _ni_gross = auctions.groupby("issue_date")["total_accepted"].sum() / 1e9
    _ni_mat = auctions.groupby("maturity_date")["total_accepted"].sum() / 1e9
    ni_df = pd.DataFrame({"Gross": _ni_gross, "Maturing": _ni_mat}).fillna(0)
    ni_df["Net"] = ni_df["Gross"] - ni_df["Maturing"]
    ni_end = min(pd.Timestamp(END), pd.Timestamp.today().normalize())
    ni_df = ni_df[(ni_df.index >= pd.Timestamp(START)) & (ni_df.index <= ni_end)].sort_index()
    try:
        _effr, _sofr = _fred_full("EFFR").dropna(), _fred_full("SOFR").dropna()
        effr_sofr = ((_effr - _sofr) * 100).dropna()
    except Exception as e:
        st.warning(f"Could not load EFFR / SOFR: {e}")
        effr_sofr = pd.Series(dtype=float)
    effr_sofr = effr_sofr[(effr_sofr.index >= pd.Timestamp(START)) & (effr_sofr.index <= ni_end)]
    _rule = {"Daily": None, "Weekly": "W-FRI", "Monthly": "MS"}[ni_gran]
    ni_bars = ni_df.resample(_rule).sum() if _rule else ni_df
    ni_line = effr_sofr.resample(_rule).mean() if _rule else effr_sofr
    ni_bars, ni_line = ni_bars.round(1), ni_line.round(2)
    _xfmt = "%b %Y" if ni_gran == "Monthly" else ("w/e %d %b %Y" if ni_gran == "Weekly" else "%d %b %Y")
    fig_ni = go.Figure()
    fig_ni.add_trace(go.Bar(
        x=ni_bars.index, y=ni_bars["Net"], name="Net issuance ($bn)",
        marker_color=["#26a69a" if v >= 0 else "#ef5350" for v in ni_bars["Net"]],
        customdata=np.column_stack([ni_bars["Gross"], ni_bars["Maturing"]]),
        hovertemplate=f"%{{x|{_xfmt}}}<br>Net: $%{{y:,.1~f}}bn<br>Gross: $%{{customdata[0]:,.1~f}}bn · "
                      f"Maturing: $%{{customdata[1]:,.1~f}}bn<extra></extra>"))
    fig_ni.add_trace(go.Scatter(
        x=ni_line.index, y=ni_line.values, yaxis="y2", mode="lines" if ni_gran == "Daily" else "lines+markers",
        name="EFFR − SOFR (bp)" if ni_gran == "Daily" else f"EFFR − SOFR (bp, {ni_gran.lower()} avg)",
        line=dict(color="#ffd54f", width=1.6),
        # "~" drops trailing zeros: -3 not -3.00, -2.67 stays -2.67
        hovertemplate=f"%{{x|{_xfmt}}}<br>EFFR − SOFR: %{{y:+.2~f}} bp<extra></extra>"))
    fig_ni.add_hline(y=0, line_color="#555")
    fig_ni.update_layout(**dual_axis_layout(f"Net Treasury Issuance ({ni_gran.lower()}, $bn) vs EFFR − SOFR (bp)",
                                            "Net issuance ($bn)", "EFFR − SOFR (bp)"))
    fig_ni.update_layout(bargap=0 if ni_gran == "Daily" else 0.15,
                         yaxis=dict(tickformat=",~f"), yaxis2=dict(tickformat="~f"))
    add_recessions(fig_ni, recessions)
    st.plotly_chart(fig_ni, use_container_width=True, key="chart_net_issuance")
    if not ni_df.empty and not effr_sofr.empty:
        _big = ni_df["Net"] >= ni_df["Net"].quantile(0.9)
        _e_big = effr_sofr.reindex(ni_df.index[_big]).mean()
        _e_rest = effr_sofr.reindex(ni_df.index[~_big]).mean()
        st.caption(f"In the selected range: net issuance ${ni_df['Net'].sum():,.0f}bn. Avg EFFR − SOFR on the heaviest 10% "
                   f"of settlement days {_e_big:+.1f}bp vs {_e_rest:+.1f}bp on all other days. Weekly/monthly bars sum net "
                   "issuance; the line is the period-average EFFR − SOFR. Excludes buybacks and TIPS inflation accretion.")
    csv_download(pd.concat([ni_bars, ni_line.rename("EFFR-SOFR (bp)")], axis=1), "net_issuance_vs_effr_sofr")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — Inflation & Consumer
# ════════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.header("Inflation & Consumer")
    with st.spinner("Loading inflation data…"):
        cpi      = mom_yoy(fetch("CPIAUCSL", "CPI", START, END), "CPI")
        core_cpi = mom_yoy(fetch("CPILFESL", "Core CPI", START, END), "Core CPI")
        pce      = mom_yoy(fetch("PCEPI", "PCE", START, END), "PCE")
        core_pce = mom_yoy(fetch("PCEPILFE", "Core PCE", START, END), "Core PCE")
        ppi      = mom_yoy(fetch("PPIACO", "PPI", START, END), "PPI")
        rsa      = mom_yoy(fetch("RSAFS", "Retail Sales", START, END), "Retail Sales")
        exp_pi   = mom_yoy(fetch("IQ", "Export Price Index", START, END), "Export Price Index")
        imp_pi   = mom_yoy(fetch("IR", "Import Price Index", START, END), "Import Price Index")
        be_5y    = fetch("T5YIE",  "5Y Breakeven", START, END)
        be_10y   = fetch("T10YIE", "10Y Breakeven", START, END)
        umich    = fetch("UMCSENT", "UMich Sentiment", START, END)
        inf_exp1 = fetch("MICH", "1Y Inf Expectation", START, END)
        inf_exp5 = fetch("EXPINF5YR", "5Y Inf Expectation", START, END)

        # CPI components - the standard BLS major expenditure groups (SA), each verified
        # live against FRED. Not exhaustive (BLS publishes finer subcomponents too), but this
        # is the standard "CPI component breakdown" level of granularity.
        CPI_COMPONENTS = [
            ("Food",                       "CPIUFDSL"),
            ("Energy",                     "CPIENGSL"),
            ("Shelter",                    "CUSR0000SAH1"),
            ("Apparel",                    "CPIAPPSL"),
            ("Transportation",             "CPITRNSL"),
            ("Medical Care",               "CPIMEDSL"),
            ("Recreation",                 "CPIRECSL"),
            ("Education & Communication",  "CPIEDUSL"),
            ("Other Goods & Services",     "CPIOGSSL"),
        ]
        cpi_raw = fetch_many([(sid, label, START, END) for label, sid in CPI_COMPONENTS])
        cpi_components = {label: mom_yoy(cpi_raw[label], label) for label, sid in CPI_COMPONENTS}

        # PCE components - a genuinely non-overlapping partition of PCE (BEA NIPA Table 2.4.5,
        # "Personal Consumption Expenditures by Type of Product" - verified live via FRED's
        # release/tables API, not guessed). The previous 7-category set mixed a clean
        # Goods/Durable/Nondurable/Services split with cross-cutting memo categories (Food,
        # Energy, Services-Excl-Energy&Housing) that overlapped both the clean split and each
        # other, so weights never summed to 100% and nothing here was meant to be added up -
        # confusing without a caption explaining it. This 16-category set IS BEA's actual leaf
        # level of the Goods/Services tree, so every dollar of PCE falls into exactly one row.
        # Only available quarterly at BEA/FRED (confirmed - no monthly series at this
        # granularity exists), so this section runs at quarterly cadence unlike the rest of
        # the Prices tab.
        PCE_COMPONENTS = [
            ("Motor Vehicles & Parts",             "DMOT"),
            ("Furnishings & Durable HH Equipment",  "DFDH"),
            ("Recreational Goods & Vehicles",       "DREQ"),
            ("Other Durable Goods",                 "DODG"),
            ("Food & Beverages (Off-Premises)",     "DFXA"),
            ("Clothing & Footwear",                 "DCLO"),
            ("Gasoline & Other Energy Goods",       "DGOE"),
            ("Other Nondurable Goods",              "DONG"),
            ("Housing & Utilities",                 "DHUT"),
            ("Health Care",                         "DHLC"),
            ("Transportation Services",             "DTRS"),
            ("Recreation Services",                 "DRCA"),
            ("Food Services & Accommodations",      "DFSA"),
            ("Financial Services & Insurance",       "DIFS"),
            ("Other Services",                      "DOTS"),
            ("Nonprofit Institutions (NPISH)",      "DNPI"),
        ]

        def qoq_yoy(df: pd.DataFrame, col: str) -> pd.DataFrame:
            if df.empty or col not in df.columns:
                return pd.DataFrame(columns=[f"{col} QoQ %", f"{col} YoY %"])
            out = pd.DataFrame(index=df.index)
            out[f"{col} QoQ %"] = (df[col].pct_change() * 100).round(3)
            out[f"{col} YoY %"] = (df[col].pct_change(4) * 100).round(3)
            return out

        pce_raw_qoq = fetch_many([(f"{root}RG3Q086SBEA", label, START, END) for label, root in PCE_COMPONENTS])
        pce_components = {label: qoq_yoy(pce_raw_qoq[label], label) for label, root in PCE_COMPONENTS}

        # Weights - nominal-dollar expenditure shares. Since these 16 categories are a complete
        # partition by construction, the total is just their own sum - no separate "PCE Total"
        # series needed, and weights always sum to exactly 100%.
        pce_raw_wt = fetch_many([(f"{root}RC1Q027SBEA", f"{label} $", START, END) for label, root in PCE_COMPONENTS])
        pce_levels = {}
        for label, root in PCE_COMPONENTS:
            df_w = pce_raw_wt[f"{label} $"]
            if not df_w.empty:
                pce_levels[label] = df_w[f"{label} $"].dropna().iloc[-1]
        pce_total = sum(pce_levels.values())
        pce_weights = {label: val / pce_total * 100 for label, val in pce_levels.items()} if pce_total else {}

        # Monthly "parent" categories - Durable Goods, Nondurable Goods, and Services DO update
        # monthly (mom_yoy(), same cadence as the rest of the tab), unlike the 16 quarterly-only
        # children above. Shown as header rows with their matching children nested underneath,
        # so the chart gets a fresh top-level number every month even though the granular detail
        # only refreshes once a quarter.
        PCE_PARENTS = [
            ("Durable Goods",    "DDURRG3M086SBEA", "PCEDG"),
            ("Nondurable Goods", "DNDGRG3M086SBEA", "PCEND"),
            ("Services",         "DSERRG3M086SBEA", "PCES"),
        ]
        PCE_PARENT_CHILDREN = {
            "Durable Goods": ["Motor Vehicles & Parts", "Furnishings & Durable HH Equipment",
                              "Recreational Goods & Vehicles", "Other Durable Goods"],
            "Nondurable Goods": ["Food & Beverages (Off-Premises)", "Clothing & Footwear",
                                 "Gasoline & Other Energy Goods", "Other Nondurable Goods"],
            "Services": ["Housing & Utilities", "Health Care", "Transportation Services",
                         "Recreation Services", "Food Services & Accommodations",
                         "Financial Services & Insurance", "Other Services",
                         "Nonprofit Institutions (NPISH)"],
        }
        pce_parent_data = {label: mom_yoy(fetch(pid, label, START, END), label) for label, pid, _ in PCE_PARENTS}
        pce_total_monthly_df = fetch("PCE", "PCE Total (Monthly)", START, END)
        pce_parent_weights = {}
        if not pce_total_monthly_df.empty:
            pce_total_monthly = pce_total_monthly_df["PCE Total (Monthly)"].dropna().iloc[-1]
            for label, _, wid in PCE_PARENTS:
                df_pw = fetch(wid, f"{label} $ (Monthly)", START, END)
                if not df_pw.empty:
                    pce_parent_weights[label] = df_pw[f"{label} $ (Monthly)"].dropna().iloc[-1] / pce_total_monthly * 100

    # CPI vs Core CPI
    fig_cpi = go.Figure()
    for col, color in [("CPI YoY %","#ef5350"),("Core CPI YoY %","#ff9800"),
                       ("CPI MoM %","#ef535055"),("Core CPI MoM %","#ff980055")]:
        src = pd.concat([cpi, core_cpi], axis=1)
        if col not in src.columns: continue
        ax = "y2" if "MoM" in col else "y"
        fig_cpi.add_trace(go.Scatter(x=src.index, y=src[col], name=col, mode="lines",
                                     yaxis=ax, line=dict(width=1.5 if "YoY" in col else 1, dash="solid" if "YoY" in col else "dot")))
        if col == "CPI YoY %":
            add_rolling_mean_trace(fig_cpi, src[col], 6, "CPI YoY 6M MA", "#8a94a6")
        elif col == "Core CPI YoY %":
            add_rolling_mean_trace(fig_cpi, src[col], 6, "Core CPI YoY 6M MA", "#4fc3f7")
    # Truflation (daily) on the YoY axis + where the next CPI print is heading
    cpi_nowcast = None
    try:
        truf = truflation_headline()
        tc = truf[(truf.index >= pd.Timestamp(START)) & (truf.index <= pd.Timestamp(END))]
        fig_cpi.add_trace(go.Scatter(x=tc.index, y=tc.values, name="Truflation YoY % (daily)", mode="lines", yaxis="y",
                                     line=dict(color="#42a5f5", width=1.2),
                                     customdata=pd.Series(_z1y(truf), index=truf.index).reindex(tc.index).values,
                                     hovertemplate="%{x|%Y-%m-%d}<br>Truflation: %{y:.2f}%<br>Z (1Y): %{customdata:.2f}<extra></extra>"))
        cpi_nowcast = truflation_cpi_nowcast(truf, _fred_full("CPIAUCSL"))
        if truf.attrs.get("stale_note"):
            st.caption(truf.attrs["stale_note"])
    except Exception as e:
        st.caption(f"Truflation unavailable right now ({e}).")
    # Cleveland Fed nowcast for the next unreleased CPI month (MoM on the right axis)
    cle_nowcast = None
    try:
        cle = cleveland_inflation_nowcast()
        cpi_lvl = _fred_full("CPIAUCSL").dropna()
        core_lvl = _fred_full("CPILFESL").dropna()
        nxt_m = cpi_lvl.index[-1] + pd.DateOffset(months=1)
        cm = cle["months"].get(nxt_m, {})
        if "CPI Inflation" in cm:
            def _implied_yoy(lvl, mom):
                base_m = nxt_m - pd.DateOffset(months=12)
                base = lvl.get(base_m, np.nan)
                if pd.isna(base):   # missing month (Oct-2025, shutdown): geometric mean of its neighbours
                    base = np.sqrt(lvl.get(base_m - pd.DateOffset(months=1), np.nan) * lvl.get(base_m + pd.DateOffset(months=1), np.nan))
                return (lvl.iloc[-1] * (1 + mom / 100) / base - 1) * 100
            cle_nowcast = {"month": nxt_m, "asof": cle["asof"], "mom": cm["CPI Inflation"], "core_mom": cm.get("Core CPI Inflation"),
                           "yoy": _implied_yoy(cpi_lvl, cm["CPI Inflation"]),
                           "core_yoy": _implied_yoy(core_lvl, cm["Core CPI Inflation"]) if "Core CPI Inflation" in cm else None,
                           "last_mom": (cpi_lvl.iloc[-1] / cpi_lvl.iloc[-2] - 1) * 100,
                           "last_core_mom": (core_lvl.iloc[-1] / core_lvl.iloc[-2] - 1) * 100}
            fig_cpi.add_trace(go.Scatter(
                x=[nxt_m, nxt_m], y=[cle_nowcast["mom"], cle_nowcast["core_mom"]], yaxis="y2", mode="markers",
                name=f"{nxt_m:%b} MoM nowcast (Cleveland Fed)", marker=dict(color=["#ef5350", "#ff9800"], size=11, symbol="star",
                                                                          line=dict(color="white", width=1)),
                customdata=["CPI", "Core CPI"],
                hovertemplate=f"{nxt_m:%b %Y} %{{customdata}} MoM nowcast (Cleveland Fed): %{{y:+.2f}}%<extra></extra>"))
    except Exception as e:
        st.caption(f"Cleveland Fed nowcast unavailable right now ({e}).")
    nowcast_lines = []
    if cle_nowcast:
        cn = cle_nowcast
        nowcast_lines.append(f"<b>{cn['month']:%b} CPI MoM nowcast</b> (Cleveland Fed, {cn['asof']:%d %b}): "
                             f"headline {cn['mom']:+.2f}% · core {cn['core_mom']:+.2f}%"
                             f"<br><span style='font-size:10px'>implied YoY {cn['yoy']:.2f}% · core {cn['core_yoy']:.2f}% · "
                             f"last print MoM {cn['last_mom']:+.2f}% / core {cn['last_core_mom']:+.2f}%</span>")
    if cpi_nowcast:
        nc = cpi_nowcast
        fig_cpi.add_trace(go.Scatter(
            x=[nc["month"]], y=[nc["yoy"]], name=f"{nc['month']:%b} CPI nowcast", mode="markers", yaxis="y",
            marker=dict(color="#ffd54f", size=12, symbol="diamond"),
            error_y=dict(type="constant", value=nc["band"], color="#ffd54f"),
            hovertemplate=(f"{nc['month']:%b %Y} CPI nowcast<br>YoY %{{y:.2f}}% ± {nc['band']:.2f}<br>"
                           f"MoM {nc['mom']:+.2f}%<extra></extra>")))
        nowcast_lines.append(f"<b>{nc['month']:%b} CPI nowcast (Truflation)</b>: YoY {nc['yoy']:.2f}% ± {nc['band']:.2f}"
                             f" · MoM {nc['mom']:+.2f}%<br><span style='font-size:10px'>{nc['days']} daily prints so far · "
                             f"out-of-sample RMSE {nc['rmse']:.2f}pp</span>")
    if nowcast_lines:
        fig_cpi.add_annotation(
            xref="paper", yref="paper", x=0.01, y=0.99, xanchor="left", yanchor="top", showarrow=False, align="left",
            bgcolor="rgba(22,27,38,0.85)", bordercolor="#ffd54f", borderwidth=1, font=dict(size=11, color="#e0e0e0"),
            text="<br>".join(nowcast_lines))
    fig_cpi.update_layout(**dual_axis_layout("CPI vs Core CPI (+ Truflation)", "YoY %", "MoM %"))
    add_recessions(fig_cpi, recessions)

    # PCE vs Core PCE
    fig_pce = go.Figure()
    for col, color in [("PCE YoY %","#26a69a"),("Core PCE YoY %","#80cbc4"),
                       ("PCE MoM %","#26a69a55"),("Core PCE MoM %","#80cbc455")]:
        src = pd.concat([pce, core_pce], axis=1)
        if col not in src.columns: continue
        ax = "y2" if "MoM" in col else "y"
        fig_pce.add_trace(go.Scatter(x=src.index, y=src[col], name=col, mode="lines",
                                     yaxis=ax, line=dict(width=1.5 if "YoY" in col else 1, dash="solid" if "YoY" in col else "dot")))
        if col == "PCE YoY %":
            add_rolling_mean_trace(fig_pce, src[col], 6, "PCE YoY 6M MA", "#8a94a6")
        elif col == "Core PCE YoY %":
            add_rolling_mean_trace(fig_pce, src[col], 6, "Core PCE YoY 6M MA", "#4fc3f7")
    fig_pce.update_layout(**dual_axis_layout("PCE vs Core PCE (Fed's Preferred)", "YoY %", "MoM %"))
    add_recessions(fig_pce, recessions)

    # PPI
    fig_ppi = go.Figure()
    for col in ppi.columns:
        ax = "y2" if "MoM" in col else "y"
        fig_ppi.add_trace(go.Scatter(x=ppi.index, y=ppi[col], name=col, mode="lines", yaxis=ax))
    fig_ppi.update_layout(**dual_axis_layout("PPI (MoM & YoY)", "YoY %", "MoM %"))
    add_recessions(fig_ppi, recessions)

    # Retail Sales
    fig_rsa = go.Figure()
    for col in rsa.columns:
        ax = "y2" if "MoM" in col else "y"
        fig_rsa.add_trace(go.Scatter(x=rsa.index, y=rsa[col], name=col, mode="lines", yaxis=ax))
    fig_rsa.update_layout(**dual_axis_layout("Retail Sales (MoM & YoY)", "YoY %", "MoM %"))
    add_recessions(fig_rsa, recessions)

    # Breakeven inflation
    fig_be = go.Figure()
    if not be_5y.empty:
        fig_be.add_trace(go.Scatter(x=be_5y.index, y=be_5y["5Y Breakeven"], name="5Y Breakeven", line=dict(color="#26a69a")))
    if not be_10y.empty:
        fig_be.add_trace(go.Scatter(x=be_10y.index, y=be_10y["10Y Breakeven"], name="10Y Breakeven", line=dict(color="#ff9800")))
    fig_be.update_layout(**base_layout("Inflation Expectations (TIPS Breakevens)"))
    add_recessions(fig_be, recessions)

    # UMich Sentiment + Inflation Expectations
    fig_umich = make_subplots(rows=2, cols=1, shared_xaxes=True,
                              subplot_titles=("Consumer Sentiment", "Inflation Expectations"),
                              vertical_spacing=0.1)
    if not umich.empty:
        fig_umich.add_trace(go.Scatter(x=umich.index, y=umich["UMich Sentiment"],
                                       name="UMich Sentiment", line=dict(color="#90a4d4")), row=1, col=1)
    if not inf_exp1.empty:
        fig_umich.add_trace(go.Scatter(x=inf_exp1.index, y=inf_exp1["1Y Inf Expectation"],
                                       name="1Y Inf Exp", line=dict(color="#ef5350")), row=2, col=1)
    if not inf_exp5.empty:
        fig_umich.add_trace(go.Scatter(x=inf_exp5.index, y=inf_exp5["5Y Inf Expectation"],
                                       name="5Y Inf Exp", line=dict(color="#ff9800")), row=2, col=1)
    fig_umich.update_layout(template=TEMPLATE, paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
                            height=500, margin=dict(l=10,r=10,t=45,b=30),
                            legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"))
    fig_umich.update_xaxes(gridcolor=GRID_COLOR)
    fig_umich.update_yaxes(gridcolor=GRID_COLOR)
    add_recessions(fig_umich, recessions, rows=[1,1,2,2], cols=[1,1,1,1])

    # Export/Import Prices
    fig_pi = go.Figure()
    for col in pd.concat([exp_pi, imp_pi], axis=1).columns:
        src = pd.concat([exp_pi, imp_pi], axis=1)
        ax  = "y2" if "MoM" in col else "y"
        fig_pi.add_trace(go.Scatter(x=src.index, y=src[col], name=col, mode="lines", yaxis=ax))
    fig_pi.update_layout(**dual_axis_layout("Export & Import Price Indices", "YoY %", "MoM %"))
    add_recessions(fig_pi, recessions)

    # CPI components - YoY % history (all 9 groups) + latest MoM/YoY snapshot
    fig_cpi_comp_hist = go.Figure()
    for label, _ in CPI_COMPONENTS:
        df_c = cpi_components[label]
        col = f"{label} YoY %"
        if not df_c.empty and col in df_c.columns:
            fig_cpi_comp_hist.add_trace(go.Scatter(x=df_c.index, y=df_c[col], name=label, mode="lines"))
    fig_cpi_comp_hist.update_layout(**base_layout("CPI Components — YoY %"))
    fig_cpi_comp_hist.update_yaxes(ticksuffix="%")
    add_recessions(fig_cpi_comp_hist, recessions)

    comp_rows = []
    for label, _ in CPI_COMPONENTS:
        df_c = cpi_components[label]
        mom_col, yoy_col = f"{label} MoM %", f"{label} YoY %"
        if df_c.empty or mom_col not in df_c.columns:
            continue
        mom_s, yoy_s = df_c[mom_col].dropna(), df_c[yoy_col].dropna()
        if mom_s.empty or yoy_s.empty:
            continue
        comp_rows.append({"Component": label, "MoM %": mom_s.iloc[-1], "YoY %": yoy_s.iloc[-1], "As Of": df_c.index[-1]})
    comp_df = pd.DataFrame(comp_rows).sort_values("YoY %", ascending=True)
    comp_latest_date = comp_df["As Of"].max().strftime("%b %Y") if not comp_df.empty else ""
    comp_df = comp_df.drop(columns="As Of")

    fig_cpi_comp_snap = go.Figure()
    fig_cpi_comp_snap.add_trace(go.Bar(y=comp_df["Component"], x=comp_df["YoY %"], name="YoY %",
                                        orientation="h", marker_color="#ef5350"))
    fig_cpi_comp_snap.add_trace(go.Bar(y=comp_df["Component"], x=comp_df["MoM %"], name="MoM %",
                                        orientation="h", marker_color="#ff9800"))
    fig_cpi_comp_snap.update_layout(**base_layout(f"CPI Components — Latest MoM & YoY % ({comp_latest_date})", height=420))
    fig_cpi_comp_snap.update_layout(barmode="group")
    fig_cpi_comp_snap.update_xaxes(ticksuffix="%")

    # PCE components - YoY % history (16 non-overlapping groups) + latest QoQ/YoY snapshot.
    # Quarterly cadence (see PCE_COMPONENTS comment above), unlike CPI's monthly history.
    fig_pce_comp_hist = go.Figure()
    for label, _ in PCE_COMPONENTS:
        df_c = pce_components[label]
        col = f"{label} YoY %"
        if not df_c.empty and col in df_c.columns:
            fig_pce_comp_hist.add_trace(go.Scatter(x=df_c.index, y=df_c[col], name=label, mode="lines"))
    fig_pce_comp_hist.update_layout(**base_layout("PCE Components — YoY % (Quarterly)"))
    fig_pce_comp_hist.update_yaxes(ticksuffix="%")
    add_recessions(fig_pce_comp_hist, recessions)

    # Grouped snapshot: each monthly parent (Durable Goods / Nondurable Goods / Services) as a
    # header row, its non-overlapping quarterly children nested underneath - gives a fresh
    # top-level number every month even though the granular detail only refreshes quarterly.
    # Parent rows use YoY/MoM, child rows use YoY/QoQ; row order is fixed (not sorted by value)
    # so the grouping stays intact, and colors are darker for parents, lighter for children.
    pce_comp_rows = []
    for p_label, _, _ in PCE_PARENTS:
        df_p = pce_parent_data[p_label]
        mom_col, pyoy_col = f"{p_label} MoM %", f"{p_label} YoY %"
        if not df_p.empty and mom_col in df_p.columns:
            mom_s, pyoy_s = df_p[mom_col].dropna(), df_p[pyoy_col].dropna()
            if not mom_s.empty and not pyoy_s.empty:
                pweight = pce_parent_weights.get(p_label)
                row_label = f"{p_label.upper()} ({pweight:.1f}%)" if pweight is not None else p_label.upper()
                pce_comp_rows.append({"Component": row_label, "YoY %": pyoy_s.iloc[-1],
                                       "Period %": mom_s.iloc[-1], "is_parent": True, "As Of": df_p.index[-1]})
        for child in PCE_PARENT_CHILDREN[p_label]:
            df_c = pce_components.get(child)
            qoq_col, cyoy_col = f"{child} QoQ %", f"{child} YoY %"
            if df_c is None or df_c.empty or qoq_col not in df_c.columns:
                continue
            qoq_s, cyoy_s = df_c[qoq_col].dropna(), df_c[cyoy_col].dropna()
            if qoq_s.empty or cyoy_s.empty:
                continue
            cweight = pce_weights.get(child)
            row_label = f"     {child} ({cweight:.1f}%)" if cweight is not None else f"     {child}"
            pce_comp_rows.append({"Component": row_label, "YoY %": cyoy_s.iloc[-1],
                                   "Period %": qoq_s.iloc[-1], "is_parent": False, "As Of": df_c.index[-1]})

    pce_comp_df = pd.DataFrame(pce_comp_rows)
    pce_comp_latest_date = pce_comp_df["As Of"].max().strftime("%b %Y") if not pce_comp_df.empty else ""
    pce_comp_df = pce_comp_df.drop(columns="As Of").iloc[::-1]  # reverse so parents render top-to-bottom

    yoy_colors = ["#1f8f6b" if p else "#26a69a" for p in pce_comp_df["is_parent"]]
    period_colors = ["#3568c9" if p else "#80cbc4" for p in pce_comp_df["is_parent"]]

    fig_pce_comp_snap = go.Figure()
    fig_pce_comp_snap.add_trace(go.Bar(y=pce_comp_df["Component"], x=pce_comp_df["YoY %"], name="YoY %",
                                        orientation="h", marker_color=yoy_colors))
    fig_pce_comp_snap.add_trace(go.Bar(y=pce_comp_df["Component"], x=pce_comp_df["Period %"],
                                        name="MoM % (parents) / QoQ % (children)",
                                        orientation="h", marker_color=period_colors))
    fig_pce_comp_snap.update_layout(**base_layout(f"PCE Components — Monthly Parents + Quarterly Detail ({pce_comp_latest_date})", height=680))
    fig_pce_comp_snap.update_layout(barmode="group")
    fig_pce_comp_snap.update_xaxes(ticksuffix="%")
    fig_pce_comp_snap.update_yaxes(tickfont=dict(size=10))

    inflation_charts = [
        ("CPI vs Core CPI", fig_cpi, pd.concat([cpi, core_cpi], axis=1)),
        ("PCE vs Core PCE", fig_pce, pd.concat([pce, core_pce], axis=1)),
        ("PPI", fig_ppi, ppi),
        ("Retail Sales", fig_rsa, rsa),
        ("TIPS Breakevens", fig_be, pd.concat([be_5y, be_10y], axis=1)),
        ("UMich & Inflation Expectations", fig_umich, pd.concat([umich, inf_exp1, inf_exp5], axis=1)),
        ("Export & Import Prices", fig_pi, pd.concat([exp_pi, imp_pi], axis=1)),
        ("CPI Components History", fig_cpi_comp_hist, pd.concat([cpi_components[l] for l, _ in CPI_COMPONENTS], axis=1)),
        ("CPI Components Snapshot", fig_cpi_comp_snap, comp_df),
        ("PCE Components History", fig_pce_comp_hist, pd.concat([pce_components[l] for l, _ in PCE_COMPONENTS], axis=1)),
        ("PCE Components Snapshot", fig_pce_comp_snap, pce_comp_df),
    ]
    if cle_nowcast or cpi_nowcast:
        _m = (cle_nowcast or cpi_nowcast)["month"]
        st.markdown(f"**Next CPI print ({_m:%B %Y}) - projected**")
        mc = st.columns(4)
        if cle_nowcast:
            mc[0].metric("CPI MoM · Cleveland Fed", f"{cle_nowcast['mom']:+.2f}%",
                         f"{cle_nowcast['mom'] - cle_nowcast['last_mom']:+.2f}pp vs last print", delta_color="inverse",
                         help=f"Cleveland Fed inflation nowcast as of {cle_nowcast['asof']:%d %b %Y}; last print {cle_nowcast['last_mom']:+.2f}%.")
            mc[1].metric("Core CPI MoM · Cleveland Fed", f"{cle_nowcast['core_mom']:+.2f}%",
                         f"{cle_nowcast['core_mom'] - cle_nowcast['last_core_mom']:+.2f}pp vs last print", delta_color="inverse")
            mc[2].metric("CPI YoY · implied", f"{cle_nowcast['yoy']:.2f}%", f"core {cle_nowcast['core_yoy']:.2f}%", delta_color="off",
                         help="From the Cleveland Fed MoM nowcast and the index level 12 months earlier.")
        if cpi_nowcast:
            mc[3].metric("CPI MoM · Truflation-implied", f"{cpi_nowcast['mom']:+.2f}%",
                         f"YoY {cpi_nowcast['yoy']:.2f}% ± {cpi_nowcast['band']:.2f}", delta_color="off",
                         help="From the Truflation bridge model below (direction of Truflation's monthly average).")
    render_two_col(inflation_charts)
    if cpi_nowcast:
        st.caption(
            f"Truflation: daily alternative CPI read from TRUF.NETWORK via its SDK (free reads). It runs below CPI in level ("
            f"housing is ~23% of its basket vs ~35% of CPI), so the {cpi_nowcast['month']:%b} nowcast uses its direction: "
            f"last CPI YoY + {cpi_nowcast['beta']:.2f} × the change in Truflation's monthly average; the band is the 80% range "
            f"from its out-of-sample error on the last 24 prints. MoM is implied from the YoY and the index a year earlier"
            + (" (that month was never published - shutdown - so its level is interpolated from its neighbours)." if cpi_nowcast["base_interpolated"] else ".")
            + " Truflation history before ~Aug 2025 was bulk-loaded on-chain, so the band is somewhat optimistic.")

# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — Oil & Gas
# ════════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.header("Oil & Gas")
    st.caption("Strategic Petroleum Reserve - EIA (api.eia.gov), not FRED. A different data domain "
               "from the rest of this dashboard.")

    with st.spinner("Loading SPR data…"):
        spr = get_spr_level()

    if spr.empty:
        st.info("SPR data unavailable this run.")
    else:
        latest_level = spr["SPR (Million Barrels)"].iloc[-1]
        ath = spr["SPR (Million Barrels)"].max()
        ath_date = spr["SPR (Million Barrels)"].idxmax()
        pct_of_ath = latest_level / ath * 100
        proj = estimate_time_to_floor(spr["SPR (Million Barrels)"], SPR_SECDEF_FLOOR, freq="weekly")

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Latest SPR Level", f"{latest_level:,.1f}M bbls", help=f"As of {spr.index[-1].strftime('%b %d, %Y')}")
        with m2:
            st.metric("All-Time High", f"{ath:,.1f}M bbls", help=f"{ath_date.strftime('%b %Y')}")
        with m3:
            st.metric("% of All-Time High", f"{pct_of_ath:.1f}%")
        with m4:
            if proj["periods_to_floor"] is not None:
                weeks = proj["periods_to_floor"]
                st.metric("Est. Time to SecDef Floor", f"{weeks:,.0f} weeks",
                         delta=f"~{proj['eta_date'].strftime('%b %Y')}", delta_color="off",
                         help=f"Floor: {SPR_SECDEF_FLOOR:.1f}M bbls (42 USC 6241(h), the non-emergency "
                              f"drawdown minimum requiring Secretary of Defense sign-off). Drawdown rate: "
                              f"4-week moving average of the weekly change, currently {proj['rate_per_period']:+.2f}M bbls/week.")
            else:
                st.metric("Est. Time to SecDef Floor", "N/A",
                         help="Not currently drawing down (4-week average weekly change is flat or positive), "
                              "so time-to-floor is undefined.")

        st.caption(f"**SecDef-authorized floor: {SPR_SECDEF_FLOOR:.1f}M bbls** — the statutory minimum for the "
                   f"SPR's non-emergency drawdown authority (42 U.S.C. § 6241(h)); a drawdown under this "
                   f"specific authority requires the Secretary of Defense to confirm it \"will not impair "
                   f"national security.\" This does not apply to the President's separate emergency-drawdown "
                   f"authority, which has no statutory minimum.")

        fig_spr = go.Figure()
        fig_spr.add_trace(go.Scatter(x=spr.index, y=spr["SPR (Million Barrels)"], name="SPR Level",
                                     line=dict(color="#e08b4f"), fill="tozeroy", fillcolor="rgba(224,139,79,0.12)"))
        fig_spr.add_hline(y=SPR_SECDEF_FLOOR, line_dash="dash", line_color="#ef5350",
                          annotation_text=f"SecDef Floor ({SPR_SECDEF_FLOOR:.1f}M)", annotation_position="bottom right")
        fig_spr.update_layout(**base_layout("SPR Level — Full History (Weekly)"))
        fig_spr.update_yaxes(title="Million Barrels")
        add_recessions(fig_spr, recessions)

        spr_recent = spr[spr.index >= (spr.index[-1] - pd.DateOffset(years=2))].copy()
        spr_recent["WoW Change"] = spr_recent["SPR (Million Barrels)"].diff()
        spr_recent["4W MA"] = spr_recent["WoW Change"].rolling(4).mean()
        fig_spr_chg = go.Figure()
        fig_spr_chg.add_trace(go.Bar(x=spr_recent.index, y=spr_recent["WoW Change"],
                                     marker_color=["#26a69a" if v >= 0 else "#ef5350" for v in spr_recent["WoW Change"].fillna(0)],
                                     name="Weekly Change", opacity=0.6))
        fig_spr_chg.add_trace(go.Scatter(x=spr_recent.index, y=spr_recent["4W MA"],
                                         name="4W MA (Drawdown Rate)", line=dict(color="white", width=2)))
        fig_spr_chg.add_hline(y=0, line_dash="dot", line_color="#555")
        fig_spr_chg.update_layout(**base_layout("SPR Weekly Change + 4W Moving Average (Last 2Y)"))
        fig_spr_chg.update_yaxes(title="Million Barrels")

        render_two_col([
            ("SPR Level", fig_spr, spr),
            ("SPR Weekly Change", fig_spr_chg, spr_recent),
        ])

    st.markdown('<div class="section-header">Retail Prices & Refining Margins</div>', unsafe_allow_html=True)
    with st.spinner("Loading retail fuel prices & crack spreads…"):
        gas_retail = fetch("GASREGW", "Gasoline Retail", START, END)
        diesel_retail = fetch("GASDESW", "Diesel Retail", START, END)
        crack = get_crack_spreads(START, END)

    fig_retail = go.Figure()
    if not gas_retail.empty:
        fig_retail.add_trace(go.Scatter(x=gas_retail.index, y=gas_retail["Gasoline Retail"],
                                        name="Gasoline (Regular)", line=dict(color="#f5a24c")))
    if not diesel_retail.empty:
        fig_retail.add_trace(go.Scatter(x=diesel_retail.index, y=diesel_retail["Diesel Retail"],
                                        name="Diesel", line=dict(color="#4c8bf5")))
    fig_retail.update_layout(**base_layout("US Retail Gasoline & Diesel Prices ($/gal)"))
    fig_retail.update_yaxes(title="$/gallon", tickprefix="$")
    add_recessions(fig_retail, recessions)

    fig_crack = go.Figure()
    if not crack.empty:
        fig_crack.add_trace(go.Scatter(x=crack.index, y=crack["3:2:1 Crack ($/bbl)"],
                                       name="3:2:1 Crack", line=dict(color="#26a69a", width=2.5)))
        fig_crack.add_trace(go.Scatter(x=crack.index, y=crack["Gasoline Crack ($/bbl)"],
                                       name="Gasoline Crack", line=dict(color="#f5a24c", width=1.3)))
        fig_crack.add_trace(go.Scatter(x=crack.index, y=crack["Heating Oil Crack ($/bbl)"],
                                       name="Heating Oil/Diesel Crack", line=dict(color="#c85fd6", width=1.3)))
    fig_crack.update_layout(**base_layout("Refining Crack Spreads ($/bbl)"))
    fig_crack.update_yaxes(title="$/bbl", tickprefix="$")
    add_recessions(fig_crack, recessions)

    st.markdown('<div class="section-header">Supply & Refinery Capacity</div>', unsafe_allow_html=True)
    with st.spinner("Loading crude inventories & refinery utilization…"):
        crude_inv = get_crude_inventories()
        refinery_util = get_refinery_utilization()

    fig_crude_inv = go.Figure()
    if not crude_inv.empty:
        fig_crude_inv.add_trace(go.Scatter(x=crude_inv.index, y=crude_inv["Crude Stocks ex-SPR (Million Barrels)"],
                                           name="Crude Stocks ex-SPR", line=dict(color="#ef5350"),
                                           fill="tozeroy", fillcolor="rgba(239,83,80,0.10)"))
    fig_crude_inv.update_layout(**base_layout("US Commercial Crude Inventories, ex-SPR (Weekly)"))
    fig_crude_inv.update_yaxes(title="Million Barrels")
    add_recessions(fig_crude_inv, recessions)

    fig_refinery = go.Figure()
    if not refinery_util.empty:
        fig_refinery.add_trace(go.Scatter(x=refinery_util.index, y=refinery_util["Refinery Utilization (%)"],
                                          name="Refinery Utilization", line=dict(color="#6bbf8f"),
                                          fill="tozeroy", fillcolor="rgba(107,191,143,0.10)"))
    fig_refinery.update_layout(**base_layout("Refinery Utilization Rate (% of Operable Capacity)"))
    fig_refinery.update_yaxes(title="%", ticksuffix="%")
    add_recessions(fig_refinery, recessions)

    render_two_col([
        ("US Retail Gas & Diesel", fig_retail, pd.concat([gas_retail, diesel_retail], axis=1)),
        ("Crack Spreads", fig_crack, crack),
        ("Crude Inventories ex-SPR", fig_crude_inv, crude_inv),
        ("Refinery Utilization", fig_refinery, refinery_util),
    ])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 5 — Labour Market
# ════════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.header("Labour Market")
    with st.spinner("Loading labour data…"):
        adp_ids = {
            "Construction":       "ADPWINDCONNERSA",
            "Information":        "ADPWINDINFONERSA",
            "Prof & Business":    "ADPWINDPROBUSNERSA",
            "Leisure & Hosp":     "ADPWINDLSHPNERSA",
            "Education & Health": "ADPWINDEDHLTNERSA",
            "Trade & Transport":  "ADPWINDTTUNERSA",
            "Financial":          "ADPWINDFINNERSA",
        }
        # 30 independent FRED series fetched concurrently instead of one at a time - this tab
        # had the same "sequential dict-comprehension fetch" pattern as the Prices tab's CPI/PCE
        # components, just spread across wages/NFP/LFPR/unemployment/demographics/claims/JOLTS/ADP.
        _labor_jobs = (
            [("CES0500000003", "Avg Hourly Earnings"), ("PAYEMS", "NFP"),
             ("CIVPART", "Labour Force Participation Rate"), ("LNS11300060", "Prime-Age LFPR (25-54)"),
             ("ICSA", "Initial Claims"),
             ("JTSJOL", "Job Openings (k)"), ("UNEMPLOY", "Unemployed (k)"), ("JTSQUR", "Quits Rate"),
             ("JTSLDR", "Layoffs Rate"), ("JTSHIR", "Hire Rate")]
            + [("U1RATE","U1"), ("U2RATE","U2"), ("UNRATE","U3"),
               ("U4RATE","U4"), ("U5RATE","U5"), ("U6RATE","U6"), ("CGBD25O","U7 BA+")]
            + [("LNS14000003","Men 20+"), ("LNS14000002","Women 20+"),
               ("LNS14000006","Teenagers"), ("LNS14000009","Black/AA"),
               ("LNS14000012","Hispanic"), ("LNS14027662","White")]
            + [(sid, name) for name, sid in adp_ids.items()]
        )
        _labor_raw = fetch_many([(sid, label, START, END) for sid, label in _labor_jobs])

        wages   = mom_yoy(_labor_raw["Avg Hourly Earnings"], "Avg Hourly Earnings")
        nfp     = nfp_change(_labor_raw["NFP"], "NFP")
        lfpr    = _labor_raw["Labour Force Participation Rate"]
        prime_lfpr = _labor_raw["Prime-Age LFPR (25-54)"]

        unemp_data = pd.concat([_labor_raw[lbl] for lbl in ["U1","U2","U3","U4","U5","U6","U7 BA+"]], axis=1)

        demo = pd.concat([_labor_raw[lbl] for lbl in
                           ["Men 20+","Women 20+","Teenagers","Black/AA","Hispanic","White"]], axis=1)

        claims = _labor_raw["Initial Claims"]
        if not claims.empty and "Initial Claims" in claims.columns:
            claims["4W MA"]  = claims["Initial Claims"].rolling(4).mean()
            claims["12W MA"] = claims["Initial Claims"].rolling(12).mean()

        # JOLTS
        jolts_openings = _labor_raw["Job Openings (k)"]
        jolts_quits    = _labor_raw["Quits Rate"]
        jolts_layoffs  = _labor_raw["Layoffs Rate"]
        jolts_hire     = _labor_raw["Hire Rate"]

        # ADP sectors
        adp_sectors = pd.concat([
            nfp_change(_labor_raw[name], name)
            for name in adp_ids.keys()
        ], axis=1)


    # Wages
    fig_wages = go.Figure()
    for col in wages.columns:
        ax = "y2" if "MoM" in col else "y"
        fig_wages.add_trace(go.Scatter(x=wages.index, y=wages[col], name=col, mode="lines", yaxis=ax))
    fig_wages.update_layout(**dual_axis_layout("Avg Hourly Earnings", "YoY %", "MoM %"))
    add_recessions(fig_wages, recessions)

    # NFP bar + 12-month moving average trendline
    fig_nfp = go.Figure()
    colors_nfp = ["#26a69a" if v >= 0 else "#ef5350" for v in nfp["NFP MoM Change (k)"].fillna(0)]
    fig_nfp.add_trace(go.Bar(x=nfp.index, y=nfp["NFP MoM Change (k)"],
                             marker_color=colors_nfp, name="NFP MoM"))
    nfp_12m_ma = nfp["NFP MoM Change (k)"].rolling(12).mean().round(1)
    fig_nfp.add_trace(go.Scatter(x=nfp.index, y=nfp_12m_ma, name="12M MA",
                                  mode="lines", line=dict(color="#ffb74d", width=2)))
    fig_nfp.update_layout(**base_layout("Nonfarm Payrolls MoM Change (k)"))
    add_recessions(fig_nfp, recessions)

    # LFPR
    fig_lfpr = go.Figure()
    if not lfpr.empty:
        fig_lfpr.add_trace(go.Scatter(x=lfpr.index, y=lfpr["Labour Force Participation Rate"],
                                      name="Overall LFPR", line=dict(color="#90a4d4")))
    if not prime_lfpr.empty:
        fig_lfpr.add_trace(go.Scatter(x=prime_lfpr.index, y=prime_lfpr["Prime-Age LFPR (25-54)"],
                                      name="Prime-Age (25-54)", line=dict(color="#26a69a")))
    fig_lfpr.update_layout(**base_layout("Labour Force Participation Rate"))
    add_recessions(fig_lfpr, recessions)

    # Unemployment U1-U7
    fig_unemp = go.Figure()
    colors_u = ["#ef5350","#ff7043","#ff9800","#ffc107","#26a69a","#42a5f5","#ab47bc"]
    for col, color in zip(unemp_data.columns, colors_u):
        fig_unemp.add_trace(go.Scatter(x=unemp_data.index, y=unemp_data[col], name=col,
                                        mode="lines", line=dict(color=color)))
    fig_unemp.update_layout(**base_layout("Unemployment Rates U1–U7"))
    add_recessions(fig_unemp, recessions)

    # Demographics
    fig_demo = go.Figure()
    for col in demo.columns:
        fig_demo.add_trace(go.Scatter(x=demo.index, y=demo[col], name=col, mode="lines"))
    fig_demo.update_layout(**base_layout("Unemployment by Demographics"))
    add_recessions(fig_demo, recessions)

    # Jobless claims
    fig_claims = go.Figure()
    color_map = {"Initial Claims": "#90a4d4", "4W MA": "#26a69a", "12W MA": "#ff9800"}
    for col in claims.columns:
        if col in color_map:
            fig_claims.add_trace(go.Scatter(
                x=claims.index, y=claims[col], name=col, mode="lines",
                line=dict(color=color_map[col], width=2 if "MA" in col else 1)))
    fig_claims.update_layout(**base_layout("Initial Jobless Claims + Moving Averages"))
    add_recessions(fig_claims, recessions)

    # JOLTS
    fig_jolts = make_subplots(rows=2, cols=2,
                              subplot_titles=("Job Openings (k)", "Quits Rate", "Layoffs Rate", "Hire Rate"),
                              shared_xaxes=False, vertical_spacing=0.12)
    for (df_j, label, color), (row, col) in zip(
        [(jolts_openings,"Job Openings (k)","#26a69a"),
         (jolts_quits,   "Quits Rate",     "#ff9800"),
         (jolts_layoffs, "Layoffs Rate",   "#ef5350"),
         (jolts_hire,    "Hire Rate",      "#90a4d4")],
        [(1,1),(1,2),(2,1),(2,2)]
    ):
        if not df_j.empty:
            fig_jolts.add_trace(go.Scatter(x=df_j.index, y=df_j.iloc[:,0],
                                           name=label, line=dict(color=color)), row=row, col=col)
    fig_jolts.update_layout(template=TEMPLATE, paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
                            height=520, margin=dict(l=10,r=10,t=50,b=30),
                            showlegend=False)
    fig_jolts.update_xaxes(gridcolor=GRID_COLOR)
    fig_jolts.update_yaxes(gridcolor=GRID_COLOR)
    add_recessions(fig_jolts, recessions, rows=[1,1,2,2], cols=[1,2,1,2])

    # Job openings per unemployed person (V/U ratio): above 1 = more openings than job seekers.
    # Inner join on month, so months missing from either survey (e.g. Oct-2025, shutdown) are skipped.
    fig_vu, vu = go.Figure(), None
    unemployed = _labor_raw["Unemployed (k)"]
    if not jolts_openings.empty and not unemployed.empty:
        vu = pd.concat([jolts_openings["Job Openings (k)"], unemployed["Unemployed (k)"]], axis=1).dropna()
        vu["Openings per Unemployed"] = vu["Job Openings (k)"] / vu["Unemployed (k)"]
    if vu is not None and not vu.empty:
        fig_vu.add_trace(go.Scatter(
            x=vu.index, y=vu["Openings per Unemployed"], name="Openings per Unemployed",
            mode="lines", line=dict(color="#26a69a", width=2),
            customdata=vu[["Job Openings (k)", "Unemployed (k)"]] / 1000,
            hovertemplate="%{y:.2f}<br>Openings: %{customdata[0]:.2f}M<br>"
                          "Unemployed: %{customdata[1]:.2f}M<extra></extra>"))
        fig_vu.add_hline(y=1, line_dash="dash", line_color="#90a4d4", line_width=1,
                         annotation_text="1.0 = one opening per unemployed person",
                         annotation_position="bottom left", annotation_font_size=10)
        fig_vu.update_layout(**base_layout(
            f"Job Openings per Unemployed Person ({vu['Openings per Unemployed'].iloc[-1]:.2f} in {vu.index[-1]:%b %Y})"))
        add_recessions(fig_vu, recessions)

    # Beveridge curve
    if not jolts_openings.empty and "U3" in unemp_data.columns:
        merged_bev = pd.concat([
            jolts_openings["Job Openings (k)"] / 1000,
            unemp_data["U3"]
        ], axis=1).dropna()
        merged_bev.columns = ["openings_m", "unemployment"]
        fig_bev = go.Figure()
        fig_bev.add_trace(go.Scatter(
            x=merged_bev["unemployment"], y=merged_bev["openings_m"],
            mode="markers+lines",
            marker=dict(
                color=list(range(len(merged_bev))),
                colorscale="Viridis", size=5, opacity=0.7,
                colorbar=dict(title="Time →", len=0.5, thickness=10),
            ),
            line=dict(width=0.5, color="rgba(255,255,255,0.2)"),
            text=merged_bev.index.strftime("%Y-%m"),
            hovertemplate="Date: %{text}<br>Unemployment: %{x:.1f}%<br>Openings: %{y:.2f}M<extra></extra>",
            name="Beveridge Curve",
        ))
        fig_bev.update_layout(**base_layout("Beveridge Curve (Openings vs Unemployment)"))
        fig_bev.update_xaxes(title="Unemployment Rate (%)", gridcolor=GRID_COLOR)
        fig_bev.update_yaxes(title="Job Openings (M)", gridcolor=GRID_COLOR)
    else:
        fig_bev = go.Figure()

    # ADP sectors - stacked bar (no trendline)
    fig_adp = go.Figure()
    for col in adp_sectors.columns:
        fig_adp.add_trace(go.Bar(x=adp_sectors.index, y=adp_sectors[col], name=col))
    fig_adp.update_layout(**base_layout("ADP Employment by Sector (MoM, k)"))
    fig_adp.update_layout(barmode="relative")
    add_recessions(fig_adp, recessions)


    labor_charts = [
        ("Wages", fig_wages, wages),
        ("NFP", fig_nfp, nfp),
        ("LFPR", fig_lfpr, pd.concat([lfpr, prime_lfpr], axis=1)),
        ("Unemployment U1-U7", fig_unemp, unemp_data),
        ("Demographics", fig_demo, demo),
        ("Initial Claims", fig_claims, claims),
        ("JOLTS", fig_jolts, pd.concat([jolts_openings, jolts_quits, jolts_layoffs, jolts_hire], axis=1)),
        ("Job Openings per Unemployed", fig_vu, vu),
        ("Beveridge Curve", fig_bev, merged_bev if not jolts_openings.empty else None),
        ("ADP Sectors", fig_adp, adp_sectors),
    ]
    render_two_col(labor_charts)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 6 — Economic Activity
# ════════════════════════════════════════════════════════════════════════════════
with tabs[5]:
    st.header("Economic Activity")
    st.caption("GDP and the Atlanta Fed's real-time GDPNow estimate, each paired against the 30Y "
               "Treasury yield as a full daily line (not snapped to the lower-frequency series' own "
               "print dates, the way an earlier version of the GDP chart did) - plus the real ISM "
               "Manufacturing/Services PMI (0-100 scale, scraped from ISM's own PR Newswire release "
               "- see caption below) and the Chicago Fed's regional survey (a different, zero-centered "
               "scale, not literally PMI).")
    with st.spinner("Loading economic activity data…"):
        real_gdp   = fetch("GDPC1", "Real GDP", START, END)
        nom_gdp    = fetch("GDP", "Nominal GDP", START, END)
        gdp_now    = fetch("GDPNOW", "GDPNow", START, END)
        dgs30      = fetch("DGS30", "30Y Treasury", START, END)
        ism_pmi    = fetch_ism_pmi()
        chi_mfg    = fetch("CFSBCACTIVITYMFG", "Chicago Fed Mfg Activity", START, END)
        chi_nonmfg = fetch("CFSBCACTIVITYNMFG", "Chicago Fed Services Activity", START, END)

        real_gdp_yoy = (real_gdp["Real GDP"].pct_change(4) * 100).round(3).dropna() if not real_gdp.empty else pd.Series(dtype=float)
        nom_gdp_yoy  = (nom_gdp["Nominal GDP"].pct_change(4) * 100).round(3).dropna() if not nom_gdp.empty else pd.Series(dtype=float)
        dgs30_clip   = dgs30["30Y Treasury"].dropna() if not dgs30.empty else pd.Series(dtype=float)

    # Real & Nominal GDP (YoY %) vs 30Y Treasury yield - GDP as grouped quarterly bars, yield as
    # its own full daily line (previously snapped to GDP's own quarterly dates via merge_asof;
    # now plotted at its native daily frequency) - both series share one % axis.
    fig_gdp_30y = go.Figure()
    fig_gdp_30y.add_trace(go.Bar(x=real_gdp_yoy.index, y=real_gdp_yoy.values, name="Real GDP YoY %", marker_color="#4c8bf5"))
    fig_gdp_30y.add_trace(go.Bar(x=nom_gdp_yoy.index, y=nom_gdp_yoy.values, name="Nominal GDP YoY %", marker_color="#f5a24c"))
    if not dgs30_clip.empty:
        fig_gdp_30y.add_trace(go.Scatter(x=dgs30_clip.index, y=dgs30_clip.values, name="30Y Treasury Yield (Daily)",
                                          mode="lines", line=dict(color="#c85fd6", width=1.5)))
    fig_gdp_30y.update_layout(**base_layout("Real & Nominal GDP (YoY %) vs. 30Y Treasury Yield (Daily)"))
    fig_gdp_30y.update_layout(barmode="group")
    fig_gdp_30y.update_yaxes(ticksuffix="%")
    add_recessions(fig_gdp_30y, recessions)

    # Atlanta Fed GDPNow (current-quarter real-time nowcast) vs 30Y Treasury yield, daily. FRED's
    # GDPNOW series only carries one snapshot per quarter (the live/most-recent nowcast for that
    # quarter), not GDPNow's own full within-quarter daily revision path - so this bars-by-quarter
    # treatment matches what's actually available, same caveat as GDP itself being quarterly.
    fig_gdpnow_30y = go.Figure()
    if not gdp_now.empty:
        gdpnow_s = gdp_now["GDPNow"].dropna()
        gdpnow_colors = ["#26a69a" if v >= 0 else "#ef5350" for v in gdpnow_s.values]
        fig_gdpnow_30y.add_trace(go.Bar(x=gdpnow_s.index, y=gdpnow_s.values, name="GDPNow (SAAR %)", marker_color=gdpnow_colors))
    if not dgs30_clip.empty:
        fig_gdpnow_30y.add_trace(go.Scatter(x=dgs30_clip.index, y=dgs30_clip.values, name="30Y Treasury Yield (Daily)",
                                             mode="lines", line=dict(color="#c85fd6", width=1.5)))
    fig_gdpnow_30y.add_hline(y=0, line_dash="dot", line_color="#555")
    fig_gdpnow_30y.update_layout(**base_layout("Atlanta Fed GDPNow (Current-Quarter Nowcast) vs. 30Y Treasury Yield (Daily)"))
    fig_gdpnow_30y.update_yaxes(ticksuffix="%")
    add_recessions(fig_gdpnow_30y, recessions)

    # ISM Manufacturing & Services PMI - the real thing, 0-100 scale, 50 = breakeven. FRED no
    # longer carries this (see fetch_ism_pmi's own comment for what was checked live), so this
    # is scraped from ISM's own PR Newswire release listing - real ISM data, just limited to
    # however many recent months that listing page still covers (~13 as of 2026-09-28).
    fig_ism = go.Figure()
    if not ism_pmi.empty:
        if "ISM Manufacturing PMI" in ism_pmi.columns:
            mfg_s = ism_pmi["ISM Manufacturing PMI"].dropna()
            fig_ism.add_trace(go.Scatter(x=mfg_s.index, y=mfg_s.values, name="ISM Manufacturing PMI",
                                          mode="lines+markers", line=dict(color="#42a5f5")))
        if "ISM Services PMI" in ism_pmi.columns:
            svc_s = ism_pmi["ISM Services PMI"].dropna()
            fig_ism.add_trace(go.Scatter(x=svc_s.index, y=svc_s.values, name="ISM Services PMI",
                                          mode="lines+markers", line=dict(color="#ff9800")))
    fig_ism.add_hline(y=50, line_dash="dot", line_color="#555", annotation_text="50 = breakeven")
    fig_ism.update_layout(**base_layout("ISM Manufacturing & Services PMI"))
    fig_ism.update_yaxes(range=[35, 65])

    # Chicago Fed Survey of Economic Conditions - manufacturing vs. nonmanufacturing (services)
    # activity index for Federal Reserve District 7 (Chicago). Diffusion-index-style, zero-centered,
    # same convention as CFNAI on the Indicators tab.
    fig_chicago = go.Figure()
    for df_c, chi_label, chi_color in [(chi_mfg, "Manufacturing", "#42a5f5"),
                                        (chi_nonmfg, "Services (Nonmanufacturing)", "#ff9800")]:
        if not df_c.empty:
            fig_chicago.add_trace(go.Scatter(x=df_c.index, y=df_c.iloc[:, 0], name=chi_label, line=dict(color=chi_color)))
    fig_chicago.add_hline(y=0, line_dash="dot", line_color="#555")
    fig_chicago.update_layout(**base_layout("Chicago Fed Survey — Manufacturing vs. Services Activity Index"))
    add_recessions(fig_chicago, recessions)

    render_two_col([
        ("GDP vs 30Y Treasury Yield", fig_gdp_30y, pd.DataFrame({
            "Real GDP YoY %": real_gdp_yoy, "Nominal GDP YoY %": nom_gdp_yoy, "30Y Treasury Yield": dgs30_clip,
        })),
        ("GDPNow vs 30Y Treasury Yield", fig_gdpnow_30y, pd.concat([gdp_now, dgs30], axis=1)),
        ("ISM Manufacturing & Services PMI", fig_ism, ism_pmi),
        ("Chicago Fed Mfg vs Services", fig_chicago, pd.concat([chi_mfg, chi_nonmfg], axis=1)),
    ])
    st.caption("ISM PMI history above is limited to what's still parseable from ISM's own PR "
               "Newswire release listing (prnewswire.com/news/institute-for-supply-management) - "
               "real ISM data, not a substitute, but not a full multi-year back-history the way "
               "FRED used to provide before ISM stopped feeding it for free.")

# ════════════════════════════════════════════════════════════════════════════════
# TAB 7 — Housing
# ════════════════════════════════════════════════════════════════════════════════
with tabs[6]:
    st.header("Housing")
    with st.spinner("Loading housing data…"):
        home_sales  = fetch("EXHOSLUSM495S", "Existing Home Sales", START, END)
        new_sales   = fetch("HSN1F",         "New Home Sales", START, END)
        starts      = fetch("HOUST",         "Housing Starts", START, END)
        permits     = fetch("PERMIT",        "Building Permits", START, END)
        completions = fetch("COMPUTSA",      "Completions", START, END)
        case_shiller = fetch("CSUSHPINSA",   "Case-Shiller HPI", START, END)

        mort30      = fetch("MORTGAGE30US", "30Y Fixed Mortgage", START, END)
        mort15      = fetch("MORTGAGE15US", "15Y Fixed Mortgage", START, END)
        dgs30_h     = fetch("DGS30",        "30Y Treasury", START, END)
        new_supply  = fetch("MSACSR",       "New Home Months Supply", START, END)
        existing_supply = fetch("HOSSUPUSM673N", "Existing Home Months Supply", START, END)
        median_price = fetch("MSPUS",       "Median New-Home Price", START, END)
        homeownership = fetch("RHORUSQ156N", "Homeownership Rate", START, END)
        affordability = fetch("FIXHAI",     "Housing Affordability Index", START, END)

    # Existing vs New Home Sales
    fig_sales = go.Figure()
    if not home_sales.empty:
        fig_sales.add_trace(go.Scatter(x=home_sales.index, y=home_sales["Existing Home Sales"],
                                       name="Existing", line=dict(color="#26a69a")))
    if not new_sales.empty:
        fig_sales.add_trace(go.Scatter(x=new_sales.index, y=new_sales["New Home Sales"],
                                       name="New", line=dict(color="#ff9800"), yaxis="y2"))
    fig_sales.update_layout(**dual_axis_layout("Existing vs New Home Sales", "Existing (k)", "New (k)"))
    add_recessions(fig_sales, recessions)

    # Starts vs Permits vs Completions - full construction pipeline; a widening
    # permits-to-completions gap signals a building backlog before it shows up elsewhere.
    fig_starts = go.Figure()
    if not starts.empty:
        fig_starts.add_trace(go.Scatter(x=starts.index, y=starts["Housing Starts"],
                                        name="Starts", line=dict(color="#42a5f5")))
    if not permits.empty:
        fig_starts.add_trace(go.Scatter(x=permits.index, y=permits["Building Permits"],
                                        name="Permits", line=dict(color="#ab47bc")))
    if not completions.empty:
        fig_starts.add_trace(go.Scatter(x=completions.index, y=completions["Completions"],
                                        name="Completions", line=dict(color="#26a69a")))
    fig_starts.update_layout(**base_layout("Housing Starts, Permits & Completions"))
    add_recessions(fig_starts, recessions)

    # Case-Shiller
    cs_mom = mom_yoy(case_shiller, "Case-Shiller HPI") if not case_shiller.empty else pd.DataFrame()
    fig_cs = go.Figure()
    if not cs_mom.empty:
        for col in cs_mom.columns:
            ax = "y2" if "MoM" in col else "y"
            fig_cs.add_trace(go.Scatter(x=cs_mom.index, y=cs_mom[col], name=col, mode="lines", yaxis=ax))
    fig_cs.update_layout(**dual_axis_layout("Case-Shiller Home Price Index", "YoY %", "MoM %"))
    add_recessions(fig_cs, recessions)

    # 30Y vs 15Y fixed mortgage rate
    fig_mortgage = go.Figure()
    if not mort30.empty:
        fig_mortgage.add_trace(go.Scatter(x=mort30.index, y=mort30["30Y Fixed Mortgage"],
                                          name="30Y Fixed", line=dict(color="#42a5f5")))
    if not mort15.empty:
        fig_mortgage.add_trace(go.Scatter(x=mort15.index, y=mort15["15Y Fixed Mortgage"],
                                          name="15Y Fixed", line=dict(color="#8a94a6")))
    fig_mortgage.update_layout(**base_layout("30Y vs 15Y Fixed Mortgage Rate"))
    fig_mortgage.update_yaxes(ticksuffix="%")
    add_recessions(fig_mortgage, recessions)

    # Mortgage-Treasury spread - the standard MBS-market-stress read (30Y mortgage over
    # 30Y Treasury, matching maturities). Peaked well above its historical norm during the
    # 2022-23 stress episode and has been normalizing since.
    mort_spread = pd.DataFrame()
    if not mort30.empty and not dgs30_h.empty:
        spread_df = pd.concat([mort30, dgs30_h], axis=1).ffill().dropna()
        mort_spread = pd.DataFrame(index=spread_df.index)
        mort_spread["Mortgage-Treasury Spread (bps)"] = (
            spread_df["30Y Fixed Mortgage"] - spread_df["30Y Treasury"]) * 100
    fig_mort_spread = go.Figure()
    if not mort_spread.empty:
        fig_mort_spread.add_trace(go.Scatter(x=mort_spread.index, y=mort_spread["Mortgage-Treasury Spread (bps)"],
                                             name="Spread", line=dict(color="#e08b4f"), fill="tozeroy",
                                             fillcolor="rgba(224,139,79,0.15)"))
    fig_mort_spread.update_layout(**base_layout("Mortgage — 30Y Treasury Spread"))
    fig_mort_spread.update_yaxes(ticksuffix=" bps")
    add_recessions(fig_mort_spread, recessions)

    # New home months' supply
    fig_new_supply = go.Figure()
    if not new_supply.empty:
        fig_new_supply.add_trace(go.Scatter(x=new_supply.index, y=new_supply["New Home Months Supply"],
                                            name="Months Supply", line=dict(color="#e08b4f"), fill="tozeroy",
                                            fillcolor="rgba(224,139,79,0.15)"))
    fig_new_supply.update_layout(**base_layout("New Home Months' Supply"))
    add_recessions(fig_new_supply, recessions)

    # Existing home months' supply - NAR restricted data redistribution in 2023-24, so FRED
    # restarted this series from scratch; only a short window of history is available.
    fig_existing_supply = go.Figure()
    if not existing_supply.empty:
        fig_existing_supply.add_trace(go.Scatter(x=existing_supply.index, y=existing_supply["Existing Home Months Supply"],
                                                  name="Months Supply", line=dict(color="#26a69a"), fill="tozeroy",
                                                  fillcolor="rgba(38,166,154,0.15)"))
    fig_existing_supply.update_layout(**base_layout("Existing Home Months' Supply"))

    # Median new-home price vs Case-Shiller - two panels, not one dual-axis chart: different
    # units and scales. Case-Shiller says how much prices moved (%); this says what a home
    # actually costs ($).
    fig_price = make_subplots(rows=2, cols=1, shared_xaxes=True,
                              subplot_titles=("Median New-Home Price ($)", "Case-Shiller Index"),
                              vertical_spacing=0.12)
    if not median_price.empty:
        fig_price.add_trace(go.Scatter(x=median_price.index, y=median_price["Median New-Home Price"],
                                       name="Median Price", line=dict(color="#e08b4f")), row=1, col=1)
    if not case_shiller.empty:
        fig_price.add_trace(go.Scatter(x=case_shiller.index, y=case_shiller["Case-Shiller HPI"],
                                       name="Case-Shiller", line=dict(color="#8a94a6")), row=2, col=1)
    fig_price.update_layout(template=TEMPLATE, paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
                            height=500, margin=dict(l=10,r=10,t=45,b=30), showlegend=False)
    fig_price.update_xaxes(gridcolor=GRID_COLOR)
    fig_price.update_yaxes(gridcolor=GRID_COLOR)
    add_recessions(fig_price, recessions, rows=[1,2], cols=[1,1])

    # Homeownership rate - slow-moving structural context, not a series people watch move
    # month to month.
    fig_homeownership = go.Figure()
    if not homeownership.empty:
        fig_homeownership.add_trace(go.Scatter(x=homeownership.index, y=homeownership["Homeownership Rate"],
                                                name="Homeownership Rate", line=dict(color="#90a4d4")))
    fig_homeownership.update_layout(**base_layout("Homeownership Rate"))
    fig_homeownership.update_yaxes(ticksuffix="%")
    add_recessions(fig_homeownership, recessions)

    # Housing affordability index - same NAR restart issue as existing-home supply; short
    # history, useful as a current reading (100 = median family exactly qualifies for the
    # median-priced home) more than a trend.
    fig_afford = go.Figure()
    if not affordability.empty:
        fig_afford.add_trace(go.Scatter(x=affordability.index, y=affordability["Housing Affordability Index"],
                                        name="Affordability Index", line=dict(color="#ab47bc")))
    fig_afford.add_hline(y=100, line_dash="dot", line_color="#555",
                          annotation_text="100 = median family qualifies")
    fig_afford.update_layout(**base_layout("Housing Affordability Index"))

    housing_charts = [
        ("Home Sales", fig_sales, pd.concat([home_sales, new_sales], axis=1)),
        ("Starts, Permits & Completions", fig_starts, pd.concat([starts, permits, completions], axis=1)),
        ("Case-Shiller HPI", fig_cs, cs_mom),
        ("30Y vs 15Y Mortgage Rate", fig_mortgage, pd.concat([mort30, mort15], axis=1)),
        ("Mortgage-Treasury Spread", fig_mort_spread, mort_spread),
        ("New Home Months Supply", fig_new_supply, new_supply),
        ("Existing Home Months Supply", fig_existing_supply, existing_supply),
        ("Median Price vs Case-Shiller", fig_price, pd.concat([median_price, case_shiller], axis=1)),
        ("Homeownership Rate", fig_homeownership, homeownership),
        ("Housing Affordability Index", fig_afford, affordability),
    ]
    render_two_col(housing_charts)
    st.caption("Existing Home Months' Supply and the Housing Affordability Index both restart in "
               "2025 - NAR restricted redistribution of this data in 2023-24, and FRED rebuilt these "
               "series from scratch once a new agreement was reached. The same gap affects the "
               "Existing Home Sales series above, which also only carries recent history.")

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — US Markets
# ════════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.header("US Markets")
    st.caption("Equities and cross-asset - a different data domain from the rest of this dashboard "
               "(yfinance, not FRED, for most of this tab). Charts respect the global date range above; "
               "z-scores and period returns use a longer fixed lookback under the hood so the latest "
               "reading stays valid even if you narrow the date range.")

    with st.spinner("Loading market data…"):
        spy_full = fetch_yf_close("SPY", "SPY", MARKETS_HIST_START)
        tlt_full = fetch_yf_close("TLT", "TLT", MARKETS_HIST_START)
        vix_full = fetch_yf_close("^VIX", "VIX", MARKETS_HIST_START)
        dxy_full = fetch_yf_close("DX-Y.NYB", "DXY", MARKETS_HIST_START)
        gold_full = fetch_yf_close("GC=F", "Gold", MARKETS_HIST_START)
        y2_full  = fetch("DGS2",  "2Y Yield",  MARKETS_HIST_START, END)
        y10_full = fetch("DGS10", "10Y Yield", MARKETS_HIST_START, END)
        y30_full = fetch("DGS30", "30Y Yield", MARKETS_HIST_START, END)
        idx_full = fetch_yf_close_batch(MARKET_INDICES, MARKETS_HIST_START)
        sector_full = fetch_yf_close_batch(SECTOR_ETFS, MARKETS_HIST_START)
        corr_extra_full = fetch_yf_close_batch(CORR_EXTRA_TICKERS, MARKETS_HIST_START)
        bottom_idx_full = fetch_yf_close_batch(BOTTOM_SIGNAL_INDICES, MARKETS_HIST_START)

        # VIX term structure - ^VIX9D/^VIX3M only ever return their single current value via
        # yfinance (confirmed live: requesting 2 years of history still returns exactly 1 row),
        # so this can only ever be a snapshot, never a time series, with this data source.
        try:
            vix9d_now = _yf_last_close("^VIX9D")
        except Exception:
            vix9d_now = None
        try:
            vix3m_now = _yf_last_close("^VIX3M")
        except Exception:
            vix3m_now = None
        try:
            vix3m_hist = fetch_cboe_index("VIX3M")
        except Exception:
            vix3m_hist = pd.Series(dtype=float)
        try:
            spy_pe = _yf_trailing_pe("SPY")
        except Exception:
            spy_pe = None

    def _clip_mkt(df):
        return df[(df.index >= START) & (df.index <= END)] if not df.empty else df

    # Stock/Bond rolling correlation - your original idea. SPY vs TLT daily returns (price-
    # based, not yield-based, so positive = "stocks and bonds moving together", matching how
    # this is conventionally reported - a yield-diff version would read with the opposite sign
    # since bond prices and yields move inversely).
    corr_window = st.number_input("Short-term rolling window (trading days)", min_value=5,
                                   max_value=252, value=60, step=5, key="corr_window")
    corr_short_label = f"{int(corr_window)}D"
    fig_corr = go.Figure()
    corr_df = pd.DataFrame()
    if not spy_full.empty and not tlt_full.empty:
        combo = pd.concat([spy_full, tlt_full], axis=1).dropna()
        rets = combo.pct_change().dropna()
        # Rolling correlation AND its z-score are both computed on the full, unclipped history
        # (MARKETS_HIST_START, back to 2015) before clipping for display - otherwise early dates
        # in a narrowed display range would show a NaN z-score from insufficient trailing history
        # inside just the clipped window, even though real history exists further back.
        corr_short_full = rets["SPY"].rolling(int(corr_window)).corr(rets["TLT"])
        corr_252_full = rets["SPY"].rolling(252).corr(rets["TLT"])
        corr_df = _clip_mkt(pd.DataFrame({corr_short_label: corr_short_full, "1Y": corr_252_full}).dropna()).round(3)
        corr_short_z = pd.Series(_z1y(corr_short_full), index=corr_short_full.index).reindex(corr_df.index)
        corr_252_z = pd.Series(_z1y(corr_252_full), index=corr_252_full.index).reindex(corr_df.index)
        fig_corr.add_trace(go.Scatter(
            x=corr_df.index, y=corr_df[corr_short_label], name=corr_short_label, line=dict(color="#42a5f5"),
            customdata=corr_short_z.values,
            hovertemplate=f"%{{x|%Y-%m-%d}}<br>{corr_short_label}: %{{y:.2f}}<br>Z (1Y): %{{customdata:.2f}}<extra></extra>"))
        fig_corr.add_trace(go.Scatter(
            x=corr_df.index, y=corr_df["1Y"], name="1Y", line=dict(color="#ab47bc"),
            customdata=corr_252_z.values,
            hovertemplate="%{x|%Y-%m-%d}<br>1Y: %{y:.2f}<br>Z (1Y): %{customdata:.2f}<extra></extra>"))
    fig_corr.add_hline(y=0, line_dash="dot", line_color="#555")
    fig_corr.update_layout(**base_layout("Stock/Bond Rolling Correlation (SPY vs TLT)"))
    add_recessions(fig_corr, recessions)

    # Equity risk premium - current snapshot only. yfinance doesn't expose a historical daily
    # P/E series for SPY/S&P 500, only the current value, so this can't be a time series.
    # y10_nominal goes through the shared fetch() helper (retry + cache) rather than a raw,
    # unretried fred.get_series call, so a transient FRED hiccup here behaves the same way as
    # everywhere else in the file instead of risking an unhandled exception.
    st.markdown('<div class="section-header">Equity Risk Premium</div>', unsafe_allow_html=True)
    missing = []
    if not spy_pe:
        missing.append("SPY trailing P/E")
    if y10_full.empty:
        missing.append("10Y Treasury yield")

    if not missing:
        earnings_yield = 100 / spy_pe
        y10_nominal = float(y10_full["10Y Yield"].dropna().iloc[-1])
        erp = earnings_yield - y10_nominal
        erp_col1, erp_col2, erp_col3 = st.columns(3)
        with erp_col1:
            st.metric("SPY Earnings Yield", f"{earnings_yield:.2f}%", help=f"1 / trailing P/E ({spy_pe:.1f})")
        with erp_col2:
            st.metric("10Y Treasury Yield", f"{y10_nominal:.2f}%")
        with erp_col3:
            st.metric("Equity Risk Premium", f"{erp:+.2f}%",
                     help="Earnings yield minus 10Y yield. Negative means bonds currently yield more than stock earnings.")
    else:
        st.info(f"Equity risk premium unavailable this run - failed to load: {', '.join(missing)}.")

    # SPY priced in gold - SPY's dollar price divided by gold's $/oz = ounces of gold one SPY
    # share buys. Strips out dollar debasement: a rising line means equities are outperforming
    # gold (real-asset terms), a falling line means gold is winning even if SPY rises in dollars.
    # Built from the same cached SPY / GC=F downloads already used on this tab (no extra fetch);
    # ratio, z-score and 200D/200W MAs all computed on the full 2015+ history, then clipped.
    fig_spy_gold = go.Figure()
    spy_gold_df = pd.DataFrame()
    if not spy_full.empty and not gold_full.empty:
        sg = pd.concat([spy_full["SPY"], gold_full["Gold"]], axis=1).ffill().dropna()
        spy_gold_full = (sg["SPY"] / sg["Gold"]).rename("SPY in Gold (oz)").to_frame()
        spy_gold_df = _clip_mkt(spy_gold_full).round(4)
        if not spy_gold_df.empty:
            sg_z = pd.Series(_z1y(spy_gold_full["SPY in Gold (oz)"]), index=spy_gold_full.index).reindex(spy_gold_df.index)
            fig_spy_gold.add_trace(go.Scatter(
                x=spy_gold_df.index, y=spy_gold_df["SPY in Gold (oz)"], name="SPY / Gold", line=dict(color="#eda100"),
                customdata=sg_z.values,
                hovertemplate="%{x|%Y-%m-%d}<br>SPY in gold: %{y:.4f} oz<br>Z (1Y): %{customdata:.2f}<extra></extra>"))
            add_ma_overlays(fig_spy_gold, spy_gold_full, "SPY in Gold (oz)", START, END)
    fig_spy_gold.update_layout(**base_layout("SPY Priced in Gold (oz of Gold per SPY Share)"))
    add_recessions(fig_spy_gold, recessions)

    render_two_col([
        ("Stock/Bond Correlation (SPY vs TLT)", fig_corr, corr_df if not spy_full.empty and not tlt_full.empty else pd.DataFrame()),
        ("SPY Priced in Gold", fig_spy_gold, spy_gold_df),
    ])
    st.caption("SPY in gold = SPY's price ÷ gold's $/oz (front-month COMEX futures), i.e. ounces of gold one "
               "SPY share buys. Rising = stocks beating gold; falling = gold beating stocks, even when SPY "
               "is up in dollars. SPY is dividend-adjusted (yfinance auto_adjust), so this is total-return "
               "SPY vs gold.")

    # Cross-asset correlation matrix - correlations of daily CHANGES (not levels: levels of
    # trending series correlate spuriously). Prices -> % returns; yields -> bps changes; vol
    # indices -> point changes. Everything is aligned to SPY's trading calendar first (BTC trades
    # weekends, FRED yields skip bond-market holidays), forward-filling each series' last value.
    st.markdown('<div class="section-header">Cross-Asset Correlation Matrix</div>', unsafe_allow_html=True)
    corr_win = int(st.number_input("Correlation matrix window (trading days, ending at the date range's end)",
                                   min_value=10, max_value=2500, value=63, step=5, key="corr_matrix_window",
                                   help="21 ≈ 1M, 63 ≈ 3M, 126 ≈ 6M, 252 ≈ 1Y, 756 ≈ 3Y. History starts 2015, "
                                        "so ~2,900 days is the most available."))
    corr_win_label = f"{corr_win}D"
    level_cols = {}
    for df_c, src_col, name in [(spy_full, "SPY", "SPY"), (y2_full, "2Y Yield", "2Y Yield"),
                                (y10_full, "10Y Yield", "10Y Yield"), (y30_full, "30Y Yield", "30Y Yield"),
                                (corr_extra_full["BZ=F"], "Brent", "Brent"), (gold_full, "Gold", "Gold"),
                                (dxy_full, "DXY", "DXY"), (corr_extra_full["BTC-USD"], "BTC", "BTC"),
                                (vix_full, "VIX", "VIX"), (corr_extra_full["^MOVE"], "MOVE", "MOVE")]:
        if not df_c.empty and src_col in df_c:
            level_cols[name] = df_c[src_col]
    fig_cm = go.Figure()
    corr_matrix = pd.DataFrame()
    if "SPY" in level_cols and len(level_cols) > 1:
        levels = pd.DataFrame(level_cols)
        levels.index = pd.to_datetime(levels.index)
        levels = levels.sort_index().ffill().reindex(level_cols["SPY"].dropna().index)
        levels = levels[levels.index <= pd.Timestamp(END)]
        changes = pd.DataFrame(index=levels.index)
        for name in levels.columns:
            if name in ("2Y Yield", "10Y Yield", "30Y Yield"):
                changes[name] = levels[name].diff() * 100            # bps
            elif name in ("VIX", "MOVE"):
                changes[name] = levels[name].diff()                  # vol points
            else:
                changes[name] = levels[name].pct_change(fill_method=None) * 100  # % return
        window = changes.dropna(how="all").tail(corr_win)
        corr_matrix = window.corr(min_periods=max(10, corr_win // 2)).round(2)
        n_obs = window.notna().astype(int).T.dot(window.notna().astype(int))
        names = list(corr_matrix.columns)
        fig_cm.add_trace(go.Heatmap(
            z=corr_matrix.values, x=names, y=names, zmin=-1, zmax=1,
            colorscale=[[0, "#ef5350"], [0.5, "#161b26"], [1, "#26a69a"]],
            text=corr_matrix.map(lambda v: "" if pd.isna(v) else f"{v:+.2f}").values,
            texttemplate="%{text}", textfont=dict(size=12),
            customdata=n_obs.reindex(index=names, columns=names).values,
            hovertemplate="%{y} vs %{x}<br>Correlation: %{z:.2f}<br>Obs: %{customdata}<extra></extra>",
            colorbar=dict(title="ρ", tickvals=[-1, -0.5, 0, 0.5, 1])))
        win_start = window.index.min().strftime("%Y-%m-%d") if not window.empty else "?"
        win_end = window.index.max().strftime("%Y-%m-%d") if not window.empty else "?"
        fig_cm.update_layout(**base_layout(f"Correlation of Daily Changes — {corr_win} Trading Days ({win_start} to {win_end})", height=600))
        fig_cm.update_yaxes(autorange="reversed", showgrid=False)
        fig_cm.update_xaxes(side="bottom", showgrid=False)
    st.plotly_chart(fig_cm, use_container_width=True, key="chart_cross_asset_corr_matrix")
    csv_download(corr_matrix, f"cross_asset_correlation_{corr_win_label}")
    st.caption("Correlations of daily changes over the selected window: % returns for SPY, Brent, Gold, DXY "
               "and BTC; bps changes for the 2Y/10Y/30Y Treasury yields; point changes for VIX and MOVE (the ICE "
               "BofA MOVE index - implied volatility of Treasuries, i.e. the bond market's VIX). Yield signs are "
               "the reverse of bond-price signs: SPY vs 10Y yield < 0 means stocks fall when yields rise, i.e. "
               "stocks and bond PRICES move together - the same thing as a positive SPY/TLT correlation above. "
               "BTC's weekend moves are folded into the next trading day.")

    # ── S&P 500 breadth: % of members above their 20/50/200D MAs + washout-thrust signal ─────
    st.markdown('<div class="section-header">S&P 500 Breadth — % of Members Above Moving Average</div>',
                unsafe_allow_html=True)
    br_c1, br_c2, _ = st.columns([1, 1, 3])
    br_os = br_c1.number_input("Oversold below (20D breadth %)", 5, 50, 20, 5, key="breadth_oversold")
    br_tr = br_c2.number_input("Signal when it recovers through", 10, 60, 25, 5, key="breadth_trigger")
    try:
        with st.spinner("Loading S&P 500 constituents (first load ~1 min)…"):
            breadth = get_sp500_breadth(MARKETS_HIST_START)
    except Exception as e:
        breadth = pd.DataFrame()
        st.warning(f"S&P 500 breadth unavailable: {e}")
    spx_br = bottom_idx_full.get("^GSPC", pd.DataFrame())
    if not breadth.empty and not spx_br.empty:
        spx_s = spx_br.iloc[:, 0].reindex(breadth.index, method="ffill", limit=3)
        br_sig = breadth_thrust_signals(breadth["pct20"], br_os, br_tr)
        # Forward SPX returns after each signal vs the unconditional base rate (full history)
        fwd_rows, horizons = [], (5, 21, 63)
        for d in br_sig:
            i = spx_s.index.get_loc(d)
            row = {"Date": d.date(), "20D breadth %": round(breadth["pct20"].iloc[i], 1),
                   "SPX": round(spx_s.iloc[i], 1)}
            for h in horizons:
                row[f"{h}D %"] = (spx_s.iloc[i + h] / spx_s.iloc[i] - 1) * 100 if i + h < len(spx_s) else np.nan
            fwd_rows.append(row)
        br_fwd = pd.DataFrame(fwd_rows)
        base_fwd = {h: (spx_s.shift(-h) / spx_s - 1) * 100 for h in horizons}

        last = breadth.iloc[-1]
        prev5 = breadth.iloc[-6] if len(breadth) > 5 else last
        last_sig = f"{br_sig[-1]:%d %b %Y}" if len(br_sig) else "none since 2015"
        mcols = st.columns(4)
        for col, n in zip(mcols, BREADTH_WINDOWS):
            v, dv = last[f"pct{n}"], last[f"pct{n}"] - prev5[f"pct{n}"]
            cls = "negative" if v < br_os else ("positive" if v > 70 else "neutral")
            with col:
                st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-label">% above {n}D MA</div>
                  <div class="metric-value {cls}">{v:.1f}%</div>
                  <div class="metric-delta {'positive' if dv >= 0 else 'negative'}">{dv:+.1f} pts vs 5 sessions ago</div>
                  <div class="metric-asof">as of {breadth.index[-1]:%d %b %Y} · {int(last['members'])} members</div>
                </div>""", unsafe_allow_html=True)
        recent = len(br_sig) and (breadth.index[-1] - br_sig[-1]).days <= 10
        with mcols[3]:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">Washout thrust signal</div>
              <div class="metric-value {'positive' if recent else 'neutral'}">{'FIRED' if recent else 'OFF'}</div>
              <div class="metric-delta neutral">20D breadth &lt; {br_os} then back above {br_tr}</div>
              <div class="metric-asof">last fired {last_sig}</div>
            </div>""", unsafe_allow_html=True)

        bc = breadth[(breadth.index >= START) & (breadth.index <= END)]
        sc = spx_s.reindex(bc.index)
        fig_br = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.04)
        fig_br.add_trace(go.Scatter(x=sc.index, y=sc, name="S&P 500", line=dict(color="#90a4d4", width=1.4),
                                    hovertemplate="%{x|%Y-%m-%d}<br>S&P 500: %{y:,.0f}<extra></extra>"), row=1, col=1)
        sig_in = br_sig[(br_sig >= bc.index.min()) & (br_sig <= bc.index.max())] if not bc.empty else br_sig[:0]
        for d in sig_in:
            fig_br.add_vline(x=d, line=dict(color="rgba(38,166,154,0.55)", width=2))
        if len(sig_in):
            fig_br.add_trace(go.Scatter(x=sig_in, y=sc.reindex(sig_in), mode="markers", name="Thrust signal",
                                        marker=dict(symbol="triangle-up", size=11, color="#26a69a",
                                                    line=dict(color="#e0e0e0", width=1)),
                                        hovertemplate="%{x|%Y-%m-%d} signal<extra></extra>"), row=1, col=1)
        for n, color in zip(BREADTH_WINDOWS, ("#42a5f5", "#ff9800", "#ab47bc")):
            fig_br.add_trace(go.Scatter(x=bc.index, y=bc[f"pct{n}"], name=f"% > {n}D MA",
                                        line=dict(color=color, width=1.6 if n == 20 else 1.2),
                                        hovertemplate="%{x|%Y-%m-%d}: %{y:.1f}%<extra>" + f"{n}D</extra>"),
                             row=2, col=1)
        for lvl, dash in ((br_os, "dot"), (br_tr, "dash"), (80, "dot")):
            fig_br.add_shape(type="line", xref="x2 domain", x0=0, x1=1, yref="y2", y0=lvl, y1=lvl,
                             line=dict(color="#8a94a6", width=1, dash=dash))
        fig_br.update_layout(template=TEMPLATE, paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG, height=560,
                             margin=dict(l=10, r=10, t=90, b=30), hovermode="x unified",
                             title=dict(text="S&P 500 vs Breadth (green lines = washout thrust signals)", y=0.98),
                             legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0))
        fig_br.update_yaxes(gridcolor=GRID_COLOR)
        fig_br.update_yaxes(range=[0, 100], title_text="% of members", row=2, col=1)
        fig_br.update_xaxes(gridcolor=GRID_COLOR)
        st.plotly_chart(fig_br, use_container_width=True, key="chart_sp500_breadth")

        if not br_fwd.empty:
            summ = []
            for h in horizons:
                v = br_fwd[f"{h}D %"].dropna()
                b = base_fwd[h].dropna()
                summ.append({"Horizon": f"{h} trading days", "Signals": len(v),
                             "% higher": round((v > 0).mean() * 100), "Base % higher": round((b > 0).mean() * 100),
                             "Mean %": round(v.mean(), 2), "Base mean %": round(b.mean(), 2),
                             "Median %": round(v.median(), 2), "Worst %": round(v.min(), 2)})
            s1, s2 = st.columns([1, 1])
            with s1:
                st.markdown("**S&P 500 after signals vs any day (since 2015)**")
                st.dataframe(pd.DataFrame(summ), hide_index=True, use_container_width=True)
            with s2:
                st.markdown("**Recent signals**")
                st.dataframe(br_fwd.tail(10).iloc[::-1].round(2), hide_index=True, use_container_width=True)
            csv_download(breadth.round(2), "sp500_breadth")
        st.caption("Breadth = share of S&P 500 members closing above their own 20/50/200-day moving average, "
                   "computed from every constituent's daily close. Uses today's member list, so older history "
                   "has survivorship bias (stocks dropped from the index are missing). Signal = 20D breadth drops "
                   f"below {br_os}%, then closes back above {br_tr}% within 10 sessions (repeats within 20 days "
                   "ignored). It marks a washout being absorbed, not the exact low: over the next 5 days SPX does "
                   "no better than a random day (often a retest), the edge shows at 21 days, and in a bear market (2018, 2022) the bounce can fail and breadth wash out again.")

    # Index levels, 1M/3M/1Y returns, and z-scores - returns use the same fixed trailing
    # windows as the z-scores (not the global date-range slider), so the two charts stay
    # directly comparable row-for-row and both are labeled unambiguously by period.
    st.markdown('<div class="section-header">Index Levels & Z-Scores</div>', unsafe_allow_html=True)
    idx_rows, idx_z_rows = [], []
    for t, name in MARKET_INDICES.items():
        full = idx_full[t]
        if full.empty:
            continue
        ret = calculate_period_returns(full[name])
        idx_rows.append({"Index": name, "Level": full[name].iloc[-1], **{f"{k} Return %": v for k, v in ret.items()}})
        z = calculate_price_zscores(full[name])
        idx_z_rows.append({"Index": name, **{f"{k} Z-Score": v for k, v in z.items()}})
    idx_df = pd.DataFrame(idx_rows).sort_values("1M Return %").round(3)
    idx_z_df = pd.DataFrame(idx_z_rows)
    if not idx_z_df.empty:
        # Match the returns chart's row order (not its own z-score sort) so both bar charts
        # place the same index on the same y-level - otherwise "row-for-row comparable" is false.
        idx_z_df = idx_z_df.set_index("Index").reindex(idx_df["Index"]).reset_index().round(3)

    fig_idx_ret = go.Figure()
    for label, color in [("1M Return %", "#42a5f5"), ("3M Return %", "#ab47bc"), ("1Y Return %", "#ff9800")]:
        fig_idx_ret.add_trace(go.Bar(x=idx_df[label], y=idx_df["Index"], name=label,
                                     orientation="h", marker_color=color))
    fig_idx_ret.add_vline(x=0, line_dash="dot", line_color="#555")
    fig_idx_ret.update_layout(**base_layout("Index Returns — 1M / 3M / 1Y (%)", height=300))
    fig_idx_ret.update_layout(barmode="group")
    fig_idx_ret.update_xaxes(ticksuffix="%")

    fig_idx_z = go.Figure()
    for label, color in [("1M Z-Score", "#42a5f5"), ("3M Z-Score", "#ab47bc"), ("1Y Z-Score", "#ff9800")]:
        fig_idx_z.add_trace(go.Bar(x=idx_z_df[label], y=idx_z_df["Index"], name=label,
                                   orientation="h", marker_color=color))
    fig_idx_z.add_vline(x=0, line_dash="dot", line_color="#555")
    fig_idx_z.update_layout(**base_layout("Index Price Z-Scores (vs Own Trailing History)", height=300))
    fig_idx_z.update_layout(barmode="group")

    render_two_col([
        ("Index Returns", fig_idx_ret, idx_df),
        ("Index Z-Scores", fig_idx_z, idx_z_df),
    ])

    # Sector rotation + z-scores - same 1M/3M/1Y treatment as the index chart above.
    st.markdown('<div class="section-header">Sector Rotation & Z-Scores</div>', unsafe_allow_html=True)
    sec_rows, sec_z_rows = [], []
    for t, name in SECTOR_ETFS.items():
        full = sector_full[t]
        if full.empty:
            continue
        ret = calculate_period_returns(full[name])
        sec_rows.append({"Sector": name, **{f"{k} Return %": v for k, v in ret.items()}})
        z = calculate_price_zscores(full[name])
        sec_z_rows.append({"Sector": name, **{f"{k} Z-Score": v for k, v in z.items()}})
    if not spy_full.empty:
        spy_ret = calculate_period_returns(spy_full["SPY"])
        sec_rows.append({"Sector": "S&P 500 (SPY)", **{f"{k} Return %": v for k, v in spy_ret.items()}})
        spy_z = calculate_price_zscores(spy_full["SPY"])
        sec_z_rows.append({"Sector": "S&P 500 (SPY)", **{f"{k} Z-Score": v for k, v in spy_z.items()}})
    sec_df = pd.DataFrame(sec_rows).sort_values("1M Return %").round(3)
    sec_z_df = pd.DataFrame(sec_z_rows)
    if not sec_z_df.empty:
        # Match the returns chart's row order (not its own z-score sort) so both bar charts
        # place the same sector on the same y-level.
        sec_z_df = sec_z_df.set_index("Sector").reindex(sec_df["Sector"]).reset_index().round(3)

    fig_sec_ret = go.Figure()
    for label, color in [("1M Return %", "#42a5f5"), ("3M Return %", "#ab47bc"), ("1Y Return %", "#ff9800")]:
        fig_sec_ret.add_trace(go.Bar(x=sec_df[label], y=sec_df["Sector"], name=label,
                                     orientation="h", marker_color=color))
    fig_sec_ret.add_vline(x=0, line_dash="dot", line_color="#555")
    fig_sec_ret.update_layout(**base_layout("Sector Returns — 1M / 3M / 1Y (%)", height=420))
    fig_sec_ret.update_layout(barmode="group")
    fig_sec_ret.update_xaxes(ticksuffix="%")

    fig_sec_z = go.Figure()
    for label, color in [("1M Z-Score", "#42a5f5"), ("3M Z-Score", "#ab47bc"), ("1Y Z-Score", "#ff9800")]:
        fig_sec_z.add_trace(go.Bar(x=sec_z_df[label], y=sec_z_df["Sector"], name=label,
                                   orientation="h", marker_color=color))
    fig_sec_z.add_vline(x=0, line_dash="dot", line_color="#555")
    fig_sec_z.update_layout(**base_layout("Sector Price Z-Scores (vs Own Trailing History)", height=420))
    fig_sec_z.update_layout(barmode="group")

    render_two_col([
        ("Sector Returns", fig_sec_ret, sec_df),
        ("Sector Z-Scores", fig_sec_z, sec_z_df),
    ])

    # VIX level
    fig_vix = go.Figure()
    vix_clipped = _clip_mkt(vix_full)
    vix_inversions = 0
    if not vix_clipped.empty:
        vix_z = pd.Series(_z1y(vix_full["VIX"]), index=vix_full.index).reindex(vix_clipped.index)
        # VIX / VIX3M: > 1 = backwardation (near-term fear priced above 3-month), NaN before VIX3M history
        term_ratio = (vix_clipped["VIX"] / vix3m_hist.reindex(vix_clipped.index, method="ffill", limit=3)
                      if not vix3m_hist.empty else pd.Series(np.nan, index=vix_clipped.index))
        # trailing-1Y z of the ratio, computed on full history so the first visible year isn't blank
        if not vix3m_hist.empty:
            term_full = (vix_full["VIX"] / vix3m_hist.reindex(vix_full.index, method="ffill", limit=3)).dropna()
            term_z = pd.Series(_z1y(term_full), index=term_full.index).reindex(vix_clipped.index)
        else:
            term_z = pd.Series(np.nan, index=vix_clipped.index)
        fig_vix.add_trace(go.Scatter(
            x=vix_clipped.index, y=vix_clipped["VIX"], name="VIX",
            line=dict(color="#ef5350"), fill="tozeroy", fillcolor="rgba(239,83,80,0.12)",
            customdata=np.c_[vix_z.values, term_ratio.values, term_z.values],
            hovertemplate="%{x|%Y-%m-%d}<br>VIX: %{y:.1f}<br>Z (1Y): %{customdata[0]:.2f}"
                          "<br>VIX/VIX3M: %{customdata[1]:.2f} (Z 1Y: %{customdata[2]:.2f})<extra></extra>"))
        inv = term_ratio > 1
        if inv.any():
            # one band per run of consecutive inverted days, extended to the next trading day so 1-day runs show
            run_id = (inv != inv.shift()).cumsum()[inv]
            dates = vix_clipped.index
            for _, run in run_id.groupby(run_id):
                end_pos = min(dates.get_loc(run.index[-1]) + 1, len(dates) - 1)
                fig_vix.add_vrect(x0=run.index[0], x1=dates[end_pos], fillcolor="rgba(255,152,0,0.28)",
                                  layer="below", line_width=0)
            vix_inversions = int(run_id.nunique())
            fig_vix.add_trace(go.Scatter(
                x=vix_clipped.index[inv], y=vix_clipped["VIX"][inv], name="VIX > VIX3M (backwardation)",
                mode="markers", marker=dict(color="#ff9800", size=5),
                customdata=np.c_[term_ratio[inv].values, term_z[inv].values],
                hovertemplate="%{x|%Y-%m-%d}<br>VIX: %{y:.1f}<br><b>VIX/VIX3M: %{customdata[0]:.2f}</b>"
                              " - backwardation (Z 1Y: %{customdata[1]:.2f})<extra></extra>"))
        if term_ratio.notna().any():
            fig_vix.add_trace(go.Scatter(
                x=vix_clipped.index, y=term_ratio, name="VIX / VIX3M (right axis)", yaxis="y2",
                line=dict(color="#4fc3f7", width=1), customdata=term_z.values,
                hovertemplate="%{x|%Y-%m-%d}<br>VIX/VIX3M: %{y:.2f}<br>Z (1Y): %{customdata:.2f}<extra></extra>"))
            fig_vix.add_shape(type="line", xref="paper", x0=0, x1=1, yref="y2", y0=1, y1=1,
                              line=dict(dash="dot", color="#4fc3f7", width=1), opacity=0.6)
    fig_vix.update_layout(**dual_axis_layout("VIX (Implied Volatility) · orange = VIX > VIX3M", "VIX", "VIX / VIX3M"))
    fig_vix.update_layout(yaxis2=dict(showgrid=False, tickformat=".2f"))
    add_recessions(fig_vix, recessions)

    # VIX term structure - snapshot only (see note above on why no history exists for these two)
    fig_vix_term = go.Figure()
    vix_now = vix_full["VIX"].iloc[-1] if not vix_full.empty else None
    term_labels, term_vals = [], []
    for lbl, val in [("9D", vix9d_now), ("30D (VIX)", vix_now), ("3M", vix3m_now)]:
        if val is not None:
            term_labels.append(lbl); term_vals.append(val)
    if term_labels:
        fig_vix_term.add_trace(go.Bar(x=term_labels, y=term_vals, marker_color="#ef5350",
                                      hovertemplate="%{x}: %{y:.1f}<extra></extra>"))
    fig_vix_term.update_layout(**base_layout("VIX Term Structure (Snapshot Only)", height=420))

    render_two_col([
        ("VIX", fig_vix, vix_clipped),
        ("VIX Term Structure", fig_vix_term, pd.DataFrame({"Tenor": term_labels, "VIX": term_vals})),
    ])
    st.caption("VIX chart: orange bands mark days VIX closed above VIX3M (term structure in backwardation; "
               f"{vix_inversions} separate runs in the selected range) - hover any day for the VIX/VIX3M ratio and its trailing-1Y z-score. "
               "VIX3M history comes from the Cboe CDN (since 2009-09). The VIX Term Structure bar chart is "
               "a current snapshot: yfinance only ever returns the single latest value for ^VIX9D and ^VIX3M.")

    # ── Bottom-signal tracker (see BOTTOM_SIGNALS for the backtest behind it) ──────────────
    st.markdown('<div class="section-header">Bottom-Signal Tracker</div>', unsafe_allow_html=True)
    bs_name = st.radio("Index", list(BOTTOM_SIGNAL_INDICES.values()), horizontal=True, key="bottom_idx",
                       label_visibility="collapsed")
    bs_tkr = {v: k for k, v in BOTTOM_SIGNAL_INDICES.items()}[bs_name]
    bs_px = bottom_idx_full.get(bs_tkr, pd.DataFrame())
    bs_move = corr_extra_full.get("^MOVE", pd.DataFrame())
    if bs_px.empty or vix_full.empty:
        st.info("Bottom-signal tracker unavailable: index or VIX history failed to load.")
    else:
        bs = compute_bottom_signals(bs_px.iloc[:, 0], vix_full["VIX"], vix3m_hist,
                                    bs_move.iloc[:, 0] if not bs_move.empty else pd.Series(dtype=float))
        bs_last, bs_asof = bs.iloc[-1], bs.index[-1]
        n_act = int(bs_last["score"])
        cn, c5, c21, cb, cw = BOTTOM_CONFLUENCE_STATS[bs_name]
        act_cls = "positive" if n_act >= 3 else "neutral"
        st.markdown(f"""
        <div class="metric-card" style="text-align:left">
          <div class="metric-label">{bs_name} · signals active in the last 5 trading days · as of {bs_asof:%d %b %Y}</div>
          <div class="metric-value {act_cls}">{n_act} of 4</div>
          <div class="metric-delta neutral">When 3+ were active together (since 2006): {bs_name} higher 21 trading days later
            <b>{c21}%</b> of the time (n {cn}, base {cb}%), but only {c5}% after 5 days, and the worst 21D outcome was {cw:+.1f}%.
            Read it as "a low is forming within weeks", not "today is the low".</div>
        </div>""", unsafe_allow_html=True)

        def _fmt_last(k):
            hits = bs.index[bs[k]]
            return f"{hits[-1]:%d %b %Y}" if len(hits) else "not since 2015"

        readings = {
            "move": (f"MOVE {bs_last['move_lvl']:.0f} · {bs_last['move_pct']:.0f}th pct of 1Y (needs ≥ 90)"
                     if pd.notna(bs_last["move_pct"]) else "MOVE n/a"),
            "pullback": (f"RSI14 {bs_last['rsi14']:.1f} (needs < 35) · {(bs_last['px'] / bs_last['ma200'] - 1) * 100:+.1f}% "
                         "vs 200D (needs > 0)"),
            "vixfade": (f"VIX {bs_last['vix_chg']:+.1f}% today (needs ≤ −10%) · "
                        f"prior day {bs_last['vix_prev_vs_avg']:+.0f}% vs 20D avg (needs ≥ +25%)"),
            "low_inv": (f"{(bs_last['px'] / bs_last['lo20'] - 1) * 100:+.1f}% above 20D low · "
                        f"VIX/VIX3M {bs_last['term']:.2f} (needs > 1)"),
        }
        bs_cols = st.columns(4)
        for col, (k, label) in zip(bs_cols, BOTTOM_SIGNALS.items()):
            hit, base, n, since, med = BOTTOM_SIGNAL_STATS[bs_name][k]
            if bs_last[k]:
                status, cls = "FIRING TODAY", "positive"
            elif bs_last[f"{k}_recent"]:
                status, cls = "ACTIVE (last 5D)", "positive"
            else:
                status, cls = "OFF", "neutral"
            with col:
                st.markdown(f"""
                <div class="metric-card" style="min-height:190px">
                  <div class="metric-label">{label}</div>
                  <div class="metric-value {cls}">{status}</div>
                  <div class="metric-delta neutral">{readings[k]}</div>
                  <div class="metric-z"><span class="neutral">{hit}% up after 21D vs {base}% base · n {n} since {since} · median {med:+.1f}%</span></div>
                  <div class="metric-asof">last fired {_fmt_last(k)}</div>
                </div>""", unsafe_allow_html=True)

        # Chart: index with 3+-active stretches shaded and confluence triggers marked; score below.
        bs_trig = bottom_confluence_triggers(bs)
        bs_c = bs[(bs.index >= START) & (bs.index <= END)]
        fig_bs = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
        fig_bs.add_trace(go.Scatter(x=bs_c.index, y=bs_c["px"], name=bs_name, line=dict(color="#90a4d4", width=1.4),
                                    customdata=bs_c["score"],
                                    hovertemplate="%{x|%Y-%m-%d}<br>" + bs_name + ": %{y:,.0f}<br>Active: %{customdata} of 4<extra></extra>"),
                         row=1, col=1)
        hot = bs_c["score"] >= 3
        if hot.any():
            run_id = (hot != hot.shift()).cumsum()[hot]
            dates = bs_c.index
            for _, run in bs_c[hot].groupby(run_id):
                end_pos = min(dates.get_loc(run.index[-1]) + 1, len(dates) - 1)
                fig_bs.add_vrect(x0=run.index[0], x1=dates[end_pos], fillcolor="rgba(38,166,154,0.22)",
                                 line_width=0, layer="below", row=1, col=1)
        if not bs_trig.empty:
            td = pd.to_datetime(bs_trig["Date"])
            sel = (td >= START) & (td <= END)
            fig_bs.add_trace(go.Scatter(
                x=td[sel], y=bs_trig.loc[sel, "Close"], mode="markers", name="3+ active (trigger)",
                marker=dict(symbol="triangle-up", size=11, color="#26a69a", line=dict(color="#e0e0e0", width=1)),
                customdata=bs_trig.loc[sel, ["21D %", "21D trough %"]].values,
                hovertemplate="%{x|%Y-%m-%d} trigger<br>21D: %{customdata[0]:+.1f}%<br>21D trough: %{customdata[1]:+.1f}%<extra></extra>"),
                row=1, col=1)
        fig_bs.add_trace(go.Scatter(x=bs_c.index, y=bs_c["score"], name="Signals active (5D)", mode="lines",
                                    line=dict(color="#26a69a", width=1, shape="hv"), fill="tozeroy",
                                    fillcolor="rgba(38,166,154,0.35)",
                                    hovertemplate="%{x|%Y-%m-%d}: %{y} of 4<extra></extra>"), row=2, col=1)
        fig_bs.add_shape(type="line", xref="x2 domain", x0=0, x1=1, yref="y2", y0=3, y1=3,
                         line=dict(color="#8a94a6", width=1, dash="dot"))
        fig_bs.update_layout(template=TEMPLATE, paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG, height=520,
                             margin=dict(l=10, r=10, t=50, b=30),
                             title=f"{bs_name} · green = 3+ bottom signals active in a 5-day window",
                             legend=dict(orientation="h", y=-0.08, yanchor="top"))
        fig_bs.update_yaxes(range=[0, 4.2], dtick=1, row=2, col=1, title_text="Active")
        fig_bs.update_xaxes(gridcolor=GRID_COLOR)
        fig_bs.update_yaxes(gridcolor=GRID_COLOR)
        st.plotly_chart(fig_bs, use_container_width=True, key="chart_bottom_signals")

        with st.expander(f"Every 3+ trigger on {bs_name} since 2015 (forward returns from the trigger close)"):
            if bs_trig.empty:
                st.write("No triggers in the loaded history.")
            else:
                # Pre-formatted strings: st.dataframe ignores the Styler's na_rep and shows "None"
                bs_show = bs_trig.iloc[::-1].copy()
                for c in [c for c in bs_show.columns if c.endswith("%")]:
                    bs_show[c] = bs_show[c].map(lambda v: "pending" if pd.isna(v) else f"{v:+.1f}")
                bs_show["Close"] = bs_show["Close"].map("{:,.1f}".format)
                st.dataframe(bs_show, use_container_width=True, hide_index=True)
        st.caption("Four bottom signals that beat their own base rate on both SPX and NDX and in both halves of "
                   "their history, out of 28 tested back to 1985 (trigger = first day after 10 quiet days; hit = "
                   "index higher 21 trading days later). No overbought/top signal passed the same test - stretched, "
                   "calm markets usually kept rising - so none is shown. Hit rates are on daily closes with no costs; "
                   "samples are 40-70 independent triggers, so treat them as odds, not certainties. Live readings use "
                   "yfinance (index, VIX, MOVE) and Cboe (VIX3M); history loaded since 2015.")

    # Dollar Index - with 200D/200W moving averages
    fig_dxy = go.Figure()
    dxy_clipped = _clip_mkt(dxy_full)
    if not dxy_clipped.empty:
        dxy_z = pd.Series(_z1y(dxy_full["DXY"]), index=dxy_full.index).reindex(dxy_clipped.index)
        fig_dxy.add_trace(go.Scatter(
            x=dxy_clipped.index, y=dxy_clipped["DXY"], name="DXY", line=dict(color="#90a4d4"),
            customdata=dxy_z.values,
            hovertemplate="%{x|%Y-%m-%d}<br>DXY: %{y:.2f}<br>Z (1Y): %{customdata:.2f}<extra></extra>"))
    add_ma_overlays(fig_dxy, dxy_full, "DXY", START, END)
    fig_dxy.update_layout(**base_layout("US Dollar Index (DXY)"))
    add_recessions(fig_dxy, recessions)

    # Gold + 2Y/10Y/30Y Yields - 4-panel grid (same layout pattern as the JOLTS 2x2 grid in the
    # Labour Market tab), each with 200D/200W moving averages.
    fig_gold = make_subplots(rows=2, cols=2,
                             subplot_titles=("Gold ($/oz)", "2Y Yield (%)", "10Y Yield (%)", "30Y Yield (%)"),
                             shared_xaxes=False, vertical_spacing=0.15)
    gold_clipped = _clip_mkt(gold_full)
    y2_clipped  = _clip_mkt(y2_full)
    y10_clipped = _clip_mkt(y10_full)
    y30_clipped = _clip_mkt(y30_full)
    for (df_full, df_clipped, col_name, label, color), (row, col) in zip(
        [(gold_full, gold_clipped, "Gold",      "Gold",      "#eda100"),
         (y2_full,   y2_clipped,   "2Y Yield",  "2Y Yield",  "#42a5f5"),
         (y10_full,  y10_clipped,  "10Y Yield", "10Y Yield", "#ef5350"),
         (y30_full,  y30_clipped,  "30Y Yield", "30Y Yield", "#ab47bc")],
        [(1, 1), (1, 2), (2, 1), (2, 2)]
    ):
        if not df_clipped.empty:
            gold_fmt = "$%{y:,.0f}" if col_name == "Gold" else "%{y:.2f}%"
            gold_z = pd.Series(_z1y(df_full[col_name]), index=df_full.index).reindex(df_clipped.index)
            fig_gold.add_trace(go.Scatter(
                x=df_clipped.index, y=df_clipped[col_name], name=label, line=dict(color=color),
                customdata=gold_z.values,
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>{label}: {gold_fmt}<br>Z (1Y): %{{customdata:.2f}}<extra></extra>"
            ), row=row, col=col)
        add_ma_overlays(fig_gold, df_full, col_name, START, END, row=row, col=col)
    fig_gold.update_layout(template=TEMPLATE, paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
                           height=560, margin=dict(l=10, r=10, t=50, b=30), showlegend=False)
    fig_gold.update_xaxes(gridcolor=GRID_COLOR)
    fig_gold.update_yaxes(gridcolor=GRID_COLOR)
    add_recessions(fig_gold, recessions, rows=[1, 1, 2, 2], cols=[1, 2, 1, 2])

    render_two_col([
        ("Dollar Index (DXY)", fig_dxy, dxy_clipped),
        ("Gold & Treasury Yields", fig_gold, pd.concat([gold_clipped, y2_clipped, y10_clipped, y30_clipped], axis=1)),
    ])


# ════════════════════════════════════════════════════════════════════════════════
# TAB 8 — Fiscal Policy & Government Spending
# ════════════════════════════════════════════════════════════════════════════════
with tabs[7]:
    st.header("Fiscal Policy & Government Spending")
    st.caption("US Treasury Fiscal Data API — Daily Treasury Statement, Debt Subject to Limit, "
               "Monthly Treasury Statement.")

    with st.spinner("Loading fiscal data…"):
        tga             = get_tga_balance(START, END)
        rrp_vol         = fetch("RRPONTSYD", "ON RRP (Billion $)", START, END)
        debt_limit      = get_debt_subject_to_limit(START, END)
        mts_monthly     = get_mts_monthly()

    # TGA & RRP — two separate single-axis charts rather than one dual-axis chart: same
    # "where are reserves going" story, but each series keeps its own honest scale.
    fig_tga = go.Figure()
    if not tga.empty:
        fig_tga.add_trace(go.Scatter(x=tga.index, y=tga["TGA Balance (Billion $)"], name="TGA Balance",
                                      line=dict(color="#42a5f5"), fill="tozeroy", fillcolor="rgba(66,165,245,0.12)"))
    fig_tga.update_layout(**base_layout("Treasury General Account Balance"))
    fig_tga.update_yaxes(ticksuffix="B")
    add_recessions(fig_tga, recessions)

    fig_rrp = go.Figure()
    if not rrp_vol.empty:
        fig_rrp.add_trace(go.Scatter(x=rrp_vol.index, y=rrp_vol["ON RRP (Billion $)"], name="ON RRP",
                                      line=dict(color="#ab47bc"), fill="tozeroy", fillcolor="rgba(171,71,188,0.12)"))
    fig_rrp.update_layout(**base_layout("ON RRP Usage"))
    fig_rrp.update_yaxes(ticksuffix="B")
    add_recessions(fig_rrp, recessions)

    # Debt ceiling
    fig_debt = go.Figure()
    if not debt_limit.empty:
        fig_debt.add_trace(go.Scatter(x=debt_limit.index, y=debt_limit["Debt Subject to Limit ($T)"],
                                       name="Debt Subject to Limit", line=dict(color="#42a5f5")))
        fig_debt.add_trace(go.Scatter(x=debt_limit.index, y=debt_limit["Statutory Limit ($T)"],
                                       name="Statutory Limit", line=dict(color="#eda100", dash="dash")))
    fig_debt.update_layout(**base_layout("Debt Subject to Limit vs. Statutory Limit"))
    fig_debt.update_yaxes(ticksuffix="T")
    add_recessions(fig_debt, recessions)

    # Monthly budget — receipts up, outlays down, net as the line. Treasury's own
    # current_month_dfct_sur_amt is signed positive=deficit/negative=surplus (the opposite of
    # receipts-minus-outlays) - confirmed live (e.g. a $27B surplus month reports as -27B). Negating
    # it here makes the line read the same direction as the bars: positive when the green (receipts)
    # bar is taller than the red (outlays) bar, matching receipts - outlays exactly.
    fig_mts = go.Figure()
    if not mts_monthly.empty:
        fig_mts.add_trace(go.Bar(x=mts_monthly["Period"], y=mts_monthly["current_month_gross_rcpt_amt"],
                                  name="Receipts", marker_color="#26a69a"))
        fig_mts.add_trace(go.Bar(x=mts_monthly["Period"], y=-mts_monthly["current_month_gross_outly_amt"],
                                  name="Outlays", marker_color="#ef5350"))
        fig_mts.add_trace(go.Scatter(x=mts_monthly["Period"], y=-mts_monthly["current_month_dfct_sur_amt"],
                                      name="Net (Receipts − Outlays)", line=dict(color="#e0e0e0", width=2)))
    fig_mts.update_layout(**base_layout("Monthly Receipts, Outlays & Net (Billion $)"))
    fig_mts.update_layout(barmode="relative")

    fiscal_charts = [
        ("TGA Balance", fig_tga, tga),
        ("ON RRP Usage", fig_rrp, rrp_vol),
        ("Debt Subject to Limit", fig_debt, debt_limit),
        ("Monthly Budget", fig_mts, mts_monthly),
    ]
    render_two_col(fiscal_charts)
    st.caption("Debt-ceiling chart drops rows during a suspension period — Treasury reports the statutory "
               "limit as $0 then, which means \"not currently in effect,\" not \"zero headroom\"; charting it "
               "as-is would show a fake breach.")

    # ── Spending by category (grouped, dropdown-selectable) ─────────────────────
    st.markdown('<div class="section-header">Spending by Category</div>', unsafe_allow_html=True)
    st.caption("Each option sums several DTS transaction categories that Treasury reports separately "
               "(e.g. defense pay, health and retirement are three different rows) into one program total.")

    cat_choice = st.selectbox("Spending category", list(FISCAL_SPEND_GROUPS.keys()), key="fiscal_cat_choice")
    with st.spinner(f"Loading {cat_choice} spending…"):
        cat_data = get_category_spend(tuple(FISCAL_SPEND_GROUPS[cat_choice]), "2022-01-01")

    n_cats = len(FISCAL_SPEND_GROUPS[cat_choice])
    st.caption(f"{'From' if n_cats == 1 else f'Summed from {n_cats}'} DTS categor{'y' if n_cats == 1 else 'ies'}: "
               + ", ".join(FISCAL_SPEND_GROUPS[cat_choice]))
    if cat_choice == "Defense":
        st.caption("⚠️ Treasury only reports DoD pay/health/retirement as separate line items from FY2024 "
                   "(Oct 2023) onward — before that, defense spending is bundled into a single vendor-payments "
                   "category not comparable to this grouping, so this series starts Oct 2023.")
    elif cat_choice == "Medicare":
        st.caption("⚠️ One constituent line (HHS - Other Centers for Medicare & Medicaid Services) currently "
                   "returns no rows, so this slightly understates total Medicare-related outlays.")
    elif cat_choice == "Interest on Debt":
        st.caption("⚠️ This is Treasury's cash-basis DTS category — interest actually paid out day by day — "
                   "rather than the accrual-based interest expense Treasury reports elsewhere, so it won't "
                   "match an accrual figure exactly month to month.")

    fig_cat_fytd = go.Figure()
    fig_cat_yoy = go.Figure()
    if not cat_data.empty:
        fig_cat_fytd.add_trace(go.Scatter(x=cat_data.index, y=cat_data["FYTD (Billion $)"], name=cat_choice,
                                           line=dict(color="#26a69a"), fill="tozeroy", fillcolor="rgba(38,166,154,0.12)"))
        yoy_s = cat_data["YoY %"].dropna()
        fig_cat_yoy.add_trace(go.Scatter(x=yoy_s.index, y=yoy_s, name=f"{cat_choice} YoY", line=dict(color="#ff9800")))
        fig_cat_yoy.add_hline(y=0, line_dash="dot", line_color="#555")
    fig_cat_fytd.update_layout(**base_layout(f"{cat_choice} — FYTD Cumulative Spend (Billion $)"))
    fig_cat_yoy.update_layout(**base_layout(f"{cat_choice} — YoY Change on FYTD (%)"))
    fig_cat_yoy.update_yaxes(ticksuffix="%")

    render_two_col([
        (f"{cat_choice} FYTD", fig_cat_fytd, cat_data),
        (f"{cat_choice} YoY", fig_cat_yoy, cat_data),
    ])
    st.caption("FYTD resets every October, so the October YoY reading compares one month of new-fiscal-year "
               "spend against a much larger September base and can look like a large swing — that's the "
               "reset, not a real spending spike.")

# ════════════════════════════════════════════════════════════════════════════════
# TAB 9 — Leading Indicators
# ════════════════════════════════════════════════════════════════════════════════
with tabs[8]:
    st.header("Leading Indicators")
    with st.spinner("Loading leading indicator data…"):
        cfnai        = fetch("CFNAI",     "CFNAI", START, END)
        wei          = fetch("WEI",       "Weekly Economic Index", START, END)
        rec_prob     = fetch("RECPROUSM156N","Recession Probability (12M)", START, END)
        philly_fed   = fetch("GACDFSA066MSFRBPHI", "Philly Fed Business Outlook", START, END)
        empire_state = fetch("GAFDISA066MSFRBNY","Empire State Mfg", START, END)


    # CFNAI
    fig_cfnai = go.Figure()
    if not cfnai.empty:
        cfnai_ma3 = cfnai["CFNAI"].rolling(3).mean()
        bar_colors = ["#26a69a" if v >= 0 else "#ef5350" for v in cfnai["CFNAI"].fillna(0)]
        fig_cfnai.add_trace(go.Bar(x=cfnai.index, y=cfnai["CFNAI"],
                                    marker_color=bar_colors, name="CFNAI", opacity=0.6))
        fig_cfnai.add_trace(go.Scatter(x=cfnai.index, y=cfnai_ma3,
                                        name="3M MA", line=dict(color="white", width=2)))
    fig_cfnai.add_hline(y=0, line_dash="dot", line_color="#555")
    fig_cfnai.add_hline(y=-0.7, line_dash="dot", line_color="#ef5350",
                         annotation_text="Recession threshold (-0.7)")
    fig_cfnai.update_layout(**base_layout("Chicago Fed National Activity Index (CFNAI)"))
    add_recessions(fig_cfnai, recessions)

    # WEI
    fig_wei = go.Figure()
    if not wei.empty:
        fig_wei.add_trace(go.Scatter(x=wei.index, y=wei["Weekly Economic Index"],
                                      name="WEI", line=dict(color="#90a4d4")))
        fig_wei.add_hline(y=0, line_dash="dot", line_color="#555")
    fig_wei.update_layout(**base_layout("Weekly Economic Index (WEI)"))
    add_recessions(fig_wei, recessions)

    # Recession probability
    fig_rec = go.Figure()
    if not rec_prob.empty:
        fig_rec.add_trace(go.Scatter(
            x=rec_prob.index, y=rec_prob["Recession Probability (12M)"],
            fill="tozeroy", name="Recession Probability",
            line=dict(color="#ef5350"), fillcolor="rgba(239,83,80,0.2)",
        ))
    fig_rec.add_hline(y=30, line_dash="dot", line_color="#ff9800",
                       annotation_text="30% threshold")
    fig_rec.update_layout(**base_layout("12-Month Recession Probability (Fed Model)"))
    fig_rec.update_yaxes(ticksuffix="%")
    add_recessions(fig_rec, recessions)

    # Regional Fed surveys
    fig_regional = go.Figure()
    for df_r, col, color in [(philly_fed,"Philly Fed","#42a5f5"),
                              (empire_state,"Empire State","#ff9800")]:
        if not df_r.empty:
            fig_regional.add_trace(go.Scatter(x=df_r.index, y=df_r.iloc[:,0],
                                               name=col, line=dict(color=color)))
    fig_regional.add_hline(y=0, line_dash="dot", line_color="#555")
    fig_regional.update_layout(**base_layout("Regional Fed Manufacturing Surveys"))
    add_recessions(fig_regional, recessions)

    leading_charts = [
        ("CFNAI", fig_cfnai, cfnai),
        ("Weekly Economic Index", fig_wei, wei),
        ("Recession Probability", fig_rec, rec_prob),
        ("Regional Fed Surveys", fig_regional, pd.concat([philly_fed, empire_state], axis=1)),
    ]
    render_two_col(leading_charts)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 10 — Economic Calendar
# ════════════════════════════════════════════════════════════════════════════════
with tabs[9]:
    st.header("Economic Calendar")
    st.caption("Live Investing.com economic calendar widget — US (USD) events, Medium + High importance only, "
               "times shown in GMT+8 (Singapore). Scrollable and date-navigable inside the widget itself; use "
               "its own timezone selector to switch off the default. To widen the country/importance mix, edit "
               "the countries=/importance= params below (country codes and the widget builder live at "
               "investing.com/webmaster-tools/economic-calendar).")

    # timeZone=113 is investing.com's internal id for "(GMT +8:00) Singapore" - confirmed via the
    # widget builder's own dropdown (its ids aren't the UTC offset itself: the previously-used
    # timeZone=8 actually resolves to "(GMT -4:00) Eastern Time (US & Canada)", not GMT+8).
    INVESTING_CALENDAR_SRC = ("https://sslecal2.investing.com?"
        "columns=exc_flags,exc_currency,exc_importance,exc_actual,exc_forecast,exc_previous"
        "&importance=2,3&features=datepicker,timezone&countries=5&calType=week&timeZone=113&lang=1")
    components.html(f"""
        <iframe src="{INVESTING_CALENDAR_SRC}" width="100%" height="700" frameborder="0"
                allowtransparency="true" marginwidth="0" marginheight="0"></iframe>
        <div style="font-family: Arial, Helvetica, sans-serif; text-align:right; margin-top:4px;">
            <span style="font-size: 11px; color: #888;">Real Time Economic Calendar provided by
            <a href="https://www.investing.com/" rel="nofollow" target="_blank"
               style="color:#06529D; font-weight:bold;">Investing.com</a>.</span>
        </div>
    """, height=740, scrolling=True)

st.markdown("---")
st.caption("Data: FRED (Federal Reserve Bank of St. Louis) · Shaded areas = NBER recessions · Refresh rate: 1hr cache")
