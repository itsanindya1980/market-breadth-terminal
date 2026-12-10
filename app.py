import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="Institutional Breadth & RASI Terminal",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DATA_DIR = Path("data")
STATUS_FILE = DATA_DIR / "status.json"

@st.cache_data(ttl=1800)
def load_status():
    if STATUS_FILE.exists():
        try:
            with open(STATUS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

@st.cache_data(ttl=1800)
def load_market_data(market: str):
    if market == "India NSE":
        p_file = DATA_DIR / "nse_daily.parquet"
        h_file = DATA_DIR / "nse_hierarchy.json"
    else:
        p_file = DATA_DIR / "us_daily.parquet"
        h_file = DATA_DIR / "us_hierarchy.json"

    if not p_file.exists() or not h_file.exists():
        return pd.DataFrame(), {}

    df = pd.read_parquet(p_file)
    df["date"] = pd.to_datetime(df["date"])
    with open(h_file, "r", encoding="utf-8") as f:
        hier = json.load(f)
    return df, hier

def resample_stock_df(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    if tf == "Daily":
        return df.sort_values(["symbol", "date"]).copy()

    rule = "W-FRI" if tf == "Weekly" else "ME"
    df_idx = df.set_index("date")
    agg_dict = {
        "close": "last",
        "volume": "sum",
        "traded_val_cr": "sum",
        "deliv_qty": "sum",
        "deliv_val_cr": "sum",
        "mcap_cr": "last",
    }
    res = (
        df_idx.groupby("symbol")
        .resample(rule)
        .agg(agg_dict)
        .dropna(subset=["close"])
        .reset_index()
    )
    res["deliv_pct"] = np.where(
        res["traded_val_cr"] > 0,
        (res["deliv_val_cr"] / res["traded_val_cr"]) * 100.0,
        0.0,
    )
    return res.sort_values(["symbol", "date"])

def compute_zero_calibrated_rasi(net_breadth_series: pd.Series) -> pd.Series:
    ema10 = net_breadth_series.ewm(alpha=0.10, adjust=False).mean()
    ema5 = net_breadth_series.ewm(alpha=0.05, adjust=False).mean()
    return (19.0 * ema5) - (9.0 * ema10)

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))

def build_synthetic_index_series(df_sub: pd.DataFrame, weight_mode: str = "MCap") -> pd.Series:
    if df_sub.empty:
        return pd.Series(dtype="float64")
    piv_close = df_sub.pivot(index="date", columns="symbol", values="close").sort_index()
    rets = piv_close.pct_change().fillna(0.0).clip(-0.5, 1.0)
    if weight_mode == "MCap" and "mcap_cr" in df_sub.columns:
        piv_mcap = df_sub.pivot(index="date", columns="symbol", values="mcap_cr").sort_index().ffill().fillna(0.0)
        weights = piv_mcap.div(piv_mcap.sum(axis=1).replace(0, np.nan), axis=0)
        weights = weights.fillna(1.0 / max(piv_close.shape[1], 1))
        port_ret = (rets * weights.shift(1).fillna(weights)).sum(axis=1)
    else:
        port_ret = rets.mean(axis=1)
    return (1.0 + port_ret).cumprod() * 100.0

def calc_rs_metrics(asset_px: pd.Series, bench_px: pd.Series, m_periods: list, se_periods: list):
    aligned = pd.DataFrame({"a": asset_px, "b": bench_px}).dropna()
    if len(aligned) < 5:
        return {}, {}, pd.Series(dtype="float64")
    raw_rs = aligned["a"] / aligned["b"].replace(0, np.nan)
    m_res = {}
    for p in m_periods:
        ema_rs = raw_rs.ewm(span=p, adjust=False).mean()
        val = ((raw_rs / ema_rs) - 1.0) * 100.0
        m_res[p] = float(val.iloc[-1]) if pd.notna(val.iloc[-1]) else 0.0

    se_res = {}
    for p in se_periods:
        if len(raw_rs) > p:
            val = ((raw_rs / raw_rs.shift(p)) - 1.0) * 100.0
            se_res[p] = float(val.iloc[-1]) if pd.notna(val.iloc[-1]) else 0.0
        else:
            se_res[p] = 0.0
    return m_res, se_res, raw_rs
  def evaluate_group_snapshot(
    df_tf: pd.DataFrame,
    symbols: list,
    broad_bench_px: pd.Series,
    parent_bench_px: pd.Series,
    tf: str,
    vol_lookback: int,
    m_trio: list,
    se_trio: list,
    rasi_weight: str,
    is_nse: bool,
):
    sub = df_tf[df_tf["symbol"].isin(symbols)].copy()
    if sub.empty:
        return None

    dates = sorted(sub["date"].unique())
    if len(dates) < 3:
        return None

    piv_c = sub.pivot(index="date", columns="symbol", values="close").sort_index()
    piv_v = sub.pivot(index="date", columns="symbol", values="traded_val_cr").sort_index().fillna(0.0)
    piv_d = sub.pivot(index="date", columns="symbol", values="deliv_val_cr").sort_index().fillna(0.0)
    piv_m = sub.pivot(index="date", columns="symbol", values="mcap_cr").sort_index().ffill().fillna(0.0)

    diff = piv_c.diff()
    adv_mask = (diff > 0).astype(float)
    dec_mask = (diff < 0).astype(float)
    valid_mask = piv_c.notna().astype(float)

    if rasi_weight == "MCap":
        w = piv_m.where(piv_c.notna(), 0.0)
    elif rasi_weight == "Volume":
        w = piv_v
    elif rasi_weight == "Delivery" and is_nse:
        w = piv_d
    else:
        w = valid_mask

    tot_w = w.sum(axis=1).replace(0, np.nan)
    net_breadth = (((adv_mask * w).sum(axis=1) - (dec_mask * w).sum(axis=1)) / tot_w) * 100.0
    net_breadth = net_breadth.fillna(0.0)
    rasi_series = compute_zero_calibrated_rasi(net_breadth)

    latest_dt = piv_c.index[-1]
    prev_dt = piv_c.index[-2]
    n_stocks = int(valid_mask.loc[latest_dt].sum())
    if n_stocks == 0:
        return None

    adv_cnt = int(adv_mask.loc[latest_dt].sum())
    dec_cnt = int(dec_mask.loc[latest_dt].sum())
    unch_cnt = max(n_stocks - adv_cnt - dec_cnt, 0)

    # StockEdge Technical Breadth (% of stocks above thresholds)
    sma_list = [12, 24, 36, 60] if tf == "Monthly" else [20, 50, 100, 200]
    sma_pcts = {}
    for sp in sma_list:
        sma_val = piv_c.rolling(sp, min_periods=max(2, sp // 2)).mean()
        above = (piv_c.loc[latest_dt] > sma_val.loc[latest_dt]).sum()
        sma_pcts[sp] = (above / n_stocks) * 100.0

    rsi_df = piv_c.apply(lambda col: compute_rsi(col, 14))
    rsi_above_50 = ((rsi_df.loc[latest_dt] > 50.0).sum() / n_stocks) * 100.0

    # Volume & Delivery Surges (5P or 20P)
    vol_avg = piv_v.rolling(vol_lookback, min_periods=1).mean()
    vol_above_pct = ((piv_v.loc[latest_dt] > vol_avg.loc[latest_dt]).sum() / n_stocks) * 100.0

    grp_vol_series = piv_v.sum(axis=1)
    grp_vol_curr = float(grp_vol_series.iloc[-1])
    grp_vol_avg = float(grp_vol_series.iloc[-vol_lookback:].mean())
    grp_vol_chg = ((grp_vol_curr / grp_vol_avg) - 1.0) * 100.0 if grp_vol_avg > 0 else 0.0

    grp_del_series = piv_d.sum(axis=1)
    grp_del_curr = float(grp_del_series.iloc[-1])
    grp_del_avg = float(grp_del_series.iloc[-vol_lookback:].mean())
    grp_del_chg = ((grp_del_curr / grp_del_avg) - 1.0) * 100.0 if grp_del_avg > 0 else 0.0
    deliv_pct_curr = (grp_del_curr / grp_vol_curr) * 100.0 if grp_vol_curr > 0 else 0.0

    del_avg_stk = piv_d.rolling(vol_lookback, min_periods=1).mean()
    del_above_pct = ((piv_d.loc[latest_dt] > del_avg_stk.loc[latest_dt]).sum() / n_stocks) * 100.0

    # Market Cap & Price Change
    mcap_curr = float(piv_m.loc[latest_dt].sum())
    mcap_prev = float(piv_m.loc[prev_dt].sum())
    mcap_chg_pct = ((mcap_curr / mcap_prev) - 1.0) * 100.0 if mcap_prev > 0 else 0.0

    # Group Synthetic Index for Mansfield & StockEdge RS
    grp_px = build_synthetic_index_series(sub, "MCap" if mcap_curr > 0 else "Equal")
    m_broad, se_broad, _ = calc_rs_metrics(grp_px, broad_bench_px, m_trio, se_trio)
    m_parent, se_parent, _ = calc_rs_metrics(grp_px, parent_bench_px, m_trio, se_trio)

    row = {
        "Stocks": n_stocks,
        "Adv/Dec": f"{adv_cnt}/{dec_cnt}",
        "Net %": round(float(net_breadth.iloc[-1]), 1),
        "RASI": round(float(rasi_series.iloc[-1]), 1),
        "RASI Chg": round(float(rasi_series.iloc[-1] - rasi_series.iloc[-2]), 1),
        "RSI>50 %": round(rsi_above_50, 1),
        f"Vol>{vol_lookback}P %": round(vol_above_pct, 1),
        f"Del>{vol_lookback}P %": round(del_above_pct, 1),
        "MCap": round(mcap_curr, 1),
        "MCap Chg%": round(mcap_chg_pct, 2),
        "Traded Val": round(grp_vol_curr, 2),
        f"Vol vs {vol_lookback}P%": round(grp_vol_chg, 1),
        "Deliv Val": round(grp_del_curr, 2),
        f"Del vs {vol_lookback}P%": round(grp_del_chg, 1),
        "Deliv %": round(deliv_pct_curr, 1),
    }

    for sp in sma_list:
        row[f"SMA {sp}%"] = round(sma_pcts[sp], 1)

    for idx_h, label in enumerate(["Short", "Mid", "Long"]):
        mp = m_trio[idx_h]
        sep = se_trio[idx_h]
        row[f"Broad M-{mp}"] = round(m_broad.get(mp, 0.0), 2)
        row[f"Peer M-{mp}"] = round(m_parent.get(mp, 0.0), 2)
        row[f"Broad SE-{sep}"] = round(se_broad.get(sep, 0.0), 2)
        row[f"Peer SE-{sep}"] = round(se_parent.get(sep, 0.0), 2)

    return row

def style_heatmap(df: pd.DataFrame, pct_cols: list, signed_cols: list):
    def color_pct(val):
        if pd.isna(val):
            return ""
        if val >= 80:
            return "background-color: #14532d; color: #ffffff; font-weight: 600;"
        if val >= 60:
            return "background-color: #166534; color: #ffffff;"
        if val >= 40:
            return "background-color: #854d0e; color: #ffffff;"
        if val >= 20:
            return "background-color: #9a3412; color: #ffffff;"
        return "background-color: #7f1d1d; color: #ffffff;"

    def color_signed(val):
        if pd.isna(val):
            return ""
        if val > 15:
            return "background-color: #14532d; color: #ffffff; font-weight: 600;"
        if val > 0:
            return "background-color: #166534; color: #ffffff;"
        if val > -15:
            return "background-color: #9a3412; color: #ffffff;"
        return "background-color: #7f1d1d; color: #ffffff;"

    styler = df.style
    valid_pct = [c for c in pct_cols if c in df.columns]
    valid_sgn = [c for c in signed_cols if c in df.columns]
    if valid_pct:
        styler = styler.map(color_pct, subset=valid_pct)
    if valid_sgn:
        styler = styler.map(color_signed, subset=valid_sgn)
    return styler.format(precision=1, na_rep="-")
  def render_four_pane_chart(
    df_tf: pd.DataFrame,
    symbols: list,
    title_name: str,
    broad_bench_px: pd.Series,
    broad_bench_name: str,
    parent_bench_px: pd.Series,
    parent_bench_name: str,
    tf: str,
    vol_lookback: int,
    m_trio: list,
    se_trio: list,
    is_nse: bool,
    show_bar_labels: bool,
):
    sub = df_tf[df_tf["symbol"].isin(symbols)].copy()
    if sub.empty:
        st.warning("No historical data available for this selection.")
        return

    is_single_stock = len(symbols) == 1
    if is_single_stock:
        sub = sub.sort_values("date")
        px_series = sub.set_index("date")["close"]
        vol_val = sub.set_index("date")["traded_val_cr"]
        del_val = sub.set_index("date")["deliv_val_cr"]
        rasi_eq = pd.Series(0.0, index=px_series.index)
        rasi_del = pd.Series(0.0, index=px_series.index)
    else:
        px_series = build_synthetic_index_series(sub, "MCap")
        piv_c = sub.pivot(index="date", columns="symbol", values="close").sort_index()
        piv_v = sub.pivot(index="date", columns="symbol", values="traded_val_cr").sort_index().fillna(0.0)
        piv_d = sub.pivot(index="date", columns="symbol", values="deliv_val_cr").sort_index().fillna(0.0)
        vol_val = piv_v.sum(axis=1)
        del_val = piv_d.sum(axis=1)

        diff = piv_c.diff()
        adv = (diff > 0).astype(float)
        dec = (diff < 0).astype(float)
        val_m = piv_c.notna().astype(float)

        net_eq = ((adv.sum(axis=1) - dec.sum(axis=1)) / val_m.sum(axis=1).replace(0, np.nan)) * 100.0
        rasi_eq = compute_zero_calibrated_rasi(net_eq.fillna(0.0))

        w_flow = piv_d if is_nse else piv_v
        net_flow = (((adv * w_flow).sum(axis=1) - (dec * w_flow).sum(axis=1)) / w_flow.sum(axis=1).replace(0, np.nan)) * 100.0
        rasi_del = compute_zero_calibrated_rasi(net_flow.fillna(0.0))

    # Trim chart display to recent 180 bars for crisp mobile readability
    px_series = px_series.iloc[-180:]
    vol_val = vol_val.reindex(px_series.index).fillna(0.0)
    del_val = del_val.reindex(px_series.index).fillna(0.0)
    rasi_eq = rasi_eq.reindex(px_series.index).fillna(0.0)
    rasi_del = rasi_del.reindex(px_series.index).fillna(0.0)

    m_broad, se_broad, raw_rs_broad = calc_rs_metrics(px_series, broad_bench_px, m_trio, se_trio)
    m_parent, se_parent, raw_rs_parent = calc_rs_metrics(px_series, parent_bench_px, m_trio, se_trio)

    rows_cnt = 3 if is_single_stock else 4
    heights = [0.36, 0.32, 0.32] if is_single_stock else [0.30, 0.24, 0.22, 0.24]
    subtitles = (
        [f"{title_name} Price & SMAs", f"RS Ratio vs {broad_bench_name} & {parent_bench_name}", f"Traded & Delivery Value ({vol_lookback}P Avg)"]
        if is_single_stock
        else [
            f"{title_name} Synthetic Index & SMAs",
            f"Dual RS Ratio ({broad_bench_name} vs {parent_bench_name})",
            "Zero-Calibrated RASI (Equal vs Flow-Weighted)",
            f"Traded & Delivery Value ({vol_lookback}P Avg)",
        ]
    )

    fig = make_subplots(
        rows=rows_cnt,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=heights,
        subplot_titles=subtitles,
    )

    # Pane 1: Price + SMAs
    fig.add_trace(go.Scatter(x=px_series.index, y=px_series.values, name="Price/Index", line=dict(color="#38bdf8", width=2)), row=1, col=1)
    sma_p1, sma_p2 = (20, 50) if tf != "Monthly" else (12, 24)
    fig.add_trace(go.Scatter(x=px_series.index, y=px_series.rolling(sma_p1).mean(), name=f"SMA {sma_p1}", line=dict(color="#facc15", width=1.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=px_series.index, y=px_series.rolling(sma_p2).mean(), name=f"SMA {sma_p2}", line=dict(color="#f97316", width=1.2)), row=1, col=1)

    # Pane 2: Dual RS Ratio + Mansfield Mid EMA
    if not raw_rs_broad.empty:
        rs_norm = (raw_rs_broad / raw_rs_broad.iloc[0]) * 100.0
        fig.add_trace(go.Scatter(x=rs_norm.index, y=rs_norm.values, name=f"RS vs {broad_bench_name}", line=dict(color="#22c55e", width=2)), row=2, col=1)
        mid_m = m_trio[1]
        fig.add_trace(go.Scatter(x=rs_norm.index, y=rs_norm.ewm(span=mid_m, adjust=False).mean(), name=f"RS EMA-{mid_m}", line=dict(color="#a855f7", width=1.3, dash="dot")), row=2, col=1)

    if not raw_rs_parent.empty and parent_bench_name != broad_bench_name:
        rs_p_norm = (raw_rs_parent / raw_rs_parent.iloc[0]) * 100.0
        fig.add_trace(go.Scatter(x=rs_p_norm.index, y=rs_p_norm.values, name=f"RS vs {parent_bench_name}", line=dict(color="#f43f5e", width=1.5, dash="dash")), row=2, col=1)

    # Pane 3: RASI (for multi-stock buckets)
    vol_row = 3
    if not is_single_stock:
        fig.add_trace(go.Scatter(x=rasi_eq.index, y=rasi_eq.values, name="Equal RASI", line=dict(color="#60a5fa", width=2)), row=3, col=1)
        flow_lbl = "Delivery RASI" if is_nse else "Volume RASI"
        fig.add_trace(go.Scatter(x=rasi_del.index, y=rasi_del.values, name=flow_lbl, line=dict(color="#34d399", width=1.6)), row=3, col=1)
        fig.add_hline(y=50, line_dash="dot", line_color="#22c55e", row=3, col=1)
        fig.add_hline(y=0, line_dash="solid", line_color="#64748b", row=3, col=1)
        fig.add_hline(y=-50, line_dash="dot", line_color="#ef4444", row=3, col=1)
        vol_row = 4

    # Bottom Pane: Nested Vertical Traded Value & Delivery Value Bars
    del_pct_arr = np.where(vol_val.values > 0, (del_val.values / vol_val.values) * 100.0, 0.0)
    bar_text = [f"{p:.0f}%" if (show_bar_labels and is_nse and p > 0) else "" for p in del_pct_arr]
    unit_lbl = "Cr." if is_nse else "$M"

    fig.add_trace(
        go.Bar(
            x=vol_val.index,
            y=vol_val.values,
            name=f"Traded Val ({unit_lbl})",
            marker_color="rgba(125, 211, 252, 0.45)",
            text=bar_text,
            textposition="outside",
            textfont=dict(size=9, color="#e2e8f0"),
        ),
        row=vol_row,
        col=1,
    )
    if is_nse:
        fig.add_trace(
            go.Bar(
                x=del_val.index,
                y=del_val.values,
                name="Delivery Val (Cr.)",
                marker_color="rgba(29, 78, 216, 0.90)",
            ),
            row=vol_row,
            col=1,
        )

    vol_ma = vol_val.rolling(vol_lookback, min_periods=1).mean()
    fig.add_trace(
        go.Scatter(
            x=vol_ma.index,
            y=vol_ma.values,
            name=f"{vol_lookback}P Avg Vol",
            line=dict(color="#fbbf24", width=1.5, dash="dash"),
        ),
        row=vol_row,
        col=1,
    )

    fig.update_layout(
        height=760 if not is_single_stock else 620,
        barmode="overlay",
        template="plotly_dark",
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Live Numerical Badge Card for Mansfield & StockEdge Trios
    c1, c2 = st.columns(2)
    with c1:
        st.caption(f"**Mansfield RS vs {broad_bench_name}:** " + " | ".join([f"M-{p}: `{m_broad.get(p, 0):+.2f}%`" for p in m_trio]))
        st.caption(f"**StockEdge RS vs {broad_bench_name}:** " + " | ".join([f"SE-{p}: `{se_broad.get(p, 0):+.2f}%`" for p in se_trio]))
    with c2:
        st.caption(f"**Mansfield RS vs {parent_bench_name}:** " + " | ".join([f"M-{p}: `{m_parent.get(p, 0):+.2f}%`" for p in m_trio]))
        st.caption(f"**StockEdge RS vs {parent_bench_name}:** " + " | ".join([f"SE-{p}: `{se_parent.get(p, 0):+.2f}%`" for p in se_trio]))

def main():
    st.title("📊 Institutional Market Breadth & RASI Terminal")

    # Top Control Strip (Mobile-Friendly Expander + Quick Selectors)
    c_mkt, c_tf, c_vol, c_wt = st.columns([1.2, 1.1, 1.0, 1.2])
    with c_mkt:
        market = st.selectbox("Market", ["India NSE", "US Market"], index=0)
    with c_tf:
        tf = st.selectbox("Timeframe", ["Daily", "Weekly", "Monthly"], index=0)
    with c_vol:
        vol_lookback = st.selectbox("Vol/Del Lookback", [5, 20], index=0)
    with c_wt:
        is_nse = market == "India NSE"
        rasi_opts = ["Equal", "MCap", "Volume", "Delivery"] if is_nse else ["Equal", "MCap", "Volume"]
        rasi_weight = st.selectbox("RASI Weighting", rasi_opts, index=0)

    # Live Data Freshness Status Banner
    status_all = load_status()
    mkt_key = "NSE" if is_nse else "US"
    mkt_status = status_all.get(mkt_key, {})
    if mkt_status:
        if mkt_status.get("is_latest", False):
            st.success(f"✅ {mkt_status.get('message', '')} (Checked: {mkt_status.get('checked_at_utc', '')})")
        else:
            st.warning(f"⚠️ {mkt_status.get('message', 'Today/latest data not updated yet.')}")

    df_raw, hier = load_market_data(market)
    if df_raw.empty or not hier:
        st.error(f"No dataset found for {market} yet. Go to GitHub Actions and run the workflow first.")
        return

    df_tf = resample_stock_df(df_raw, tf)
    indices_map = hier.get("indices", {})
    stocks_meta = hier.get("stocks", {})
    meta_df = pd.DataFrame.from_dict(stocks_meta, orient="index")
    meta_df.index.name = "symbol"
    meta_df = meta_df.reset_index()

    # RS Configuration Expander (Defaults: Mansfield 13/50/200 | StockEdge 13/21/55)
    with st.expander("⚙️ Relative Strength (RS) & Benchmark Settings", expanded=False):
        r1, r2 = st.columns([1.5, 1.0])
        default_bench = "Nifty 500" if is_nse else "S&P 500"
        all_
