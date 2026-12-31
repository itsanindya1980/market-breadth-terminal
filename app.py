import os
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

@st.cache_data(ttl=1800, max_entries=1)
def load_status():
    if STATUS_FILE.exists():
        try:
            with open(STATUS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

@st.cache_data(ttl=1800)
def load_market_data(market, tf="Daily"):
    if market == "India NSE":
        p_file = DATA_DIR / "nse_daily.parquet"
        h_file = DATA_DIR / "nse_hierarchy.json"
    else:
        p_file = DATA_DIR / "us_daily.parquet"
        h_file = DATA_DIR / "us_hierarchy.json"

    if not p_file.exists() or not h_file.exists():
        return pd.DataFrame(), {}, pd.DataFrame()

    cols = ["date", "symbol", "close", "volume", "traded_val_cr", "deliv_qty", "deliv_val_cr", "mcap_cr"] if market == "India NSE" else ["date", "symbol", "close", "volume", "traded_val_cr", "mcap_cr"]
    df = pd.read_parquet(p_file, columns=cols)
    if tf == "Daily":
        keep_d = sorted(df["date"].unique())[-520:]
        df = df[df["date"].isin(keep_d)]
    else:
        df["date"] = pd.to_datetime(df["date"]).dt.to_period("W-FRI" if tf=="Weekly" else "M").dt.end_time.dt.strftime("%Y-%m-%d")
        agg = {"close":"last","volume":"sum","traded_val_cr":"sum","mcap_cr":"last"}
        if "deliv_qty" in df.columns: agg.update({"deliv_qty":"sum","deliv_val_cr":"sum"})
        df = df.sort_values("date").groupby(["symbol","date"], as_index=False).agg(agg)
        if "deliv_val_cr" in df.columns: df["deliv_pct"] = (df["deliv_val_cr"] / df["traded_val_cr"].replace(0, np.nan) * 100.0).fillna(0.0).astype(np.float32)
    if "deliv_val_cr" not in df.columns:
        df["deliv_qty"], df["deliv_val_cr"] = np.float32(0.0), np.float32(0.0)
    df["date"] = pd.to_datetime(df["date"])
    with open(h_file, "r", encoding="utf-8") as f:
        hier = json.load(f)
    idx_file = DATA_DIR / ("nse_indices.parquet" if market == "India NSE" else "us_indices.parquet")
    idx_df = pd.read_parquet(idx_file) if idx_file.exists() else pd.DataFrame()
    if not idx_df.empty:
        idx_df["date"] = pd.to_datetime(idx_df["date"])
    return df, hier, idx_df

def resample_stock_df(df, tf):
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

def compute_zero_calibrated_rasi(net_breadth_series):
    ema10 = net_breadth_series.ewm(alpha=0.10, adjust=False).mean()
    ema5 = net_breadth_series.ewm(alpha=0.05, adjust=False).mean()
    return (19.0 * ema5) - (9.0 * ema10)

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))

def build_synthetic_index_series(df_sub, weight_mode="Equal"):
    if df_sub.empty:
        return pd.Series(dtype="float64")
    piv_close = df_sub.pivot(index="date", columns="symbol", values="close").sort_index()
    raw_rets = piv_close.pct_change()
    # Smooth corporate-action splits/bonuses (e.g., 1:1 bonus -50%, 5:1 split -80%) where price drops >=44% overnight
    split_mask = raw_rets <= -0.44
    if split_mask.any().any():
        ratios = piv_close.shift(1) / piv_close.replace(0, np.nan)
        nearest_half = (ratios * 2.0).round() / 2.0
        is_corp_action = split_mask & (nearest_half >= 1.5) & ((ratios - nearest_half).abs() / nearest_half <= 0.12)
        adj_rets = raw_rets.where(~is_corp_action, (ratios / nearest_half) - 1.0)
    else:
        adj_rets = raw_rets
    rets = adj_rets.fillna(0.0).clip(-0.35, 0.50)
    if weight_mode == "MCap" and "mcap_cr" in df_sub.columns:
        piv_mcap = df_sub.pivot(index="date", columns="symbol", values="mcap_cr").sort_index().ffill().fillna(0.0)
        weights = piv_mcap.div(piv_mcap.sum(axis=1).replace(0, np.nan), axis=0)
        weights = weights.fillna(1.0 / max(piv_close.shape[1], 1))
        port_ret = (rets * weights.shift(1).fillna(weights)).sum(axis=1)
    else:
        valid_cnt = piv_close.notna().sum(axis=1).replace(0, np.nan)
        port_ret = (rets.where(piv_close.notna(), 0.0).sum(axis=1) / valid_cnt).fillna(0.0)
    return (1.0 + port_ret).cumprod() * 100.0

def calc_rs_metrics(asset_px, bench_px, m_periods, se_periods):
    b_al = bench_px.reindex(asset_px.index).ffill().bfill()
    aligned = pd.DataFrame({"a": asset_px, "b": b_al}).dropna()
    if len(aligned) < 5:
        return {}, {}, pd.Series(dtype="float64")
    raw_rs = aligned["a"] / aligned["b"].replace(0, np.nan)
    m_res, se_res = {}, {}
    for p in m_periods:
        val = ((raw_rs / raw_rs.ewm(span=p, adjust=False).mean()) - 1.0) * 100.0
        m_res[p] = float(val.iloc[-1]) if pd.notna(val.iloc[-1]) else 0.0
        m_res[f"{p}_chg"] = float(val.iloc[-1] - val.iloc[-2]) if len(val) >= 2 and pd.notna(val.iloc[-2]) else 0.0
    for p in se_periods:
        val = ((raw_rs / raw_rs.shift(p)) - 1.0) * 100.0 if len(raw_rs) > p else pd.Series(0.0, index=raw_rs.index)
        se_res[p] = float(val.iloc[-1]) if pd.notna(val.iloc[-1]) else 0.0
        se_res[f"{p}_chg"] = float(val.iloc[-1] - val.iloc[-2]) if len(val) >= 2 and pd.notna(val.iloc[-2]) else 0.0
    for d, fn, tp, sp in [(m_res, lambda n: (raw_rs/raw_rs.ewm(span=n,adjust=False).mean()-1)*100, (5,13,26), (50,100,200)), (se_res, lambda n: (raw_rs/raw_rs.shift(n)-1)*100, (5,13,21), (34,55,89))]:
        for k, ns, em in [("tac", tp, 5), ("str", sp, 10)]:
            sr = (sum(fn(n) for n in ns)/3.0).ewm(span=em, adjust=False).mean()
            d[k] = float(sr.iloc[-1]) if pd.notna(sr.iloc[-1]) else 0.0
            d[f"{k}_chg"] = float(sr.iloc[-1]-sr.iloc[-2]) if len(sr)>=2 and pd.notna(sr.iloc[-2]) else 0.0
    return m_res, se_res, raw_rs

_SYM_GRP_CACHE = {}
def _get_sub_df(df_tf, symbols):
    k = id(df_tf)
    m = _SYM_GRP_CACHE.get(k)
    if m is None:
        if len(_SYM_GRP_CACHE) > 8: _SYM_GRP_CACHE.clear()
        m = dict(tuple(df_tf.groupby("symbol", sort=False)))
        _SYM_GRP_CACHE[k] = m
    if len(symbols) == 1: return m.get(symbols[0], df_tf.iloc[0:0])
    parts = [m[s] for s in symbols if s in m]
    return pd.concat(parts, ignore_index=True) if parts else df_tf.iloc[0:0]

@st.cache_data(show_spinner=False, max_entries=500)
@st.cache_data(ttl=21600, show_spinner=False)
def fetch_nse_fno_symbols(valid_syms_t):
    import os, io, json, zipfile, datetime, pandas as pd, requests
    valid_set = set(valid_syms_t); syms = set()
    hdrs = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36", "Accept": "*/*"}
    base = "https://nsearchives." + "nseindia" + ".com/content/fo/BhavCopy_NSE_FO_0_0_0_"
    for d_off in range(0, 8):
        ds = (datetime.date.today() - datetime.timedelta(days=d_off)).strftime("%Y%m%d")
        try:
            r = requests.get(f"{base}{ds}_F_0000.csv.zip", headers=hdrs, timeout=12)
            if r.status_code == 200 and len(r.content) > 5000:
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    df_fo = pd.read_csv(zf.open(zf.namelist()[0]), usecols=["FinInstrmTp", "TckrSymb"])
                    stf = set(df_fo[df_fo["FinInstrmTp"] == "STF"]["TckrSymb"].dropna().astype(str).str.strip().str.upper())
                    syms = stf & valid_set
                    if len(syms) >= 150: break
        except Exception: pass
    cache_f = "fno_symbols_cache.json"
    if 150 <= len(syms) <= 300:
        try: json.dump(sorted(syms), open(cache_f, "w"))
        except Exception: pass
    elif os.path.exists(cache_f):
        try: syms = set(json.load(open(cache_f))) & valid_set
        except Exception: pass
    return sorted(syms)

def _calc_bkt(d, bt_c, bs_c, ms_c="Broad M-Str", st_c="Broad SE-Tac"):
    bt, bs, ms, stc = d[bt_c], d[bs_c], d[ms_c], d[st_c]
    btc = d["Brd Tac Chg"] if "Brd Tac Chg" in d else 0.0
    c = [(bs>=60)&(bt>=60)&(ms>0)&(stc>0),(bs<55)&(bt>=45)&(stc>0),(bs<=35)&(bt<45)&((btc>3)|(stc>-0.5)),(bs>=60)&((bt<50)|(stc<0)),(bs>=40)&(bt<45)&(stc<0),(bs<=35)&(bt<=35)&(ms<0)&(stc<0)]
    b = ["🟢 1. Aggressive Leader","🔵 2. Early Turnup","🌱 3. Bottoming","🟠 4. Topping","🟡 5. Early Turndown","🔴 6. Aggressive Laggard"]
    a = ["Long: Aggressive","Long: Early Entry","Long: Accumulate Base","Take Profit / Watch Short","Avoid / Prep Short","Short: Aggressive"]
    return np.select(c, b, default="⚪ 7. Neutral"), np.select(c, a, default="Range / Non-Directional")
def _tag_regimes(d, vol_lookback=5, is_nse=True):
    if "Brd Tac %" not in d.columns and "Tac Stocks%" in d.columns: d["Brd Tac %"] = d["Tac Stocks%"]; d["Brd Str %"] = d["Str Stocks%"]
    if "Brd Tac Chg" not in d.columns: d["Brd Tac Chg"] = d["Tac Chg"] if "Tac Chg" in d.columns else 0.0
    d["Regime Bucket"], d["Action Bias"] = _calc_bkt(d, "Brd Tac %", "Brd Str %")
    d["Broad (Eq-All)"], _ = _calc_bkt(d, "Tac Stocks%", "Str Stocks%", "Eq Broad M-Str", "Eq Broad SE-Tac")
    d["Broad (MCap-All)"], _ = _calc_bkt(d, "Tac MCap%", "Str MCap%", "MCap Broad M-Str", "MCap Broad SE-Tac")
    d["Parent (Eq-All)"], _ = _calc_bkt(d, "Tac Stocks%", "Str Stocks%", "Eq Peer M-Str", "Eq Peer SE-Tac")
    d["Parent (MCap-All)"], _ = _calc_bkt(d, "Tac MCap%", "Str MCap%", "MCap Peer M-Str", "MCap Peer SE-Tac")
    pr_reg, _ = _calc_bkt(d, "Brd Tac %", "Brd Str %", "Peer M-Str", "Peer SE-Tac")
    def _mk_ct(br_s, pr_s, pfx):
        _bo = br_s.str[:1].isin(["🟢","🔵","🌱"]); _bu = br_s.str[:1].isin(["🟠","🟡","🔴"])
        _ch = np.select([pr_s.str[:1].isin(["🟢","🔵","🌱"]), pr_s.str[:1].isin(["🟠","🟡","🔴"])], ["Outperformer","Underperformer"], default="Neutral")
        if f"{pfx} Par Broad M-Str" in d.columns and d[f"{pfx} Par Broad M-Str"].notna().any():
            _pd = pd.DataFrame({"bt":d[f"{pfx} Par Tac %"].fillna(50.0),"bs":d[f"{pfx} Par Str %"].fillna(50.0),"Brd Tac Chg":d[f"{pfx} Par Tac Chg"].fillna(0.0),"Broad M-Str":d[f"{pfx} Par Broad M-Str"].fillna(0.0),"Broad SE-Tac":d[f"{pfx} Par Broad SE-Tac"].fillna(0.0)}, index=d.index)
            _pbr, _ = _calc_bkt(_pd, "bt", "bs")
            _pa = np.select([pd.Series(_pbr, index=d.index).str[:1].isin(["🟢","🔵","🌱"]), pd.Series(_pbr, index=d.index).str[:1].isin(["🟠","🟡","🔴"])], ["Outperformer","Underperformer"], default="Neutral")
            _ico = {"Outperformer in Outperformer":"🏆","Outperformer in Underperformer":"💎","Outperformer in Neutral":"🌟","Underperformer in Outperformer":"⚠️","Underperformer in Underperformer":"💀","Underperformer in Neutral":"🔻","Neutral in Outperformer":"⚖️","Neutral in Underperformer":"🧊","Neutral in Neutral":"⚪"}
            return (pd.Series(_ch, index=d.index) + " in " + pd.Series(_pa, index=d.index)).map(lambda x: f"{_ico.get(x,'⚖️')} {x}")
        return np.select([_bo, _bu], ["🚀 Outperformer", "🔻 Underperformer"], default="⚖️ Neutral")
    d["Cross-Tier (Eq-All)"] = _mk_ct(d["Broad (Eq-All)"], d["Parent (Eq-All)"], "Eq")
    d["Cross-Tier (MCap-All)"] = _mk_ct(d["Broad (MCap-All)"], d["Parent (MCap-All)"], "MCap")
    d["Cross-Tier Setup","Cross-Tier (Eq-All)","Cross-Tier (MCap-All)"] = d["Cross-Tier (Eq-All)"]
    s20 = d["SMA 20%"] if "SMA 20%" in d else d["SMA 12%"]
    s50 = d["SMA 50%"] if "SMA 50%" in d else d["SMA 24%"]
    d["Abs Price State"] = np.select([(s20>=50)&(s50>=50), (s20>=45)|(d["Brd Tac Chg"]>5)], ["✅ Above SMAs (>20 & >50)", "🌱 Base / Turnup (>20 or Rising)"], default="🔻 Below SMAs (<20 & <50)")
    vc, vp = f"Vol vs {vol_lookback}P%", f"Vol>{vol_lookback}P %"
    hi = (d[vc] > 20) & (d[vp] >= 55) & ((d["Deliv %"] >= 45) if (is_nse and "Deliv %" in d) else True)
    nr = (d[vc] > 25) & (d[vp] < 35)
    d["Flow Conviction"] = np.select([hi, nr], ["🔥 High (Broad + Del/Vol)", "⚠️ Narrow / Mega-Cap Skew"], default="⚡ Moderate")
    return d
@st.cache_data(ttl=1800, max_entries=4, show_spinner=False)

def compute_group_t1_shifts(_dft, _sm, _adf, _vm, _gc, _imap, _iraw, _uoi, _swt, _rw, _bb_lbl, _p_nm, _p_syms, _ap, tf, vol_lookback, m_trio, se_trio, is_nse, cur_df):
    dates = sorted(_dft["date"].unique())
    if len(dates) < 5 or cur_df.empty:
        return pd.DataFrame()
    _dft_prev = _dft[_dft["date"] <= dates[-2]]
    _iraw_prev = _iraw[_iraw["date"] <= dates[-2]] if (_iraw is not None and not _iraw.empty and "date" in _iraw.columns) else _iraw
    _be_p = resolve_benchmark_px(_bb_lbl, _imap, _sm, _dft_prev, _iraw_prev, tf, _uoi, "Equal")
    _bm_p = resolve_benchmark_px(_bb_lbl, _imap, _sm, _dft_prev, _iraw_prev, tf, _uoi, "MCap")
    _pe_p, _pm_p, _ps_e, _ps_m = _be_p, _bm_p, None, None
    if _ap and isinstance(_p_nm, str) and _p_nm and _p_nm != _bb_lbl and isinstance(_p_syms, (list, tuple, set)) and len(_p_syms) > 0:
        _sub_p = _dft_prev[_dft_prev["symbol"].isin(_p_syms)]
        if not _sub_p.empty:
            _pe_p = build_synthetic_index_series(_sub_p, "Equal")
            _pm_p = build_synthetic_index_series(_sub_p, "MCap")
            _ps_e = evaluate_group_snapshot(_dft_prev, _p_syms, _be_p, _be_p, tf, vol_lookback, m_trio, se_trio, _rw, is_nse, "Equal", None)
            _ps_m = evaluate_group_snapshot(_dft_prev, _p_syms, _bm_p, _bm_p, tf, vol_lookback, m_trio, se_trio, _rw, is_nse, "MCap", None)
    _prev_rows = []
    if _vm == "All Indices Overview":
        for nm, syms in sorted(_imap.items()):
            ov = get_stitched_index_series(_iraw_prev, nm, tf, _dft_prev, syms, "MCap")[0] if _uoi else None
            se = evaluate_group_snapshot(_dft_prev, syms, _be_p, _be_p, tf, vol_lookback, m_trio, se_trio, _rw, is_nse, "Equal", None)
            sm2 = evaluate_group_snapshot(_dft_prev, syms, _bm_p, _bm_p, tf, vol_lookback, m_trio, se_trio, _rw, is_nse, "MCap", ov)
            if isinstance(se, dict) and isinstance(sm2, dict):
                rb = {"Name": nm, **se}
                for px, mp in [("Eq", se), ("MCap", sm2)]:
                    for k in ("Broad M-Str", "Broad SE-Tac", "Peer M-Str", "Peer SE-Tac"):
                        rb[f"{px} {k}"] = mp.get(k, 0.0)
                _prev_rows.append(rb)
    else:
        _tcol = "basic_industry" if _vm == "All Basic Industries" else _gc
        _src_df = _sm if _vm == "All Basic Industries" else _adf
        if _tcol not in _src_df.columns:
            return pd.DataFrame()
        for gn, grp in _src_df.groupby(_tcol):
            if not str(gn).strip():
                continue
            syms = grp["symbol"].dropna().unique().tolist()
            if len(syms) < 2:
                continue
            se = evaluate_group_snapshot(_dft_prev, syms, _be_p, _pe_p, tf, vol_lookback, m_trio, se_trio, _rw, is_nse, "Equal", None)
            sm2 = evaluate_group_snapshot(_dft_prev, syms, _bm_p, _pm_p, tf, vol_lookback, m_trio, se_trio, _rw, is_nse, "MCap", None)
            if isinstance(se, dict) and isinstance(sm2, dict):
                rb = {"Name": str(gn), **se}
                for px, mp in [("Eq", se), ("MCap", sm2)]:
                    for k in ("Broad M-Str", "Broad SE-Tac", "Peer M-Str", "Peer SE-Tac"):
                        rb[f"{px} {k}"] = mp.get(k, 0.0)
                for px, pmp in [("Eq", _ps_e), ("MCap", _ps_m)]:
                    for k in ("Broad M-Str", "Broad SE-Tac"):
                        rb[f"{px} Par {k}"] = pmp.get(k, 0.0) if isinstance(pmp, dict) else 0.0
                    rb[f"{px} Par Tac %"] = pmp.get("Tac Stocks%", 50.0) if isinstance(pmp, dict) else 50.0
                    rb[f"{px} Par Str %"] = pmp.get("Str Stocks%", 50.0) if isinstance(pmp, dict) else 50.0
                    rb[f"{px} Par Tac Chg"] = pmp.get("Tac Chg", 0.0) if isinstance(pmp, dict) else 0.0
                _prev_rows.append(rb)
    if not _prev_rows:
        return pd.DataFrame()
    prev_df = _tag_regimes(pd.DataFrame(_prev_rows)).set_index("Name")
    out_rows = []
    for _, r in cur_df.iterrows():
        nm = r["Name"]
        if nm not in prev_df.index:
            continue
        pr = prev_df.loc[nm]
        c_7e, p_7e = r.get("Broad (Eq-All)", ""), pr.get("Broad (Eq-All)", "")
        c_7m, p_7m = r.get("Broad (MCap-All)", ""), pr.get("Broad (MCap-All)", "")
        c_ce, p_ce = r.get("Cross-Tier (Eq-All)", ""), pr.get("Cross-Tier (Eq-All)", "")
        c_cm, p_cm = r.get("Cross-Tier (MCap-All)", ""), pr.get("Cross-Tier (MCap-All)", "")
        ch_7 = (c_7e != p_7e) or (c_7m != p_7m)
        ch_c = (c_ce != p_ce) or (c_cm != p_cm)
        st_lbl = "🔥 Both (7-Regime + Cross-Tier)" if (ch_7 and ch_c) else ("📊 7-Regime Shift" if ch_7 else ("🧭 Cross-Tier Shift" if ch_c else "— Unchanged"))
        out_rows.append({
            "Name": nm,
            "Stocks": r.get("Stocks", 0),
            "Changed": ch_7 or ch_c,
            "Shift Type": st_lbl,
            "7-Regime Shift (Eq)": f"{p_7e} → {c_7e}" if c_7e != p_7e else f"Unchanged ({c_7e})",
            "7-Regime Shift (MCap)": f"{p_7m} → {c_7m}" if c_7m != p_7m else f"Unchanged ({c_7m})",
            "Cross-Tier Shift (Eq)": f"{p_ce} → {c_ce}" if c_ce != p_ce else f"Unchanged ({c_ce})",
            "Cross-Tier Shift (MCap)": f"{p_cm} → {c_cm}" if c_cm != p_cm else f"Unchanged ({c_cm})",
            "Broad (Eq-All)": c_7e,
            "Cross-Tier (Eq-All)": c_ce,
            "Abs Price State": r.get("Abs Price State", ""),
            "Action Bias": r.get("Action Bias", ""),
            "Flow Conviction": r.get("Flow Conviction", ""),
            "Broad SE-Tac": r.get("Broad SE-Tac", 0.0),
            "RASI": r.get("RASI", 0.0),
        })
    return pd.DataFrame(out_rows)

def compute_t1_shifts(_dft, _mdf, _sm, _be, _bm, gsyms_t, tf, vol_lookback, m_trio, se_trio, rw_p, is_nse, aod_p=""):
    dates = sorted(_dft["date"].unique())
    if len(dates) < 5: return pd.DataFrame()
    _dft = _dft[_dft["date"] >= dates[-min(len(dates), 260 if tf=="Daily" else (130 if tf=="Weekly" else 60))]]
    _dft_prev = _dft[_dft["date"] <= dates[-2]]
    _bi_map = dict(zip(_mdf["symbol"], _mdf["basic_industry"])) if "basic_industry" in _mdf.columns else {}
    def _snap_map(df_slice):
        be_s = build_synthetic_index_series(df_slice, "Equal")
        bm_s = build_synthetic_index_series(df_slice, "MCap")
        bi_c, out = {}, {}
        for sy in gsyms_t:
            sbi = _bi_map.get(sy)
            if sbi and sbi not in bi_c:
                bsy = _sm[_sm["basic_industry"] == sbi]["symbol"].tolist() or [sy]
                sub_b = _get_sub_df(df_slice, bsy)
                bi_c[sbi] = (build_synthetic_index_series(sub_b, "Equal"), build_synthetic_index_series(sub_b, "MCap"), evaluate_group_snapshot(df_slice, bsy, be_s, be_s, tf, vol_lookback, m_trio, se_trio, rw_p, is_nse, "Equal"), evaluate_group_snapshot(df_slice, bsy, bm_s, bm_s, tf, vol_lookback, m_trio, se_trio, rw_p, is_nse, "MCap"))
            pe_s, pm_s, ps_e, ps_m = bi_c.get(sbi, (be_s, bm_s, None, None))
            se = evaluate_group_snapshot(df_slice, [sy], be_s, pe_s, tf, vol_lookback, m_trio, se_trio, rw_p, is_nse, "Equal")
            sm2 = evaluate_group_snapshot(df_slice, [sy], bm_s, pm_s, tf, vol_lookback, m_trio, se_trio, rw_p, is_nse, "MCap")
            if isinstance(se, dict) and isinstance(sm2, dict):
                rb = dict(se)
                for px, mp in [("Eq", se), ("MCap", sm2)]:
                    for k in ("Broad M-Str","Broad SE-Tac","Peer M-Str","Peer SE-Tac"): rb[f"{px} {k}"] = mp.get(k, 0.0)
                for px, pmp in [("Eq", ps_e), ("MCap", ps_m)]:
                    for k in ("Broad M-Str","Broad SE-Tac"): rb[f"{px} Par {k}"] = pmp.get(k, 0.0) if isinstance(pmp, dict) else 0.0; rb[f"{px} Par Tac %"] = pmp.get("Tac Stocks%", 50.0) if isinstance(pmp, dict) else 50.0; rb[f"{px} Par Str %"] = pmp.get("Str Stocks%", 50.0) if isinstance(pmp, dict) else 50.0; rb[f"{px} Par Tac Chg"] = pmp.get("Tac Chg", 0.0) if isinstance(pmp, dict) else 0.0
                out[sy] = rb
        if not out: return pd.DataFrame()
        df_o = pd.DataFrame.from_dict(out, orient="index").reset_index().rename(columns={"index": "Name"})
        df_o["Basic Industry"] = df_o["Name"].map(_bi_map).fillna("-")
        return _tag_regimes(df_o, vol_lookback, is_nse)
    df_c, df_p = _snap_map(_dft), _snap_map(_dft_prev)
    if df_c.empty or df_p.empty: return pd.DataFrame()
    m = df_c.merge(df_p[["Name", "Broad (Eq-All)", "Broad (MCap-All)", "Cross-Tier (Eq-All)", "Cross-Tier (MCap-All)"]], on="Name", suffixes=("", " (T-1)"))
    m["7-Regime Shift (Eq)"] = np.where(m["Broad (Eq-All)"] != m["Broad (Eq-All) (T-1)"], m["Broad (Eq-All) (T-1)"] + " → " + m["Broad (Eq-All)"], "Unchanged")
    m["7-Regime Shift (MCap)"] = np.where(m["Broad (MCap-All)"] != m["Broad (MCap-All) (T-1)"], m["Broad (MCap-All) (T-1)"] + " → " + m["Broad (MCap-All)"], "Unchanged")
    m["Cross-Tier Shift (Eq)"] = np.where(m["Cross-Tier (Eq-All)"] != m["Cross-Tier (Eq-All) (T-1)"], m["Cross-Tier (Eq-All) (T-1)"] + " → " + m["Cross-Tier (Eq-All)"], "Unchanged")
    m["Cross-Tier Shift (MCap)"] = np.where(m["Cross-Tier (MCap-All)"] != m["Cross-Tier (MCap-All) (T-1)"], m["Cross-Tier (MCap-All) (T-1)"] + " → " + m["Cross-Tier (MCap-All)"], "Unchanged")
    has_7r = (m["7-Regime Shift (Eq)"] != "Unchanged") | (m["7-Regime Shift (MCap)"] != "Unchanged")
    has_ct = (m["Cross-Tier Shift (Eq)"] != "Unchanged") | (m["Cross-Tier Shift (MCap)"] != "Unchanged")
    m["Shift Type"] = np.select([has_7r & has_ct, has_7r, has_ct], ["🔥 Both (7-Regime + Cross-Tier)", "📊 7-Regime Shift", "🧭 Cross-Tier Shift"], default="Unchanged")
    m["Changed"] = has_7r | has_ct
    return m

@st.cache_data(max_entries=600, show_spinner=False)
def _eval_grp_cached(_df_tf, symbols_t, _broad_bench_px, _parent_bench_px, tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, synth_wt_mode, _official_px_override, dt_sig):
    return _eval_grp_impl(_df_tf, list(symbols_t), _broad_bench_px, _parent_bench_px, tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, synth_wt_mode, _official_px_override)

def evaluate_group_snapshot(df_tf, symbols, broad_bench_px, parent_bench_px, tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, synth_wt_mode="Equal", official_px_override=None):
    dt_sig = (str(df_tf["date"].max()), len(df_tf), float(broad_bench_px.iloc[-1]) if broad_bench_px is not None and not broad_bench_px.empty else 0.0, float(parent_bench_px.iloc[-1]) if parent_bench_px is not None and not parent_bench_px.empty else 0.0)
    return _eval_grp_cached(df_tf, tuple(symbols), broad_bench_px, parent_bench_px, tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, synth_wt_mode, official_px_override, dt_sig)

def _eval_grp_impl(df_tf, symbols, broad_bench_px, parent_bench_px, tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, synth_wt_mode="Equal", official_px_override=None):
    sub = _get_sub_df(df_tf, list(symbols))
    if sub.empty:
        return None

    dates = sorted(sub["date"].unique())
    if len(dates) < 2:
        return None

    piv_c = sub.pivot(index="date", columns="symbol", values="close").sort_index().astype("float32")
    piv_v = sub.pivot(index="date", columns="symbol", values="traded_val_cr").sort_index().fillna(0.0).astype("float32")
    piv_d = sub.pivot(index="date", columns="symbol", values="deliv_val_cr").sort_index().fillna(0.0).astype("float32") if is_nse else pd.DataFrame(0.0, index=piv_c.index, columns=piv_c.columns, dtype="float32")
    piv_m = sub.pivot(index="date", columns="symbol", values="mcap_cr").sort_index().ffill().fillna(0.0).astype("float32")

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
    _rmap = {"Eq": valid_mask, "MCap": piv_m.apply(pd.to_numeric, errors="coerce").fillna(0.0) * valid_mask.astype(float), "Vol": piv_v}
    if is_nse: _rmap["Del"] = piv_d
    _rall = {}
    for _rk, _rw in _rmap.items():
        _rs = compute_zero_calibrated_rasi((((adv_mask*_rw).sum(axis=1)-(dec_mask*_rw).sum(axis=1))/_rw.sum(axis=1).replace(0,np.nan)*100.0).fillna(0.0))
        _rall[f"RASI {_rk}"] = round(float(_rs.iloc[-1]), 1)
        _rall[f"RASI {_rk} Chg"] = round(float(_rs.iloc[-1]-_rs.iloc[-2]), 1) if len(_rs)>=2 else 0.0

    _vd = valid_mask.sum(axis=1)
    _vidx = _vd[_vd > 0].index
    if len(_vidx) < 2:
        return None
    latest_dt = _vidx[-1]
    prev_dt = _vidx[-2]
    n_stocks = int(valid_mask.loc[latest_dt].sum())

    adv_cnt = int(adv_mask.loc[latest_dt].sum())
    dec_cnt = int(dec_mask.loc[latest_dt].sum())

    sma_list = [12, 24, 36, 60] if tf == "Monthly" else [20, 50, 100, 200]
    sma_pcts = {}
    for sp in sma_list:
        sma_val = piv_c.rolling(sp, min_periods=max(2, sp // 2)).mean()
        above = (piv_c.loc[latest_dt] > sma_val.loc[latest_dt]).sum()
        sma_pcts[sp] = (above / n_stocks) * 100.0

    rsi_df = compute_rsi(piv_c, 14)
    rsi_above_50 = ((rsi_df.loc[latest_dt] > 50.0).sum() / n_stocks) * 100.0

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

    mcap_curr = float(piv_m.loc[latest_dt].sum())
    mcap_prev = float(piv_m.loc[prev_dt].sum())
    mcap_chg_pct = ((mcap_curr / mcap_prev) - 1.0) * 100.0 if mcap_prev > 0 else 0.0

    grp_px = official_px_override if (official_px_override is not None and len(official_px_override) >= 5) else build_synthetic_index_series(sub, synth_wt_mode)
    m_broad, se_broad, _ = calc_rs_metrics(grp_px, broad_bench_px, m_trio, se_trio)
    m_parent, se_parent, _ = calc_rs_metrics(grp_px, parent_bench_px, m_trio, se_trio)
    rs_p = 21 if tf == "Weekly" else (13 if tf == "Monthly" else 55)
    rs_s = piv_c.div(broad_bench_px.reindex(piv_c.index), axis=0)
    se55_m = (((rs_s / rs_s.shift(rs_p)) - 1.0) * 100.0 > 0).astype(float)
    rsi_m = (rsi_df > 50.0).astype(float)
    sm_ps = [12, 24, 36, 60] if tf == "Monthly" else [20, 50, 100, 200]
    sm_m = {sp: (piv_c > piv_c.rolling(sp, min_periods=max(2, sp // 2)).mean()).astype(float) for sp in sm_ps}

    ts_d = {}
    for lbl, wm in [("Stocks", piv_c.notna().astype(float)), ("MCap", piv_m.where(piv_c.notna(), 0.0))]:
        wt = wm.sum(axis=1).replace(0, np.nan)
        tac = (((rsi_m * wm).sum(axis=1) + (sm_m[sm_ps[0]] * wm).sum(axis=1) + (se55_m * wm).sum(axis=1)) / (3.0 * wt) * 100.0).fillna(0.0).ewm(span=5, adjust=False).mean()
        st_ = (((sm_m[sm_ps[1]] * wm).sum(axis=1) + (sm_m[sm_ps[2]] * wm).sum(axis=1) + (sm_m[sm_ps[3]] * wm).sum(axis=1)) / (3.0 * wt) * 100.0).fillna(0.0).ewm(span=10, adjust=False).mean()
        ts_d[f"Tac {lbl}%"] = round(float(tac.iloc[-1]), 1)
        ts_d[f"Tac {lbl} Chg"] = round(float(tac.iloc[-1] - tac.iloc[-2]), 1)
        ts_d[f"Str {lbl}%"] = round(float(st_.iloc[-1]), 1)
        ts_d[f"Str {lbl} Chg"] = round(float(st_.iloc[-1] - st_.iloc[-2]), 1)
        for k_, m_ in [(f"RS{rs_p}>0%", se55_m), ("RSI>50 %", rsi_m)] + [(f"SMA {sp}%", sm_m[sp]) for sp in sm_ps]:
            sr = ((m_ * wm).sum(axis=1) / wt * 100.0).fillna(0.0)
            ts_d[f"{k_}_{lbl}"] = round(float(sr.iloc[-1]), 1)
            ts_d[f"{k_} Chg_{lbl}"] = round(float(sr.iloc[-1] - sr.iloc[-2]), 1)
    row = {
        "Stocks": n_stocks,
        "Adv/Dec": f"{adv_cnt}/{dec_cnt}",
        "Net %": round(float(net_breadth.iloc[-1]), 1),
        "RASI": round(float(rasi_series.iloc[-1]), 1),
        "RASI Chg": round(float(rasi_series.iloc[-1] - rasi_series.iloc[-2]), 1),
        **_rall,
        "RSI>50 %": round(rsi_above_50, 1),
        f"Vol>{vol_lookback}P %": round(vol_above_pct, 1),
        f"Del>{vol_lookback}P %": round(del_above_pct, 1),
        "MCap (Cr)": int(round(mcap_curr)),
        "MCap Chg%": round(mcap_chg_pct, 2),
        "Traded Val (Cr)": round(grp_vol_curr, 2),
        f"Vol vs {vol_lookback}P%": round(grp_vol_chg, 1),
        "Deliv Val (Cr)": round(grp_del_curr, 2),
        f"Del vs {vol_lookback}P%": round(grp_del_chg, 1),
        "Deliv %": round(deliv_pct_curr, 1),
        **ts_d,
    }

    for sp in sma_list:
        row[f"SMA {sp}%"] = round(sma_pcts[sp], 1)

    for idx_h in range(3):
        mp = m_trio[idx_h]
        sep = se_trio[idx_h]
        row[f"Broad M-{mp}"] = round(m_broad.get(mp, 0.0), 2)
        row[f"Broad M-{mp} Chg"] = round(m_broad.get(f"{mp}_chg", 0.0), 2)
        row[f"Peer M-{mp}"] = round(m_parent.get(mp, 0.0), 2)
        row[f"Peer M-{mp} Chg"] = round(m_parent.get(f"{mp}_chg", 0.0), 2)
        row[f"Broad SE-{sep}"] = round(se_broad.get(sep, 0.0), 2)
        row[f"Broad SE-{sep} Chg"] = round(se_broad.get(f"{sep}_chg", 0.0), 2)
        row[f"Peer SE-{sep}"] = round(se_parent.get(sep, 0.0), 2)
        row[f"Peer SE-{sep} Chg"] = round(se_parent.get(f"{sep}_chg", 0.0), 2)
    for pfx, d in [("Broad M",m_broad),("Peer M",m_parent),("Broad SE",se_broad),("Peer SE",se_parent)]:
        for k, lb in [("tac","Tac"),("str","Str")]:
            row[f"{pfx}-{lb}"] = round(d.get(k, 0.0), 2)
            row[f"{pfx}-{lb} Chg"] = round(d.get(f"{k}_chg", 0.0), 2)

    return row

def style_heatmap(df, pct_cols, signed_cols, spread_cols=None):
    # Setting Name as index automatically pins/freezes it on the left during horizontal scroll
    work_df = df.set_index("Name") if "Name" in df.columns else df.copy()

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

    styler = work_df.style
    valid_pct = [c for c in pct_cols if c in work_df.columns]
    valid_sgn = [c for c in signed_cols if c in work_df.columns]
    if valid_pct:
        styler = styler.map(color_pct, subset=valid_pct)
    if valid_sgn:
        styler = styler.map(color_signed, subset=valid_sgn)
    def _c_sp(v):
        if pd.isna(v) or abs(v)<0.05: return ""
        if v>=5.0: return "background-color: #1d4ed8; color: white;"
        if v>=1.5: return "background-color: #93c5fd; color: #0f172a;"
        if v>0: return "background-color: #dbeafe; color: #0f172a;"
        if v<=-5.0: return "background-color: #b45309; color: white;"
        if v<=-1.5: return "background-color: #fcd34d; color: #0f172a;"
        return "background-color: #fef3c7; color: #0f172a;"
    _vsp = [c for c in (spread_cols or []) if c in work_df.columns]
    if _vsp: styler = styler.map(_c_sp, subset=_vsp)
    def _c_rg(v):
        m = {"🟢":"#dcfce7; color:#14532d; font-weight:600","🔵":"#dbeafe; color:#1e3a8a; font-weight:600","🌱":"#ccfbf1; color:#115e59; font-weight:600","🟠":"#ffedd5; color:#7c2d12; font-weight:600","🔴":"#fee2e2; color:#7f1d1d; font-weight:600","🟡":"#fef9c3; color:#713f12; font-weight:600"}
        for k, css in m.items():
            if str(v).startswith(k): return f"background-color: {css}"
        return "background-color: #f1f5f9; color: #334155;"
    for _rc in ["Regime Bucket","Broad (Eq-All)","Broad (MCap-All)","Parent (Eq-All)","Parent (MCap-All)"]:
        if _rc in work_df.columns: styler = styler.map(_c_rg, subset=[_rc])
    return styler.format(precision=1, na_rep="-")

def get_stitched_index_series(idx_raw, label_str, tf, df_tf, syms, synth_wt_mode):
    off_s = get_official_index_series(idx_raw, label_str, tf)
    min_5y = {"Daily": 1150, "Weekly": 240, "Monthly": 58}.get(tf, 58)
    if len(off_s) >= min_5y:
        return off_s, None
    if len(off_s) >= 1 and syms:
        syn_s = build_synthetic_index_series(df_tf[df_tf["symbol"].isin(syms)], synth_wt_mode)
        first_dt = off_s.index[0]
        pre = syn_s[syn_s.index < first_dt]
        if not pre.empty and first_dt in syn_s.index and float(syn_s.loc[first_dt]) > 0:
            scale = float(off_s.iloc[0]) / float(syn_s.loc[first_dt])
            stitched = pd.concat([pre * scale, off_s]).sort_index()
            note = f"ℹ️ Pre-Launch Backfill Note: Official NSE data for **{label_str}** starts on **{first_dt.strftime('%Y-%m-%d')}** ({len(off_s)} bars); earlier history ({pre.index[0].strftime('%Y-%m-%d')} to {pre.index[-1].strftime('%Y-%m-%d')}) is back-extrapolated from constituent stocks and scaled to the official launch level."
            return stitched, note
    return off_s, None

def render_four_pane_chart(df_tf, symbols, title_name, broad_bench_px, broad_bench_name, parent_bench_px, parent_bench_name, tf, vol_lookback, m_trio, se_trio, is_nse, show_bar_labels, selected_rasi_modes, official_px_override=None, synth_wt_mode="Equal", selected_emas=None, breadth_mode="MCap", selected_breadth_curves=None, selected_rs_sets=None, p1_wt_mode=None, alt_px_series=None, alt_rs_broad_px=None, alt_rs_parent_px=None, rs_wt_mode=None, rs_target_px=None):
    full_rs_broad = full_rs_parent = rs_norm = rs_p_norm = pd.Series(dtype=float)
    sm_ps = [12, 24, 36, 60] if tf == "Monthly" else [20, 50, 100, 200]
    rs_lbl = f"RS{21 if tf == 'Weekly' else (13 if tf == 'Monthly' else 55)}>0%"
    m_broad = m_parent = se_broad = se_parent = rasi_map = {}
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
        rasi_map = {}
        rasi_eq = pd.Series(0.0, index=px_series.index)
        rasi_del = pd.Series(0.0, index=px_series.index)
    else:
        px_series = official_px_override if (official_px_override is not None and len(official_px_override) >= 5) else build_synthetic_index_series(sub, synth_wt_mode)
        piv_c = sub.pivot(index="date", columns="symbol", values="close").sort_index()
        piv_v = sub.pivot(index="date", columns="symbol", values="traded_val_cr").sort_index().fillna(0.0)
        piv_d = sub.pivot(index="date", columns="symbol", values="deliv_val_cr").sort_index().fillna(0.0)
        vol_val = piv_v.sum(axis=1)
        del_val = piv_d.sum(axis=1)

        diff = piv_c.diff()
        adv = (diff > 0).astype(float)
        dec = (diff < 0).astype(float)
        val_m = piv_c.notna().astype(float)

        piv_m = sub.pivot(index="date", columns="symbol", values="mcap_cr").sort_index().ffill().fillna(0.0)
        rasi_map = {}
        for k, wm in [("Equal", val_m), ("MCap", piv_m.where(piv_c.notna(), 0.0)), ("Volume", piv_v), ("Delivery", piv_d)]:
            nb = (((adv * wm).sum(axis=1) - (dec * wm).sum(axis=1)) / wm.sum(axis=1).replace(0, np.nan)) * 100.0
            rasi_map[k] = compute_zero_calibrated_rasi(nb.fillna(0.0)).reindex(px_series.iloc[-180:].index).fillna(0.0)
        rasi_eq, rasi_del = rasi_map["Equal"], rasi_map["Delivery"]
        bw = piv_m.where(piv_c.notna(), 0.0) if breadth_mode == "MCap" else val_m
        btot = bw.sum(axis=1).replace(0, np.nan)
        b_idx = px_series.iloc[-180:].index
        rs_stk = piv_c.div(broad_bench_px.reindex(piv_c.index), axis=0)
        rs_p = 21 if tf == "Weekly" else (13 if tf == "Monthly" else 55)
        rs_lbl = f"RS{rs_p}>0%"
        se55_stk = ((rs_stk / rs_stk.shift(rs_p)) - 1.0) * 100.0
        rsi_stk = compute_rsi(piv_c, 14)
        breadth_curves = {rs_lbl: (((se55_stk > 0).astype(float) * bw).sum(axis=1) / btot * 100.0).reindex(b_idx).fillna(0.0), "RSI>50%": (((rsi_stk > 50).astype(float) * bw).sum(axis=1) / btot * 100.0).reindex(b_idx).fillna(0.0)}
        sm_ps = [12, 24, 36, 60] if tf == "Monthly" else [20, 50, 100, 200]
        for sp in sm_ps:
            sm = piv_c.rolling(sp, min_periods=max(2, sp // 2)).mean()
            breadth_curves[f"SMA{sp}%"] = (((piv_c > sm).astype(float) * bw).sum(axis=1) / btot * 100.0).reindex(b_idx).fillna(0.0)

    all_ema_periods = [5, 13, 26, 50, 100, 200]
    full_emas = {ep: px_series.ewm(span=ep, adjust=False).mean() for ep in all_ema_periods}

    _rs_tgt = rs_target_px if (not is_single_stock and rs_target_px is not None and len(rs_target_px) >= 5) else px_series
    _b_clr = "#d97706" if (not is_single_stock and rs_wt_mode == "MCap-Weighted") else "#16a34a"
    _p_clr = "#2563eb" if (not is_single_stock and rs_wt_mode == "MCap-Weighted") else "#be185d"
    m_broad, se_broad, full_rs_broad = calc_rs_metrics(_rs_tgt, broad_bench_px, m_trio, se_trio)
    m_parent, se_parent, full_rs_parent = calc_rs_metrics(_rs_tgt, parent_bench_px, m_trio, se_trio)
    px_series = px_series.iloc[-180:]
    ema_series_dict = {ep: full_emas[ep].reindex(px_series.index) for ep in all_ema_periods}
    vol_val = vol_val.reindex(px_series.index).fillna(0.0)
    del_val = del_val.reindex(px_series.index).fillna(0.0)
    rasi_eq = rasi_eq.reindex(px_series.index).fillna(0.0)
    rasi_del = rasi_del.reindex(px_series.index).fillna(0.0)

    raw_rs_broad = full_rs_broad.reindex(px_series.index).dropna()
    raw_rs_parent = full_rs_parent.reindex(px_series.index).dropna()

    rows_cnt = 4 if is_single_stock else 6
    heights = [0.29, 0.25, 0.23, 0.23] if is_single_stock else [0.22, 0.17, 0.16, 0.15, 0.15, 0.15]
    active_rasi_labels = ", ".join(selected_rasi_modes) if selected_rasi_modes else "Equal"
    p1_lbl = f"{title_name} Price & EMAs" if is_single_stock else f"{title_name} {'Official Index' if (official_px_override is not None and len(official_px_override) >= 5) else 'Synthetic Index'} & EMAs"
    subtitles = [p1_lbl, f"Traded & Delivery Value ({vol_lookback}P Avg)", f"Dual RS Ratio & Mansfield EMAs ({m_trio[0]}/{m_trio[1]}/{m_trio[2]})", f"StockEdge RS % ({se_trio[0]}/{se_trio[1]}/{se_trio[2]}P)"] + ([] if is_single_stock else [f"Zero-Calibrated RASI ({active_rasi_labels})", f"Breadth % Above Thresholds (% {breadth_mode})"])
    fig = make_subplots(rows=rows_cnt, cols=1, shared_xaxes=True, vertical_spacing=0.055, row_heights=heights, subplot_titles=subtitles, specs=[[{"secondary_y": (i == 2)}] for i in range(rows_cnt)])
    ema_palette = {5: "#dc2626", 13: "#ca8a04", 26: "#16a34a", 50: "#2563eb", 100: "#9333ea", 200: "#be185d"}
    if p1_wt_mode == "Overlay Both (Base 100)" and not is_single_stock and alt_px_series is not None and len(alt_px_series) >= 5:
        _s1 = (px_series / float(px_series.iloc[0])) * 100.0
        _a_re = alt_px_series.reindex(px_series.index).ffill().bfill()
        _s2 = (_a_re / float(_a_re.iloc[0])) * 100.0
        _lbl1 = "Equal-Weighted (Base 100)" if synth_wt_mode == "Equal" else "MCap-Weighted (Base 100)"
        _lbl2 = "MCap-Weighted (Base 100)" if synth_wt_mode == "Equal" else "Equal-Weighted (Base 100)"
        fig.add_trace(go.Scatter(x=_s1.index, y=_s1.values, name=_lbl1, line=dict(color="#2563eb", width=2.6)), row=1, col=1)
        fig.add_trace(go.Scatter(x=_s2.index, y=_s2.values, name=_lbl2, line=dict(color="#d97706", width=2.4)), row=1, col=1)
    else:
        _p1_nm = f"{synth_wt_mode}-Weighted" if (not is_single_stock and p1_wt_mode) else "Price/Index"
        fig.add_trace(go.Scatter(x=px_series.index, y=px_series.values, name=_p1_nm, line=dict(color="#000000", width=2.8)), row=1, col=1)
        for ep in (selected_emas if selected_emas is not None else all_ema_periods):
            if ep in ema_series_dict:
                fig.add_trace(go.Scatter(x=px_series.index, y=ema_series_dict[ep], name=f"EMA {ep}", line=dict(color=ema_palette.get(ep, "#2563eb"), width=1.1)), row=1, col=1)
    del_pct_arr = np.where(vol_val.values > 0, (del_val.values / vol_val.values) * 100.0, 0.0)
    bar_txt = [f"{v:.0f}%" if (show_bar_labels and is_nse and v > 0) else "" for v in del_pct_arr]
    fig.add_trace(go.Bar(x=px_series.index, y=vol_val.values, name="Traded Val (Cr)", marker=dict(color="rgba(71, 85, 105, 0.35)", line=dict(color="#475569", width=0.6)), text=bar_txt, textposition="outside", textfont=dict(size=9, color="#0f172a")), row=2, col=1)
    if is_nse:
        fig.add_trace(go.Bar(x=px_series.index, y=del_val.values, name="Deliv Val (Cr)", marker=dict(color="rgba(5, 150, 105, 0.90)")), row=2, col=1)
    fig.add_trace(go.Scatter(x=px_series.index, y=vol_val.rolling(vol_lookback).mean(), name=f"Vol {vol_lookback}P Avg", line=dict(color="#ea580c", width=1.8, dash="dot")), row=2, col=1)
    rs_norm, rs_p_norm, se_series_dict = pd.Series(dtype="float64"), pd.Series(dtype="float64"), {}
    rs_sets = selected_rs_sets if selected_rs_sets is not None else ["Broad RS", "Parent RS"]
    if any(x in rs_sets for x in ("Broad RS", "Parent RS")):
        fig.add_hline(y=0, line_dash="solid", line_color="#64748b", row=3, col=1)
    for lbl, frs, clr, dsh, ok in [("Broad", full_rs_broad, _b_clr, "solid", "Broad RS" in rs_sets and not raw_rs_broad.empty), ("Parent", full_rs_parent, _p_clr, "solid", "Parent RS" in rs_sets and not raw_rs_parent.empty and parent_bench_name != broad_bench_name)]:
        if ok:
            ms_ = {mp: ((frs / frs.ewm(span=mp, adjust=False).mean()) - 1.0) * 100.0 for mp in (5, 13, 26, 50, 100, 200)}
            for w_lbl, ps_, sm_p, wd in [("Tactical RS", [5, 13, 26], 5, 1.3), ("Structural RS", [50, 100, 200], 10, 2.1)]:
                wv_ = (sum(ms_[x] for x in ps_) / 3.0).ewm(span=sm_p, adjust=False).mean().reindex(px_series.index)
                fig.add_trace(go.Scatter(x=wv_.index, y=wv_.values, name=f"{lbl} {w_lbl}", line=dict(color=clr, width=wd, dash=dsh)), row=3, col=1)
    rs_norm, rs_p_norm = pd.Series(dtype=float), pd.Series(dtype=float)
    if "Raw Ratio & EMAs" in rs_sets and not raw_rs_broad.empty:
        base_rs = float(raw_rs_broad.iloc[0])
        rs_norm = (raw_rs_broad / base_rs) * 100.0
        fig.add_trace(go.Scatter(x=rs_norm.index, y=rs_norm.values, name=f"RS vs {broad_bench_name}", line=dict(color="#0f172a", width=2.0)), row=3, col=1, secondary_y=True)
        for mp, mc in zip(m_trio, ["#f59e0b", "#9333ea", "#2563eb"]):
            mv = ((full_rs_broad.ewm(span=mp, adjust=False).mean() / base_rs) * 100.0).reindex(rs_norm.index)
            fig.add_trace(go.Scatter(x=mv.index, y=mv.values, name=f"RS EMA-{mp}", line=dict(color=mc, width=1.25, dash="dot")), row=3, col=1, secondary_y=True)
    def _se_smooth(frs):
        se = lambda n: ((frs / frs.shift(n)) - 1.0) * 100.0
        return (sum(se(n) for n in (5,13,21))/3.0).ewm(span=5,adjust=False).mean().reindex(px_series.index), (sum(se(n) for n in (34,55,89))/3.0).ewm(span=10,adjust=False).mean().reindex(px_series.index)
    for on, frs, lbl, clr in [("Broad RS",full_rs_broad,"Broad",_b_clr),("Parent RS",full_rs_parent,"Parent",_p_clr)]:
        if on in rs_sets and frs is not None and not frs.empty and (on=="Broad RS" or parent_bench_name!=broad_bench_name):
            tac, str_se = _se_smooth(frs)
            fig.add_trace(go.Scatter(x=tac.index,y=tac.values,name=f"{lbl} Tac SE",line=dict(color=clr,width=1.3)),row=4,col=1)
            fig.add_trace(go.Scatter(x=str_se.index,y=str_se.values,name=f"{lbl} Str SE",line=dict(color=clr,width=2.1)),row=4,col=1)
    if not raw_rs_broad.empty:
        for sp, sc in zip(se_trio, ["#0284c7", "#16a34a", "#be185d"]):
            sv = (((full_rs_broad / full_rs_broad.shift(sp)) - 1.0) * 100.0).reindex(px_series.index)
            se_series_dict[sp] = sv
            if "Individual SE (13/21/55)" in rs_sets:
                fig.add_trace(go.Scatter(x=sv.index, y=sv.values, name=f"SE-{sp}%", line=dict(color=sc, width=1.5)), row=4, col=1)
        fig.add_hline(y=0, line_dash="solid", line_color="#64748b", row=4, col=1)
    if rs_wt_mode == "Overlay Both" and not is_single_stock and alt_px_series is not None and len(alt_px_series) >= 5 and alt_rs_broad_px is not None:
        _, _, _alt_fb = calc_rs_metrics(alt_px_series, alt_rs_broad_px, m_trio, se_trio)
        if not _alt_fb.empty:
            _alt_lbl = "MCap" if synth_wt_mode == "Equal" else "Eq"
            _ams = {mp: ((_alt_fb / _alt_fb.ewm(span=mp, adjust=False).mean()) - 1.0) * 100.0 for mp in (5, 13, 26, 50, 100, 200)}
            _aw_tac = ((_ams[5] + _ams[13] + _ams[26]) / 3.0).ewm(span=5, adjust=False).mean().reindex(px_series.index)
            _aw_str = ((_ams[50] + _ams[100] + _ams[200]) / 3.0).ewm(span=10, adjust=False).mean().reindex(px_series.index)
            fig.add_trace(go.Scatter(x=_aw_tac.index, y=_aw_tac.values, name=f"Broad ({_alt_lbl}) Tac RS", line=dict(color="#f59e0b", width=1.8)), row=3, col=1)
            fig.add_trace(go.Scatter(x=_aw_str.index, y=_aw_str.values, name=f"Broad ({_alt_lbl}) Str RS", line=dict(color="#d97706", width=2.3)), row=3, col=1)
            _ase = lambda n: ((_alt_fb / _alt_fb.shift(n)) - 1.0) * 100.0
            _ase_tac = ((_ase(5) + _ase(13) + _ase(21)) / 3.0).ewm(span=5, adjust=False).mean().reindex(px_series.index)
            _ase_str = ((_ase(34) + _ase(55) + _ase(89)) / 3.0).ewm(span=10, adjust=False).mean().reindex(px_series.index)
            fig.add_trace(go.Scatter(x=_ase_tac.index, y=_ase_tac.values, name=f"Broad ({_alt_lbl}) Tac SE", line=dict(color="#f59e0b", width=1.8)), row=4, col=1)
            fig.add_trace(go.Scatter(x=_ase_str.index, y=_ase_str.values, name=f"Broad ({_alt_lbl}) Str SE", line=dict(color="#d97706", width=2.3)), row=4, col=1)
        if "Parent RS" in (selected_rs_sets or ["Broad RS", "Parent RS"]) and alt_rs_parent_px is not None:
            _, _, _alt_fp = calc_rs_metrics(alt_px_series, alt_rs_parent_px, m_trio, se_trio)
            if not _alt_fp.empty:
                _alt_lbl = "MCap" if synth_wt_mode == "Equal" else "Eq"
                _pms = {mp: ((_alt_fp / _alt_fp.ewm(span=mp, adjust=False).mean()) - 1.0) * 100.0 for mp in (5, 13, 26, 50, 100, 200)}
                _pw_tac = ((_pms[5] + _pms[13] + _pms[26]) / 3.0).ewm(span=5, adjust=False).mean().reindex(px_series.index)
                _pw_str = ((_pms[50] + _pms[100] + _pms[200]) / 3.0).ewm(span=10, adjust=False).mean().reindex(px_series.index)
                fig.add_trace(go.Scatter(x=_pw_tac.index, y=_pw_tac.values, name=f"Parent ({_alt_lbl}) Tac RS", line=dict(color="#2563eb", width=1.6)), row=3, col=1)
                fig.add_trace(go.Scatter(x=_pw_str.index, y=_pw_str.values, name=f"Parent ({_alt_lbl}) Str RS", line=dict(color="#2563eb", width=2.3)), row=3, col=1)
                _pse = lambda n: ((_alt_fp / _alt_fp.shift(n)) - 1.0) * 100.0
                _pse_tac = ((_pse(5) + _pse(13) + _pse(21)) / 3.0).ewm(span=5, adjust=False).mean().reindex(px_series.index)
                _pse_str = ((_pse(34) + _pse(55) + _pse(89)) / 3.0).ewm(span=10, adjust=False).mean().reindex(px_series.index)
                fig.add_trace(go.Scatter(x=_pse_tac.index, y=_pse_tac.values, name=f"Parent ({_alt_lbl}) Tac SE", line=dict(color="#2563eb", width=1.6)), row=4, col=1)
                fig.add_trace(go.Scatter(x=_pse_str.index, y=_pse_str.values, name=f"Parent ({_alt_lbl}) Str SE", line=dict(color="#2563eb", width=2.3)), row=4, col=1)
    if "Raw Ratio & EMAs" in rs_sets and not raw_rs_parent.empty and parent_bench_name != broad_bench_name:
        rs_p_norm = (raw_rs_parent / raw_rs_parent.iloc[0]) * 100.0
        fig.add_trace(go.Scatter(x=rs_p_norm.index, y=rs_p_norm.values, name=f"RS vs {parent_bench_name}", line=dict(color="#ea580c", width=1.8)), row=3, col=1, secondary_y=True)
    if not is_single_stock:
        pal = {"Equal": "#2563eb", "MCap": "#d97706", "Volume": "#9333ea", "Delivery": "#059669"}
        for k in (selected_rasi_modes or ["Equal"]):
            if k in locals().get("rasi_map", {}):
                fig.add_trace(go.Scatter(x=rasi_map[k].index, y=rasi_map[k].values, name=f"{k} RASI", line=dict(color=pal[k], width=1.9)), row=5, col=1)
        for yv, clr in [(50, "#16a34a"), (-50, "#dc2626")]:
            fig.add_hline(y=yv, line_dash="dot", line_color=clr, row=5, col=1)
        fig.add_hline(y=0, line_dash="solid", line_color="#64748b", row=5, col=1)
    bc_d = locals().get("breadth_curves", {})
    if all(k in bc_d for k in ("RSI>50%", f"SMA{sm_ps[0]}%", rs_lbl)):
        bc_d["Tactical (5P)"] = ((bc_d["RSI>50%"] + bc_d[f"SMA{sm_ps[0]}%"] + bc_d[rs_lbl]) / 3.0).ewm(span=5, adjust=False).mean()
    if all(k in bc_d for k in (f"SMA{sm_ps[1]}%", f"SMA{sm_ps[2]}%", f"SMA{sm_ps[3]}%")):
        bc_d["Structural (10P)"] = ((bc_d[f"SMA{sm_ps[1]}%"] + bc_d[f"SMA{sm_ps[2]}%"] + bc_d[f"SMA{sm_ps[3]}%"]) / 3.0).ewm(span=10, adjust=False).mean()
    b_pal = {"Tactical (5P)": ("#2563eb", "solid", 1.9), "Structural (10P)": ("#0f172a", "solid", 1.9), rs_lbl: ("#7c3aed", "solid", 1.1), "RSI>50%": ("#475569", "solid", 1.1), f"SMA{sm_ps[0]}%": ("#16a34a", "solid", 1.1), f"SMA{sm_ps[1]}%": ("#0284c7", "solid", 1.1), f"SMA{sm_ps[2]}%": ("#f97316", "solid", 1.1), f"SMA{sm_ps[3]}%": ("#dc2626", "solid", 1.1)}
    for bk in (selected_breadth_curves or ["Tactical (5P)", "Structural (10P)"]):
        if bk in bc_d and bk in b_pal:
            fig.add_trace(go.Scatter(x=bc_d[bk].index, y=bc_d[bk].values, name=bk, line=dict(color=b_pal[bk][0], width=b_pal[bk][2], dash=b_pal[bk][1])), row=6, col=1)
        if not is_single_stock:
            fig.add_hline(y=50, line_dash="dot", line_color="#64748b", row=6, col=1)
            fig.update_yaxes(range=[0, 100], row=6, col=1)
    fig.update_layout(
        height=1120 if not is_single_stock else 800,
        barmode="overlay",
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a"),
        margin=dict(l=8, r=8, t=38, b=95),
        legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5, font=dict(size=10, color="#0f172a")),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#e2e8f0", linecolor="#cbd5e1", tickfont=dict(color="#0f172a"))
    fig.update_yaxes(showgrid=True, gridcolor="#e2e8f0", linecolor="#cbd5e1", tickfont=dict(color="#0f172a"))
    fig.add_hline(y=0, line_width=0, row=3, col=1)
    fig.update_yaxes(domain=fig.layout.yaxis3.domain, row=3, col=1, secondary_y=True)
    fig.update_annotations(font=dict(color="#0f172a", size=12))
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

    # Live Numerical Badge Card for Mansfield & StockEdge Trios
    c1, c2 = st.columns(2)
    with c1:
        st.caption(f"**Mansfield RS vs {broad_bench_name}:** " + " | ".join([f"M-{p}: `{m_broad.get(p, 0):+.2f}%`" for p in m_trio]))
        st.caption(f"**StockEdge RS vs {broad_bench_name}:** " + " | ".join([f"SE-{p}: `{se_broad.get(p, 0):+.2f}%`" for p in se_trio]))
    with c2:
        st.caption(f"**Mansfield RS vs {parent_bench_name}:** " + " | ".join([f"M-{p}: `{m_parent.get(p, 0):+.2f}%`" for p in m_trio]))
        st.caption(f"**StockEdge RS vs {parent_bench_name}:** " + " | ".join([f"SE-{p}: `{se_parent.get(p, 0):+.2f}%`" for p in se_trio]))

    # Graph & Time-Series Export Buttons
    safe_slug = "".join(ch if ch.isalnum() else "_" for ch in title_name).strip("_")
    export_ts = pd.DataFrame({
        "Date": px_series.index.strftime("%Y-%m-%d"),
        "Price_or_Index": px_series.values,
        **{f"EMA_{ep}": ema_series_dict[ep].values for ep in all_ema_periods},
        f"RS_vs_{broad_bench_name}": rs_norm.reindex(px_series.index).values if not rs_norm.empty else np.nan,
        f"RS_vs_{parent_bench_name}": rs_p_norm.reindex(px_series.index).values if not rs_p_norm.empty else np.nan,
        "Equal_RASI": rasi_map.get("Equal", pd.Series(0.0, index=px_series.index)).values,
        "Flow_RASI": rasi_map.get("Delivery", pd.Series(0.0, index=px_series.index)).values,
        **{f"Breadth_{bk}_{breadth_mode}": breadth_curves[bk].values for bk in locals().get("breadth_curves", {})},
        f"Traded_Val_{"Cr" if is_nse else "USD_M"}": vol_val.values,
        "Delivery_Val_Cr": del_val.values,
        "Delivery_Pct": del_pct_arr,
        f"Avg_Vol_{vol_lookback}P": vol_val.rolling(vol_lookback).mean().values,
    })

    dl1, dl2 = st.columns(2)
    with dl1:
        html_bytes = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
        st.download_button(
            label="📥 Download Interactive Graph (HTML)",
            data=html_bytes,
            file_name=f"{safe_slug}_{tf}_chart.html",
            mime="text/html",
            key=f"dl_chart_html_{safe_slug}_{tf}",
        )
    with dl2:
        csv_chart_bytes = export_ts.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Graph Data (CSV)",
            data=csv_chart_bytes,
            file_name=f"{safe_slug}_{tf}_timeseries.csv",
            mime="text/csv",
            key=f"dl_chart_csv_{safe_slug}_{tf}",
        )

def get_official_index_series(idx_raw, index_name, tf):
    if idx_raw is None or idx_raw.empty or not index_name:
        return pd.Series(dtype="float64")
    sub = idx_raw[idx_raw["index_name"] == index_name].sort_values("date")
    if sub.empty:
        return pd.Series(dtype="float64")
    ser = sub.set_index("date")["close"].astype("float64")
    if tf == "Daily":
        return ser
    rule = "W-FRI" if tf == "Weekly" else "ME"
    return ser.resample(rule).last().dropna()

def resolve_benchmark_px(label_str, indices_map, meta, df_tf, idx_raw=None, tf="Daily", use_official_idx=True, synth_wt_mode="Equal"):
    label_str = str(label_str).strip()
    if label_str.startswith("[Index] ") or label_str in indices_map:
        name = label_str.replace("[Index] ", "", 1)
        if use_official_idx and idx_raw is not None and not idx_raw.empty:
            off_s, _ = get_stitched_index_series(idx_raw, name, tf, df_tf, indices_map.get(name, list()), synth_wt_mode)
            if len(off_s) >= 5:
                return off_s
        _act = set(df_tf["symbol"].unique()); syms = [s for s in indices_map.get(name, list()) if s in _act]
    elif label_str.startswith("[Macro] "):
        name = label_str.replace("[Macro] ", "", 1)
        syms = meta[meta["macro_sector"] == name]["symbol"].tolist()
    elif label_str.startswith("[Sector] "):
        name = label_str.replace("[Sector] ", "", 1)
        syms = meta[meta["sector"] == name]["symbol"].tolist()
    elif label_str.startswith("[Industry] "):
        name = label_str.replace("[Industry] ", "", 1)
        syms = meta[meta["industry"] == name]["symbol"].tolist()
    else:
        name = label_str.replace("[Basic Ind] ", "", 1)
        syms = meta[meta["basic_industry"] == name]["symbol"].tolist()
    return build_synthetic_index_series(df_tf[df_tf["symbol"].isin(syms)], synth_wt_mode)

@st.fragment
def _render_smart_table(df_or_styler, **kwargs):
    if st.session_state.get("tbl_view_mode", "📱 Wrapped Mobile View") != "📱 Wrapped Mobile View":
        return st.dataframe(df_or_styler, **kwargs)
    df_obj = df_or_styler.data if hasattr(df_or_styler, "data") else df_or_styler
    if df_obj is None or len(df_obj) == 0:
        return st.info("No rows to display.")
    html_tbl = df_or_styler.to_html() if hasattr(df_or_styler, "to_html") else df_obj.to_html()
    css = "<style>.mwt-box{max-height:520px;overflow:auto;border:1px solid #d0d7de;border-radius:8px;background:#ffffff;font-size:12px;}.mwt-box table{border-collapse:collapse;width:100%;}.mwt-box thead tr:nth-child(2) th:not(:first-child){display:none;}.mwt-box thead tr:nth-child(2) th:first-child{top:28px;z-index:4;}.mwt-box th{position:sticky;top:0;z-index:3;background:#f6f8fa;color:#1f2328;font-weight:600;padding:6px 7px;border-bottom:1px solid #d0d7de;border-right:1px solid #eaeef2;white-space:normal;min-width:56px;max-width:130px;line-height:1.2;text-align:left;}.mwt-box td,.mwt-box tbody th{padding:6px 7px;border-bottom:1px solid #eaeef2;border-right:1px solid #eaeef2;vertical-align:top;line-height:1.25;white-space:normal;word-break:break-word;min-width:56px;max-width:135px;}.mwt-box thead th:first-child,.mwt-box tbody th:first-child,.mwt-box td:first-child{position:sticky;left:0;z-index:2;background:#f6f8fa;color:#1f2328;font-weight:600;min-width:96px;max-width:122px;white-space:normal;word-break:break-word;border-right:2px solid #d0d7de;text-align:left;}.mwt-box thead th:first-child{z-index:4;}</style>"
    st.markdown(css + f"<div class='mwt-box'>{html_tbl}</div>", unsafe_allow_html=True)

def render_heatmap_tabs(rows_data, vol_lookback, m_trio, se_trio, is_nse, tf, all_tf_fn=None, _sctx=None):
    if not rows_data:
        return
    m_short, m_mid, m_long = m_trio
    se_short, se_mid, se_long = se_trio
    res_df = pd.DataFrame(rows_data).sort_values("RASI", ascending=False)
    bm_sel = st.session_state.get("bm_form_val", "% Stocks")
    export_all_tf = st.checkbox("Include All 3 Timeframes in CSV Exports (Daily + Weekly + Monthly)", value=False, key="exp_all_tf") if all_tf_fn else False
    bm_k = "Stocks" if bm_sel == "% Stocks" else "MCap"
    rs_p = 21 if tf == "Weekly" else (13 if tf == "Monthly" else 55)
    t3_pairs = [("Brd Tac %", f"Tac {bm_k}%"), ("Brd Tac Chg", f"Tac {bm_k} Chg"), ("Brd Str %", f"Str {bm_k}%"), ("Brd Str Chg", f"Str {bm_k} Chg")]
    sm_ps = [12, 24, 36, 60] if tf == "Monthly" else [20, 50, 100, 200]
    for b_ in [f"RS{rs_p}>0%", "RSI>50 %"] + [f"SMA {sp}%" for sp in sm_ps]:
        t3_pairs += [(b_, f"{b_}_{bm_k}"), (f"{b_} Chg", f"{b_} Chg_{bm_k}")]
    for d_c, s_c in t3_pairs:
        if s_c in res_df.columns:
            res_df[d_c] = res_df[s_c]
    sma_cols = [c for c in res_df.columns if c.startswith("SMA ")]
    pct_cols = ["Brd Tac %", "Brd Str %", f"RS{rs_p}>0%", "RSI>50 %", f"Vol>{vol_lookback}P %", f"Del>{vol_lookback}P %", "Deliv %"] + sma_cols
    signed_cols = [c for c in res_df.columns if ("RASI" in c or "Net %" in c or "M-" in c or "SE-" in c or "vs " in c or "Chg%" in c or "Chg" in c)]

    exp_df = res_df.copy()
    tf_tag = tf
    if export_all_tf and all_tf_fn:
        frames = []
        for _t in ("Daily", "Weekly", "Monthly"):
            _r = all_tf_fn(_t)
            if _r:
                _d = pd.DataFrame(_r).sort_values("RASI", ascending=False)
                _d.insert(1, "Timeframe", _t)
                _rp = 21 if _t == "Weekly" else (13 if _t == "Monthly" else 55)
                _sp = [12, 24, 36, 60] if _t == "Monthly" else [20, 50, 100, 200]
                _pr = [("Brd Tac %",f"Tac {bm_k}%"),("Brd Tac Chg",f"Tac {bm_k} Chg"),("Brd Str %",f"Str {bm_k}%"),("Brd Str Chg",f"Str {bm_k} Chg")]
                for _b in [f"RS{_rp}>0%", "RSI>50 %"] + [f"SMA {_s}%" for _s in _sp]:
                    _pr += [(_b, f"{_b}_{bm_k}"), (f"{_b} Chg", f"{_b} Chg_{bm_k}")]
                for _dc, _sc in _pr:
                    if _sc in _d.columns: _d[_dc] = _d[_sc]
                frames.append(_d)
        if frames:
            exp_df = pd.concat(frames, ignore_index=True)
            tf_tag = "all_timeframes"
    _ec = lambda cols: (["Name","Timeframe"] + [c for c in cols if c != "Name"]) if "Timeframe" in exp_df.columns else cols
    res_df = _tag_regimes(res_df, vol_lookback, is_nse)
    exp_df = _tag_regimes(exp_df)
    t1, t2, t3, t4, t5, t6 = st.tabs([
        "1️⃣ Master Scorecard",
        "2️⃣ Dual RS Matrix (Mansfield & StockEdge)",
        "3️⃣ Technical Breadth (SMAs & RSI)",
        "4️⃣ Volume & Delivery Flow",
        "5️⃣ 🎯 Regime Scanner",
        "6⚡ Regime Shifts",
    ])

    with t1:
        cols_t1 = ["Name", "Stocks", "Adv/Dec", "Net %", "RASI", "RASI Chg", "Brd Tac %", "Brd Tac Chg", "Brd Str %", "Brd Str Chg", "Broad M-Tac", "Broad M-Tac Chg", "Broad M-Str", "Broad M-Str Chg", "Broad SE-Tac", "Broad SE-Tac Chg", "Broad SE-Str", "Broad SE-Str Chg", f"Vol vs {vol_lookback}P%", "Deliv %"]
        df_t1 = res_df[[c for c in cols_t1 if c in res_df.columns]]
        _render_smart_table(style_heatmap(df_t1, pct_cols, signed_cols), use_container_width=True, height=420)
        st.download_button("📥 Export Master Scorecard (CSV)", exp_df[[c for c in _ec(cols_t1 + ["Tac Stocks%", "Tac Stocks Chg", "Str Stocks%", "Str Stocks Chg", "Tac MCap%", "Tac MCap Chg", "Str MCap%", "Str MCap Chg"]) if c in exp_df.columns]].to_csv(index=False).encode("utf-8"), f"master_scorecard_{tf_tag}.csv", "text/csv", key="dl_tab1")

    with t2:
        rs_cols = ["Name", "Stocks"] + [f"{p}-{l}{c}" for p in ("Broad M","Peer M","Broad SE","Peer SE") for l in ("Tac","Str") for c in (""," Chg")]
        for mp, sep in [(m_short, se_short), (m_mid, se_mid), (m_long, se_long)]:
            rs_cols.extend([f"Broad M-{mp}", f"Peer M-{mp}", f"Broad SE-{sep}", f"Peer SE-{sep}"])
        df_t2 = res_df[[c for c in rs_cols if c in res_df.columns]]
        _render_smart_table(style_heatmap(df_t2, pct_cols, signed_cols), use_container_width=True, height=420)
        st.download_button("📥 Export Dual RS Matrix (CSV)", exp_df[[c for c in _ec(rs_cols) if c in exp_df.columns]].to_csv(index=False).encode("utf-8"), f"dual_rs_matrix_{tf_tag}.csv", "text/csv", key="dl_tab2")

    with t3:
        tech_cols = ["Name", "Stocks", "RASI", "RASI Chg", "Brd Tac %", "Brd Tac Chg", "Brd Str %", "Brd Str Chg", f"RS{rs_p}>0%", f"RS{rs_p}>0% Chg", "RSI>50 %", "RSI>50 % Chg", ] + [x for sp in sm_ps for x in (f"SMA {sp}%", f"SMA {sp}% Chg")]
        df_t3 = res_df[[c for c in tech_cols if c in res_df.columns]]
        _render_smart_table(style_heatmap(df_t3, pct_cols, signed_cols), use_container_width=True, height=420)
        st.download_button("📥 Export Technical Breadth (CSV)", exp_df[[c for c in _ec(tech_cols + ["Tac Stocks%", "Tac Stocks Chg", "Str Stocks%", "Str Stocks Chg", "Tac MCap%", "Tac MCap Chg", "Str MCap%", "Str MCap Chg"]) if c in exp_df.columns]].to_csv(index=False).encode("utf-8"), f"technical_breadth_{tf_tag}.csv", "text/csv", key="dl_tab3")

    with t4:
        vol_cols = ["Name", "Stocks", "MCap (Cr)", "MCap Chg%", "Traded Val (Cr)", f"Vol vs {vol_lookback}P%", f"Vol>{vol_lookback}P %"]
        if is_nse:
            vol_cols.extend(["Deliv Val (Cr)", f"Del vs {vol_lookback}P%", f"Del>{vol_lookback}P %", "Deliv %"])
        df_t4 = res_df[[c for c in vol_cols if c in res_df.columns]]
        _render_smart_table(style_heatmap(df_t4, pct_cols, signed_cols), use_container_width=True, height=420)
        st.download_button("📥 Export Volume & Delivery (CSV)", exp_df[[c for c in _ec(vol_cols) if c in exp_df.columns]].to_csv(index=False).encode("utf-8"), f"volume_delivery_{tf_tag}.csv", "text/csv", key="dl_tab4")

    with t5:
        all_b = ["🟢 1. Aggressive Leader","🔵 2. Early Turnup","🌱 3. Bottoming","🟠 4. Topping","🟡 5. Early Turndown","🔴 6. Aggressive Laggard","⚪ 7. Neutral"]
        _hide_p = set(res_df["Cross-Tier Setup","Cross-Tier (Eq-All)","Cross-Tier (MCap-All)"].unique()).issubset({"🚀 Outperformer","🔻 Underperformer","⚖️ Neutral"})
        all_ct = ["🚀 Outperformer","🔻 Underperformer","⚖️ Neutral"] if _hide_p else ["🏆 Outperformer in Outperformer","💎 Outperformer in Underperformer","🌟 Outperformer in Neutral","⚠️ Underperformer in Outperformer","💀 Underperformer in Underperformer","🔻 Underperformer in Neutral","⚖️ Neutral in Outperformer","🧊 Neutral in Underperformer","⚪ Neutral in Neutral"]
        f_basis = st.radio("Scanner Filter Basis (Independent of Global Weightings)", ["Either (Any Match)", "Equal-All", "MCap-All"], index=0, horizontal=True, key="t5_f_basis")
        c_f1, c_f2 = st.columns(2)
        sel_b = c_f1.multiselect("Filter by 7-Regime State", all_b, default=all_b, key="rg_filter_pills_v7")
        _ct9 = sorted(set(res_df["Cross-Tier (Eq-All)"]).union(res_df["Cross-Tier (MCap-All)"]).union(["🏆 Outperformer in Outperformer","💎 Outperformer in Underperformer","🌟 Outperformer in Neutral","⚠️ Underperformer in Outperformer","💀 Underperformer in Underperformer","🔻 Underperformer in Neutral","⚖️ Neutral in Outperformer","🧊 Neutral in Underperformer","⚪ Neutral in Neutral"]))
        _hide_p = set(res_df["Cross-Tier Setup","Cross-Tier (Eq-All)","Cross-Tier (MCap-All)"].unique()).issubset({"🚀 Outperformer","🔻 Underperformer","⚖️ Neutral"})
        sel_ct = st.pills("Filter by Cross-Tier Setup", _ct9, default=_ct9, selection_mode="multi", key="t5_f_ct")
        _hide_p = set(res_df["Cross-Tier Setup","Cross-Tier (Eq-All)","Cross-Tier (MCap-All)"].unique()).issubset({"🚀 Outperformer","🔻 Underperformer","⚖️ Neutral"})
        rg_cols = [c for c in ["Name","Stocks","Broad (Eq-All)","Broad (MCap-All)",*([] if _hide_p else ["Parent (Eq-All)","Parent (MCap-All)"]),"Cross-Tier (Eq-All)","Cross-Tier (MCap-All)","Abs Price State","Action Bias","Flow Conviction","Brd Tac %","Brd Tac Chg","Brd Str %","Brd Str Chg","Broad M-Str","Broad SE-Tac","Peer M-Str","Peer SE-Tac",f"Vol vs {vol_lookback}P%",f"Vol>{vol_lookback}P %","Deliv %","RASI","RASI Chg"] if c in res_df.columns]
        _mb = res_df["Broad (Eq-All)"].isin(sel_b) if f_basis=="Equal-All" else (res_df["Broad (MCap-All)"].isin(sel_b) if f_basis=="MCap-All" else (res_df["Broad (Eq-All)"].isin(sel_b)|res_df["Broad (MCap-All)"].isin(sel_b)))
        _mc = res_df["Cross-Tier (Eq-All)"].isin(sel_ct) if f_basis=="Equal-All" else (res_df["Cross-Tier (MCap-All)"].isin(sel_ct) if f_basis=="MCap-All" else (res_df["Cross-Tier (Eq-All)"].isin(sel_ct)|res_df["Cross-Tier (MCap-All)"].isin(sel_ct)))
        m_f = _mb & _mc
        df_t5 = res_df[m_f][rg_cols].sort_values(["Broad (Eq-All)","RASI"], ascending=[True,False])
        _render_smart_table(style_heatmap(df_t5, pct_cols, signed_cols), use_container_width=True, height=450)
        exp_t5 = exp_df[exp_df["Regime Bucket"].isin(sel_b) & exp_df["Cross-Tier Setup","Cross-Tier (Eq-All)","Cross-Tier (MCap-All)"].isin(sel_ct)][[c for c in _ec(rg_cols) if c in exp_df.columns]]
        st.download_button("📥 Export 7-Regime Multi-Tier Scanner (CSV)", exp_t5.to_csv(index=False).encode("utf-8"), f"regime_scanner_7state_{tf_tag}.csv", "text/csv", key="dl_tab5_v7")
        if _sctx is not None:
            st.divider()
            st.markdown("#### 🔍 Stock-Level 7-Regime Drill-Down (Constituent Stocks)")
            _dft, _sm, _adf, _vm, _gc, _imap, _iraw, _cbl, _uoi, _swt, _rw, _mdf = _sctx[:12]
            _g_opts = df_t5["Name"].tolist() if not df_t5.empty else res_df["Name"].tolist()
            if _g_opts:
                _sel_g = st.selectbox("Select Group / Index / Industry to Scan Stocks", ["🌐 All Scoped Stocks"] + _g_opts, index=0, key="t5_stk_grp")
                if _sel_g == "🌐 All Scoped Stocks": _gsyms = _sm["symbol"].dropna().unique().tolist()
                elif _vm == "All Indices Overview": _gsyms = _imap.get(_sel_g, [])
                elif _vm == "All Basic Industries": _gsyms = _sm[_sm["basic_industry"] == _sel_g]["symbol"].tolist()
                else: _gsyms = _adf[_adf[_gc] == _sel_g]["symbol"].tolist() if _gc in _adf.columns else []
                _gsyms = sorted(set(_gsyms))
                if _gsyms and st.checkbox(f"Load Stock-Level 7-Regime Scanner for {_sel_g} ({len(_gsyms)} stocks)", value=False, key="run_t5_stks"):
                    _be = resolve_benchmark_px(_cbl, _imap, _mdf, _dft, _iraw, tf, _uoi, "Equal")
                    _bm = resolve_benchmark_px(_cbl, _imap, _mdf, _dft, _iraw, tf, _uoi, "MCap")
                    _pe = build_synthetic_index_series(_dft[_dft["symbol"].isin(_gsyms)], "Equal")
                    _pm = get_stitched_index_series(_iraw, _sel_g, tf, _dft, _gsyms, "MCap")[0] if (_vm=="All Indices Overview" and _uoi) else build_synthetic_index_series(_dft[_dft["symbol"].isin(_gsyms)], "MCap")
                    _nmap = dict(zip(_mdf["symbol"], _mdf["name"])) if "name" in _mdf.columns else {}
                    @st.cache_data(ttl=1800, max_entries=4, show_spinner=False)
                    def _cached_stock_scan(_dft, _mdf, _sm, _be, _bm, _pe, _pm, _pe_in, _pm_in, _gsyms_t, _sel_g, tf, vol_lookback, m_trio, se_trio, _rw, is_nse):
                        _nmap = dict(zip(_mdf["symbol"], _mdf["name"])) if "name" in _mdf.columns else {}
                        _srows = []
                        _psn_e, _psn_m = _pe_in, _pm_in
                        _bi_map = dict(zip(_mdf["symbol"], _mdf["basic_industry"])) if "basic_industry" in _mdf.columns else {}
                        _bi_cache = {}
                        if _sel_g not in ("🌐 All Scoped Stocks", "All NSE Listed (EQ)") and len(_gsyms_t) <= 600:
                            _psn_e = evaluate_group_snapshot(_dft, _gsyms_t, _be, _be, tf, vol_lookback, m_trio, se_trio, _rw, is_nse, "Equal")
                            _psn_m = evaluate_group_snapshot(_dft, _gsyms_t, _bm, _bm, tf, vol_lookback, m_trio, se_trio, _rw, is_nse, "MCap")
                        for _sy in sorted(_gsyms_t):
                            if _sy in _bi_map:
                                _sbi = _bi_map[_sy]
                                if _sbi not in _bi_cache:
                                    _bsy = _sm[_sm["basic_industry"] == _sbi]["symbol"].tolist() or [_sy]
                                    _bi_cache[_sbi] = (build_synthetic_index_series(_dft[_dft["symbol"].isin(_bsy)], "Equal"), build_synthetic_index_series(_dft[_dft["symbol"].isin(_bsy)], "MCap"), evaluate_group_snapshot(_dft, _bsy, _be, _be, tf, vol_lookback, m_trio, se_trio, _rw, is_nse, "Equal"), evaluate_group_snapshot(_dft, _bsy, _bm, _bm, tf, vol_lookback, m_trio, se_trio, _rw, is_nse, "MCap"))
                                _pe, _pm, _psn_e, _psn_m = _bi_cache[_sbi]
                            _se = evaluate_group_snapshot(_dft, [_sy], _be, _pe, tf, vol_lookback, m_trio, se_trio, _rw, is_nse, "Equal")
                            _sm2 = evaluate_group_snapshot(_dft, [_sy], _bm, _pm, tf, vol_lookback, m_trio, se_trio, _rw, is_nse, "MCap")
                            _se = _se[0] if isinstance(_se, tuple) else _se
                            _sm2 = _sm2[0] if isinstance(_sm2, tuple) else _sm2
                            if isinstance(_se, dict) and isinstance(_sm2, dict):
                                _rb = dict(_se if _swt == "Equal" else _sm2)
                                _pe_raw = _psn_e; _pm_raw = _psn_m
                                _pe2 = _pe_raw[0] if isinstance(_pe_raw, tuple) else _pe_raw
                                _pm2 = _pm_raw[0] if isinstance(_pm_raw, tuple) else _pm_raw
                                for _px, _pmp, _bk in [("Eq", _pe2 if isinstance(_pe2,dict) else None, "Stocks"), ("MCap", _pm2 if isinstance(_pm2,dict) else None, "MCap")]:
                                    if _pmp: _rb.update({f"{_px} Par Tac %":_pmp[f"Tac {_bk}%"],f"{_px} Par Str %":_pmp[f"Str {_bk}%"],f"{_px} Par Tac Chg":_pmp.get(f"Tac {_bk} Chg", _pmp.get("Tac Stocks Chg", 0.0)),f"{_px} Par Broad M-Str":_pmp["Broad M-Str"],f"{_px} Par Broad SE-Tac":_pmp["Broad SE-Tac"]})
                                for _px, _mp in [("Eq", _se), ("MCap", _sm2)]:
                                    for _k in ("Broad M-Str","Broad SE-Tac","Peer M-Str","Peer SE-Tac"): _rb[f"{_px} {_k}"] = _mp.get(_k, 0.0) if isinstance(_mp, dict) else 0.0
                            _srows.append({"Name": _sy, "Company": _nmap.get(_sy, _sy), **_rb})
                        return _srows
                    _srows = _cached_stock_scan(_dft, _mdf, _sm, _be, _bm, _pe, _pm, None, None, tuple(sorted(_gsyms)), _sel_g, tf, vol_lookback, m_trio, se_trio, _rw, is_nse)
                    if _srows:
                        _sdf = pd.DataFrame(_srows); _sdf["Brd Tac %"] = _sdf["Tac Stocks%"]; _sdf["Brd Str %"] = _sdf["Str Stocks%"]; _sdf["Brd Tac Chg"] = _sdf["Tac Stocks Chg"]; _sdf["Brd Str Chg"] = _sdf["Str Stocks Chg"]; _sdf = _tag_regimes(_sdf, vol_lookback, is_nse)
                        _scols = [c for c in ["Name","Broad (Eq-All)","Broad (MCap-All)","Parent (Eq-All)","Parent (MCap-All)","Cross-Tier (Eq-All)","Cross-Tier (MCap-All)","Abs Price State","Action Bias","Flow Conviction","Broad M-Str","Broad SE-Tac","Peer M-Str","Peer SE-Tac",f"Vol vs {vol_lookback}P%","Deliv %"] if c in _sdf.columns]
                        _smb = _sdf["Broad (Eq-All)"].isin(sel_b) if f_basis=="Equal-All" else (_sdf["Broad (MCap-All)"].isin(sel_b) if f_basis=="MCap-All" else (_sdf["Broad (Eq-All)"].isin(sel_b)|_sdf["Broad (MCap-All)"].isin(sel_b)))
                        _smc = (_sdf["Cross-Tier (Eq-All)"].isin(sel_ct) if f_basis=="Equal-All" else (_sdf["Cross-Tier (MCap-All)"].isin(sel_ct) if f_basis=="MCap-All" else (_sdf["Cross-Tier (Eq-All)"].isin(sel_ct)|_sdf["Cross-Tier (MCap-All)"].isin(sel_ct)))) if not _hide_p else True
                        _stk_m = _smb & _smc
                        _sdf_v = _sdf[_stk_m][_scols].sort_values(["Broad (Eq-All)","Broad SE-Tac"], ascending=[True,False])
                        st.caption(f"Showing **{len(_sdf_v)}** of **{len(_sdf)}** evaluated stocks ({len(_gsyms) - len(_sdf)} skipped — insufficient bars for **{tf}**).")
                        with st.expander("🆕 Fresh T-1 → T Shifts (7-Regime & Cross-Tier) & Watchlist Alerts", expanded=False):
                            _sh_df = compute_t1_shifts(_dft, _mdf, _sm, _be, _bm, tuple(sorted(_gsyms)), tf, vol_lookback, m_trio, se_trio, _rw, is_nse)
                            if not _sh_df.empty:
                                _st5 = st.pills("Shift Type", ["All Shifts", "🔥 Both (7-Regime + Cross-Tier)", "📊 7-Regime Shift", "🧭 Cross-Tier Shift"], default="All Shifts", key="t5_sh_type")
                                _wl_t5 = st.text_input("Filter Watchlist Tickers (comma-separated, optional)", "", key="t5_sh_wl")
                                _sh_v = _sh_df[_sh_df["Changed"]].copy()
                                if _st5 != "All Shifts": _sh_v = _sh_v[_sh_v["Shift Type"] == _st5]
                                if _wl_t5.strip():
                                    _ws5 = {x.strip().upper() for x in _wl_t5.split(",") if x.strip()}
                                    _sh_v = _sh_df[_sh_df["Name"].isin(_ws5)].copy()
                                _sc5 = [c for c in ["Name", "Basic Industry", "Shift Type", "7-Regime Shift (Eq)", "7-Regime Shift (MCap)", "Cross-Tier Shift (Eq)", "Cross-Tier Shift (MCap)", "Abs Price State", "Action Bias", "Flow Conviction"] if c in _sh_v.columns]
                                st.caption(f"**{len(_sh_v)}** fresh 7-Regime / Cross-Tier transitions detected on the latest **{tf}** bar.")
                                if not _sh_v.empty: _render_smart_table(_sh_v[_sc5].set_index("Name"), use_container_width=True, height=320)
                        st.download_button("📥 Download Full Stock Scanner CSV", _sdf_v.to_csv(index=False).encode("utf-8-sig"), f"stock_7regime_{_sel_g}_{tf}.csv", "text/csv", key="dl_stk_7r_csv")
                        if _sdf_v.empty: st.info("No constituent stocks match the active filter pills.")
                        else:
                            try: _render_smart_table(style_heatmap(_sdf_v, pct_cols, signed_cols), use_container_width=True, height=380)
                            except Exception: _render_smart_table(_sdf_v.set_index("Name"), use_container_width=True, height=380)
                        st.download_button("📥 Export Stock-Level 7-Regime Scanner (CSV)", _sdf_v.to_csv(index=False).encode("utf-8"), f"stock_regime_{_sel_g}_{tf}.csv", "text/csv", key="dl_t5_stk")
    with t6:
        st.subheader("⚡ 7-Regime & Cross-Tier Shift Alerts (Groups + Stocks)")
        st.caption(f"Timeframe: **{tf}** | Detects fresh **T-1 → T** flips across both **7-Regime** and **Cross-Tier setups**.")
        _g_lvl_lbl = "Indices" if _sctx[3] == "All Indices Overview" else ("Basic Industries" if _sctx[3] == "All Basic Industries" else _sctx[4].replace("_", " ").title())
        st.markdown(f"### 0️⃣ Group-Level Regime Shifts ({_g_lvl_lbl})")
        if st.checkbox(f"🧭 Run {_g_lvl_lbl} Regime Shift Scan (T-1 → T)", value=False, key="t6_run_grp"):
            _gc1, _gc2 = st.columns([1.1, 2.2])
            _g_chg = _gc1.checkbox("Only Fresh T-1 → T Shifts", value=True, key="grp_only_chg")
            _g_st = _gc2.pills("Group Shift Type", ["All Shifts", "🔥 Both (7-Regime + Cross-Tier)", "📊 7-Regime Shift", "🧭 Cross-Tier Shift"], default="All Shifts", key="grp_stype_pill")
            _g_dir = st.pills("Group Direction", ["All", "Bullish", "Bearish"], default="All", key="grp_dir_pill")
            with st.spinner(f"Evaluating T-1 → T transitions across {_g_lvl_lbl}..."):
                _cur_gdf = df_t5 if ("df_t5" in locals() and not df_t5.empty) else res_df
                _gdf = compute_group_t1_shifts(_sctx[0], _sctx[1], _sctx[2], _sctx[3], _sctx[4], _sctx[5], _sctx[6], _sctx[8], _sctx[9], _sctx[10], _sctx[7], _sctx[-2], _sctx[-1], True, tf, vol_lookback, m_trio, se_trio, is_nse, _cur_gdf)
                if not _gdf.empty:
                    _gv = _gdf[_gdf["Changed"]].copy() if _g_chg else _gdf.copy()
                    if _g_st != "All Shifts":
                        _gv = _gv[_gv["Shift Type"] == _g_st]
                    if _g_dir == "Bullish":
                        _gv = _gv[_gv["Broad (Eq-All)"].str.contains(r"1\.|2\.|3\.") | _gv["Cross-Tier (Eq-All)"].str.contains("Outperformer in")]
                    elif _g_dir == "Bearish":
                        _gv = _gv[_gv["Broad (Eq-All)"].str.contains(r"4\.|5\.|6\.") | _gv["Cross-Tier (Eq-All)"].str.contains("Underperformer in")]
                    _gcols = [c for c in ["Name", "Stocks", "Shift Type", "7-Regime Shift (Eq)", "7-Regime Shift (MCap)", "Cross-Tier Shift (Eq)", "Cross-Tier Shift (MCap)", "Abs Price State", "Action Bias", "Flow Conviction", "Broad SE-Tac", "RASI"] if c in _gv.columns]
                    st.caption(f"Showing **{len(_gv)}** {_g_lvl_lbl} (of **{len(_gdf)}** evaluated).")
                    st.download_button("📥 Download Group Shifts CSV", _gv[_gcols].to_csv(index=False).encode("utf-8-sig"), f"group_shifts_{tf}.csv", "text/csv", key="dl_grp_shifts")
                    if _gv.empty:
                        st.info(f"No {_g_lvl_lbl} match the active shift filters on this bar.")
                    else:
                        _render_smart_table(style_heatmap(_gv[_gcols], pct_cols, signed_cols), use_container_width=True, height=360)
                else:
                    st.info("Not enough historical bars to evaluate group shifts.")
        st.divider()
        st.caption(f"Timeframe: **{tf}** | Detects fresh **T-1 → T** flips across both **7-Regime** and **Cross-Tier** setups.")
        _wl_global = st.text_input("🔔 Watchlist Alert Tickers (comma-separated, applies to both scans below)", "", key="t6_wl_all")
        _wset = {x.strip().upper() for x in _wl_global.split(",") if x.strip()}

        st.markdown("### 1️⃣ NSE F&O Universe — Regime Shift Scan & Alerts")
        _fno_syms = fetch_nse_fno_symbols(tuple(sorted(_sctx[1]["symbol"].dropna().unique())))
        st.caption(f"Official NSE F&O Universe: **{len(_fno_syms)}** stocks")
        if st.checkbox("⚡ Run NSE F&O Shift Scan", value=False, key="t6_run_fno"):
            if not _fno_syms:
                st.warning("Could not load NSE F&O symbol list right now. Try again shortly.")
            else:
                _fc1, _fc2 = st.columns([1.1, 2.2])
                _fno_chg = _fc1.checkbox("Only Fresh T-1 → T Shifts", value=True, key="fno_only_chg")
                _fno_st = _fc2.pills("F&O Shift Type", ["All Shifts", "🔥 Both (7-Regime + Cross-Tier)", "📊 7-Regime Shift", "🧭 Cross-Tier Shift"], default="All Shifts", key="fno_stype_pill")
                _fno_dir = st.pills("F&O Direction", ["All", "Bullish", "Bearish"], default="All", key="fno_dir_pill")
                with st.spinner("Scanning NSE F&O universe for T-1 → T shifts..."):
                    _fdf = compute_t1_shifts(_sctx[0], _sctx[1], _sctx[1], _sctx[-1], _sctx[-1], tuple(_fno_syms), tf, vol_lookback, m_trio, se_trio, _sctx[9], is_nse, str(_sctx[0]["date"].max()))
                if not _fdf.empty:
                    _fv = _fdf[_fdf["Changed"]].copy() if _fno_chg else _fdf.copy()
                    if _fno_st != "All Shifts": _fv = _fv[_fv["Shift Type"] == _fno_st]
                    if _fno_dir == "Bullish": _fv = _fv[_fv["Broad (Eq-All)"].str.contains("1\.|2\.|3\.") | _fv["Cross-Tier (Eq-All)"].str.contains("Outperformer in")]
                    elif _fno_dir == "Bearish": _fv = _fv[_fv["Broad (Eq-All)"].str.contains("4\.|5\.|6\.") | _fv["Cross-Tier (Eq-All)"].str.contains("Underperformer in")]
                    if _wset: _fv = _fv[_fv["Name"].isin(_wset)]
                    _fcols = [c for c in ["Name", "Basic Industry", "Shift Type", "7-Regime Shift (Eq)", "7-Regime Shift (MCap)", "Cross-Tier Shift (Eq)", "Cross-Tier Shift (MCap)", "Abs Price State", "Action Bias", "Flow Conviction", "Broad SE-Tac", "Peer SE-Tac", "Vol vs 5P%", "Deliv %"] if c in _fv.columns]
                    st.caption(f"Showing **{len(_fv)}** F&O stocks (of **{len(_fdf)}** evaluated).")
                    st.download_button("📥 Download F&O Shifts CSV", _fv[_fcols].to_csv(index=False).encode("utf-8-sig"), f"fno_shifts_{tf}.csv", "text/csv", key="dl_fno_csv")
                    if _fv.empty: st.info("No F&O stocks match the selected filters on this bar.")
                    else: _render_smart_table(style_heatmap(_fv[_fcols], pct_cols, signed_cols), use_container_width=True, height=380)

        st.divider()
        st.markdown("### 2️⃣ Normal Universe — Regime Shift Scan & Alerts")
        _dft, _sm, _adf, _vm, _gc, _imap, _iraw, _cbl, _uoi, _swt, _rw, _mdf = _sctx[:12]
        _g_opts = df_t5["Name"].tolist() if ("df_t5" in locals() and not df_t5.empty) else (res_df["Name"].tolist() if not res_df.empty else [])
        _all_eq = _imap.get("All NSE Listed (EQ)", [])
        _n_opts = ["🌐 All Scoped Stocks"] + (["All NSE Listed (EQ)"] if _all_eq and "All NSE Listed (EQ)" not in _g_opts else []) + _g_opts
        _sel_ng = st.selectbox("Select Group / Index / Industry to Scan Shifts", _n_opts, index=0, key="t6_norm_grp")
        if _sel_ng == "🌐 All Scoped Stocks": _norm_syms = _sm["symbol"].dropna().unique().tolist()
        elif _sel_ng == "All NSE Listed (EQ)": _norm_syms = _all_eq
        elif _vm == "All Indices Overview": _norm_syms = _imap.get(_sel_ng, [])
        elif _vm == "All Basic Industries": _norm_syms = _sm[_sm["basic_industry"] == _sel_ng]["symbol"].tolist()
        else: _norm_syms = _adf[_adf[_gc] == _sel_ng]["symbol"].tolist() if _gc in _adf.columns else []
        _norm_syms = tuple(sorted(set(_norm_syms)))
        if st.checkbox(f"🌐 Run Normal Universe Shift Scan for {_sel_ng} ({len(_norm_syms)} stocks)", value=False, key="t6_run_norm"):
            _scan_n = tuple(sorted(_wset & set(_norm_syms))) if _wset else _norm_syms
            _nc1, _nc2 = st.columns([1.1, 2.2])
            _n_chg = _nc1.checkbox("Only Fresh T-1 → T Shifts", value=True, key="norm_only_chg")
            _n_st = _nc2.pills("Normal Shift Type", ["All Shifts", "🔥 Both (7-Regime + Cross-Tier)", "📊 7-Regime Shift", "🧭 Cross-Tier Shift"], default="All Shifts", key="norm_stype_pill")
            _n_dir = st.pills("Normal Direction", ["All", "Bullish", "Bearish"], default="All", key="norm_dir_pill")
            with st.spinner(f"Scanning {len(_scan_n)} stocks in {_sel_ng} for T-1 → T shifts..."):
                _ndf = compute_t1_shifts(_dft, _mdf, _mdf, _sctx[-1], _sctx[-1], _scan_n, tf, vol_lookback, m_trio, se_trio, _rw, is_nse)
            if not _ndf.empty:
                _nv = _ndf[_ndf["Changed"]].copy() if _n_chg else _ndf.copy()
                if _n_st != "All Shifts": _nv = _nv[_nv["Shift Type"] == _n_st]
                if _n_dir == "Bullish": _nv = _nv[_nv["Broad (Eq-All)"].str.contains("1\.|2\.|3\.") | _nv["Cross-Tier (Eq-All)"].str.contains("Outperformer in")]
                elif _n_dir == "Bearish": _nv = _nv[_nv["Broad (Eq-All)"].str.contains("4\.|5\.|6\.") | _nv["Cross-Tier (Eq-All)"].str.contains("Underperformer in")]
                _ncols = [c for c in ["Name", "Basic Industry", "Shift Type", "7-Regime Shift (Eq)", "7-Regime Shift (MCap)", "Cross-Tier Shift (Eq)", "Cross-Tier Shift (MCap)", "Abs Price State", "Action Bias", "Flow Conviction", "Broad SE-Tac", "Peer SE-Tac", "Vol vs 5P%", "Deliv %"] if c in _nv.columns]
                st.caption(f"Showing **{len(_nv)}** stocks (of **{len(_ndf)}** evaluated in **{_sel_ng}**).")
                st.download_button("📥 Download Normal Universe Shifts CSV", _nv[_ncols].to_csv(index=False).encode("utf-8-sig"), f"normal_shifts_{_sel_ng}_{tf}.csv", "text/csv", key="dl_norm_csv")
                if _nv.empty: st.info("No stocks in this selection match the active shift filters on this bar.")
                else: _render_smart_table(style_heatmap(_nv[_ncols], pct_cols, signed_cols), use_container_width=True, height=400)

    st.download_button(
        label="📦 Export Full Combined Dataset (All Metrics CSV)",
        data=exp_df.to_csv(index=False).encode("utf-8"),
        file_name=f"full_breadth_report_{tf_tag}.csv",
        mime="text/csv",
        key="dl_all_combined",
    )

@st.fragment
def render_weighting_comparison_section(res_df, df_tf, idx_raw, indices_map, meta, scoped_meta, active_df, view_mode, group_col, peer_col, peer_groups, parent_name, parent_syms, broad_bench_short_name, custom_bench_label, use_official_idx, auto_parent, synth_wt_mode, tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse):
    with st.expander("⚖️ Side-by-Side Weighting Comparison (Equal vs. MCap vs. Flow)", expanded=False):
        if not st.checkbox("Load / Show Comparison Tables", value=False, key="show_wt_cmp"):
            st.caption("Check above to compare Equal vs. MCap RS, % Stocks vs. % MCap Breadth, and All RASI Flows side by side.")
            return
        alt_wt = "MCap" if synth_wt_mode == "Equal" else "Equal"
        _b_alt = resolve_benchmark_px(custom_bench_label, indices_map, meta, df_tf, idx_raw, tf, use_official_idx, alt_wt)
        alt_rows = []
        if view_mode == "All Indices Overview":
            _ew_b = resolve_benchmark_px(custom_bench_label, indices_map, meta, df_tf, idx_raw, tf, use_official_idx, "Equal")
            _mc_b = resolve_benchmark_px(custom_bench_label, indices_map, meta, df_tf, idx_raw, tf, use_official_idx, "MCap")
            _eq_r, _mc_r = [], []
            for nm, syms in sorted(indices_map.items()):
                ov = get_stitched_index_series(idx_raw, nm, tf, df_tf, syms, "MCap")[0] if use_official_idx else None
                s1 = evaluate_group_snapshot(df_tf, syms, _ew_b, _ew_b, tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, "Equal", None)
                s2 = evaluate_group_snapshot(df_tf, syms, _mc_b, _mc_b, tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, "MCap", ov)
                if s1: _eq_r.append({"Name": nm, **s1})
                if s2: _mc_r.append({"Name": nm, **s2})
        elif view_mode == "All Basic Industries":
            pc = {k: build_synthetic_index_series(df_tf[df_tf["symbol"].isin(sy)], alt_wt) for k, sy in peer_groups.items()}
            for nm, gdf in scoped_meta.groupby("basic_industry"):
                pg = gdf[peer_col].dropna().iloc[0] if not gdf[peer_col].dropna().empty else None
                ppx = pc.get(pg, _b_alt) if auto_parent and pg else _b_alt
                sn = evaluate_group_snapshot(df_tf, gdf["symbol"].tolist(), _b_alt, ppx, tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, alt_wt)
                if sn: alt_rows.append({"Name": nm, **sn})
        else:
            ppx = build_synthetic_index_series(df_tf[df_tf["symbol"].isin(parent_syms)], alt_wt) if parent_name != broad_bench_short_name else _b_alt
            for nm, gdf in active_df.groupby(group_col):
                sn = evaluate_group_snapshot(df_tf, gdf["symbol"].tolist(), _b_alt, ppx, tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, alt_wt)
                if sn: alt_rows.append({"Name": nm, **sn})
        base = res_df.set_index("Name")
        if view_mode == "All Indices Overview":
            eq_df, mc_df = pd.DataFrame(_eq_r).set_index("Name"), pd.DataFrame(_mc_r).set_index("Name")
        else:
            alt_df = pd.DataFrame(alt_rows).set_index("Name") if alt_rows else pd.DataFrame()
            eq_df, mc_df = (base, alt_df) if synth_wt_mode == "Equal" else (alt_df, base)
        ta, tp, tb, tc = st.tabs(["📊 Broad RS (Equal vs. MCap)", "🧬 Parent RS (Equal vs. MCap)", "📈 Technical Breadth (%Stk vs. %MCap)", "🌊 RASI Flow Weighting"])
        with tp:
            if not eq_df.empty and not mc_df.empty:
                rp_df = pd.DataFrame({"Stocks": base["Stocks"]}, index=base.index)
                sgn_p, sp_p = [], []
                for m, l in [("Peer M-Tac","Peer M-Tac"),("Peer M-Str","Peer M-Str"),("Peer SE-Tac","Peer SE-Tac"),("Peer SE-Str","Peer SE-Str")]:
                    if m in eq_df and m in mc_df:
                        rp_df[f"Eq {l}"], rp_df[f"MCap {l}"] = eq_df[m], mc_df[m]
                        rp_df[f"{l} Spread"] = (mc_df[m] - eq_df[m]).round(2)
                        sgn_p += [f"Eq {l}", f"MCap {l}"]; sp_p.append(f"{l} Spread")
                dfp = rp_df.reset_index()
                _render_smart_table(style_heatmap(dfp, [], sgn_p, sp_p), use_container_width=True, height=380)
                st.download_button("📥 Export Parent RS Comparison (CSV)", dfp.to_csv(index=False).encode("utf-8"), f"parent_rs_cmp_{tf}.csv", "text/csv", key="dl_cmp_p")
        with ta:
            if not eq_df.empty and not mc_df.empty:
                ra = pd.DataFrame({"Stocks": base["Stocks"]}, index=base.index)
                sgn_a, sp_a = [], []
                for m, l in [("Broad M-Tac","M-Tac"),("Broad M-Str","M-Str"),("Broad SE-Tac","SE-Tac"),("Broad SE-Str","SE-Str")]:
                    if m in eq_df and m in mc_df:
                        ra[f"Eq {l}"], ra[f"MCap {l}"] = eq_df[m], mc_df[m]
                        ra[f"{l} Spread"] = (mc_df[m] - eq_df[m]).round(2)
                        sgn_a += [f"Eq {l}", f"MCap {l}"]; sp_a.append(f"{l} Spread")
                dfa = ra.reset_index()
                _render_smart_table(style_heatmap(dfa, [], sgn_a, sp_a), use_container_width=True, height=380)
                st.download_button("📥 Export RS Weighting Comparison (CSV)", dfa.to_csv(index=False).encode("utf-8"), f"rs_weighting_cmp_{tf}.csv", "text/csv", key="dl_cmp_a")
        with tb:
            rb = pd.DataFrame({"Stocks": base["Stocks"]}, index=base.index)
            pct_b, sp_b = [], []
            rp = 21 if tf == "Weekly" else (13 if tf == "Monthly" else 55)
            sps = [12, 24, 36, 60] if tf == "Monthly" else [20, 50, 100, 200]
            pairs = [("Tac","Tac Stocks%","Tac MCap%"),("Str","Str Stocks%","Str MCap%"),(f"RS{rp}>0",f"RS{rp}>0%_Stocks",f"RS{rp}>0%_MCap"),("RSI>50","RSI>50 %_Stocks","RSI>50 %_MCap")] + [(f"SMA{x}",f"SMA {x}%_Stocks",f"SMA {x}%_MCap") for x in sps]
            for lb, cs, cm in pairs:
                if cs in base and cm in base:
                    rb[f"{lb} %Stk"], rb[f"{lb} %MCap"] = base[cs], base[cm]
                    rb[f"{lb} Spread"] = (base[cm] - base[cs]).round(1)
                    pct_b += [f"{lb} %Stk", f"{lb} %MCap"]; sp_b.append(f"{lb} Spread")
            dfb = rb.reset_index()
            _render_smart_table(style_heatmap(dfb, pct_b, [], sp_b), use_container_width=True, height=380)
            st.download_button("📥 Export Breadth Comparison (CSV)", dfb.to_csv(index=False).encode("utf-8"), f"breadth_wt_cmp_{tf}.csv", "text/csv", key="dl_cmp_b")
        with tc:
            rc_cols = [c for c in ["Name","Stocks","RASI Eq","RASI Eq Chg","RASI MCap","RASI MCap Chg","RASI Vol","RASI Vol Chg","RASI Del","RASI Del Chg"] if c in res_df.columns]
            dfc = res_df[rc_cols].copy()
            _render_smart_table(style_heatmap(dfc, [], [c for c in rc_cols if c not in ("Name","Stocks")]), use_container_width=True, height=380)
            st.download_button("📥 Export RASI Flow Comparison (CSV)", dfc.to_csv(index=False).encode("utf-8"), f"rasi_flow_cmp_{tf}.csv", "text/csv", key="dl_cmp_c")

@st.fragment
def render_chart_selector_section(df_tf, rows_data, chart_target_name, chart_target_syms, scoped_meta, view_mode, indices_map, active_df, group_col, broad_bench_px, broad_bench_short_name, parent_px_for_chart, parent_name_for_chart, tf, vol_lookback, m_trio, se_trio, is_nse, idx_raw=None, use_official_idx=True, synth_wt_mode="Equal"):
    p_px, p_nm = parent_px_for_chart, parent_name_for_chart
    st.divider()
    st.subheader("📈 Graphical Analysis (Price, Dual RS, RASI & Nested Volume/Delivery)")

    with st.form("chart_controls_form"):
        g1, g2, g3 = st.columns([2.0, 1.5, 1.0])
        with g1:
            table_choices = [f"[Group] {chart_target_name}"] + [f"[Row] {r['Name']}" for r in rows_data]
            picked_chart_item = st.selectbox("Select Group / Row to Plot", table_choices)
        with g2:
            all_stock_choices = ["None (Use Group Above)"] + sorted((scoped_meta["symbol"] if "scoped_meta" in locals() else active_df["symbol"]).tolist())
            picked_stock = st.selectbox("Or Search Any Individual Stock", all_stock_choices)
        with g3:
            p1_wt_choice = st.radio("Pane 1 Index Weighting", ["Equal-Weighted", "MCap-Weighted", "Overlay Both (Base 100)"], index=0 if synth_wt_mode == "Equal" else 1, horizontal=True)
            selected_emas = st.multiselect("Pane 1 EMAs", [5, 13, 26, 50, 100, 200], default=[5, 13, 26, 50, 100, 200])
            rs_wt_choice = st.radio("Panes 3 & 4 RS Weighting", ["Equal-Weighted", "MCap-Weighted", "Overlay Both"], index=0 if synth_wt_mode == "Equal" else 1, horizontal=True)
            rasi_opts_p3 = ["Equal", "MCap", "Volume", "Delivery"] if is_nse else ["Equal", "MCap", "Volume"]
            selected_rasi_modes = st.multiselect("Pane 3 RASI Curves", rasi_opts_p3, default=["Equal", "Delivery"] if is_nse else ["Equal", "Volume"])
            show_bar_labels = st.checkbox("Show Deliv % on Bars", value=True)
            breadth_plot_choice = st.radio("Pane 6 Breadth %", ["% Stocks", "% MCap"], index=0 if st.session_state.get("breadth_mode_choice", "% Stocks") == "% Stocks" else 1, horizontal=True)
            breadth_mode = "MCap" if breadth_plot_choice == "% MCap" else "Stocks"
            rs_lbl = f"RS{21 if tf == 'Weekly' else (13 if tf == 'Monthly' else 55)}>0%"
            sm_lbls = [f"SMA{x}%" for x in ([12, 24, 36, 60] if tf == "Monthly" else [20, 50, 100, 200])]
            b_opts = ["Tactical (5P)", "Structural (10P)", rs_lbl, "RSI>50%"] + sm_lbls
            sel_b_curves = st.multiselect("Pane 6 Breadth Curves", b_opts, default=["Tactical (5P)", "Structural (10P)"])
            sel_rs_sets = st.multiselect("Pane 3 & 4 RS Sets", ["Broad RS", "Parent RS", "Raw Ratio & EMAs", "Individual SE (13/21/55)"], default=["Broad RS", "Parent RS"])
            if st.session_state.get("breadth_mode_choice") != breadth_plot_choice:
                st.session_state["breadth_mode_choice"] = breadth_plot_choice

        st.form_submit_button("📊 Update Chart", type="primary")
    if picked_stock != "None (Use Group Above)":
        final_chart_name = picked_stock
        final_chart_syms = [picked_stock]
        _sym_only = picked_stock.split(" - ")[0].strip()
        _sm_r = scoped_meta[scoped_meta["symbol"] == _sym_only]
        if not _sm_r.empty:
            _r0 = _sm_r.iloc[0]
            _trail = " → ".join([str(_r0[c]) for c in ["macro_sector","sector","industry","basic_industry"] if c in _r0 and pd.notna(_r0[c])])
            _idxs = sorted([k for k, v in indices_map.items() if _sym_only in v])
            _idx_s = f"  |  🏛️ Indices: **{", ".join(_idxs)}**" if _idxs else ""
            st.info(f"🧭 **{_sym_only}** Classification: **{_trail}**{_idx_s}")
            if "basic_industry" in _r0 and pd.notna(_r0["basic_industry"]) and st.button(f"⬆️ Jump Hierarchy to {_r0['basic_industry']}", key="jump_hier_btn"):
                st.session_state["vm_radio"] = "Drill-Down Hierarchy"
                for _sk, _sc in [("sel_macro_box","macro_sector"),("sel_sec_box","sector"),("sel_ind_box","industry"),("sel_basic_box","basic_industry")]:
                    if _sc in _r0 and pd.notna(_r0[_sc]): st.session_state[_sk] = str(_r0[_sc])
                st.rerun()
        if not _sm_r.empty and "basic_industry" in _sm_r.columns:
            _p_bi = str(_sm_r["basic_industry"].iloc[0])
            _p_sy = scoped_meta[scoped_meta["basic_industry"] == _p_bi]["symbol"].tolist()
            if _p_sy:
                p_px = build_synthetic_index_series(df_tf[df_tf["symbol"].isin(_p_sy)], synth_wt_mode)
                p_nm = _p_bi
    elif picked_chart_item.startswith("[Row] "):
        row_name = picked_chart_item.replace("[Row] ", "", 1)
        final_chart_name = row_name
        if view_mode == "All Indices Overview":
            final_chart_syms = indices_map.get(row_name, list())
        else:
            row_sub = active_df[active_df[group_col] == row_name]
            final_chart_syms = row_sub["symbol"].tolist()
            if not row_sub.empty:
                p_col = (locals().get("peer_col") or "industry") if view_mode == "All Basic Industries" else {"basic_industry": "industry", "industry": "sector", "sector": "macro_sector"}.get(group_col, "")
                if p_col in row_sub.columns and not row_sub[p_col].dropna().empty:
                    p_lbl = str(row_sub[p_col].dropna().iloc[0])
                    p_syms = active_df[active_df[p_col] == p_lbl]["symbol"].tolist()
                    if p_syms:
                        p_px = build_synthetic_index_series(df_tf[df_tf["symbol"].isin(p_syms)], synth_wt_mode)
                        p_nm = p_lbl
    else:
        final_chart_name = chart_target_name
        final_chart_syms = chart_target_syms

    if 'p_px' not in locals(): p_px, p_nm = parent_px_for_chart, parent_name_for_chart
    _c_p1_wt = "MCap" if p1_wt_choice == "MCap-Weighted" else "Equal"
    _c_rs_wt = "MCap" if rs_wt_choice == "MCap-Weighted" else "Equal"
    _sub_c = df_tf[df_tf["symbol"].isin(final_chart_syms)]
    stitched_res = get_stitched_index_series(idx_raw, final_chart_name, tf, df_tf, final_chart_syms, "MCap") if (use_official_idx and final_chart_name in indices_map) else (None, None)
    _eq_px_c = build_synthetic_index_series(_sub_c, "Equal") if len(final_chart_syms) > 1 else None
    _mc_px_c = (stitched_res[0] if (stitched_res[0] is not None and len(stitched_res[0]) >= 5) else build_synthetic_index_series(_sub_c, "MCap")) if len(final_chart_syms) > 1 else None
    _p1_ov = _mc_px_c if _c_p1_wt == "MCap" else None
    _p1_alt = _mc_px_c if _c_p1_wt == "Equal" else _eq_px_c
    _rb_eq = resolve_benchmark_px(broad_bench_short_name, indices_map, scoped_meta, df_tf, idx_raw, tf, use_official_idx, "Equal")
    _rb_mc = resolve_benchmark_px(broad_bench_short_name, indices_map, scoped_meta, df_tf, idx_raw, tf, use_official_idx, "MCap")
    _use_rb = _rb_mc if _c_rs_wt == "MCap" else _rb_eq
    _alt_rb = _rb_mc if _c_rs_wt == "Equal" else _rb_eq
    _p_syms_all = indices_map[p_nm] if p_nm in indices_map else scoped_meta[scoped_meta.apply(lambda r: p_nm in (str(r.get("macro_sector","")), str(r.get("sector","")), str(r.get("industry","")), str(r.get("basic_industry",""))), axis=1)]["symbol"].tolist()
    _use_rp = _use_rb if p_nm == broad_bench_short_name else (build_synthetic_index_series(df_tf[df_tf["symbol"].isin(_p_syms_all)], _c_rs_wt) if _p_syms_all else p_px)
    _rs_tgt_px = _mc_px_c if _c_rs_wt == "MCap" else _eq_px_c
    render_four_pane_chart(
        df_tf=df_tf,
        symbols=final_chart_syms,
        title_name=final_chart_name,
        broad_bench_px=_use_rb,
        broad_bench_name=broad_bench_short_name,
        parent_bench_px=_use_rp,
        parent_bench_name=p_nm,
        tf=tf,
        vol_lookback=vol_lookback,
        m_trio=m_trio,
        se_trio=se_trio,
        is_nse=is_nse,
        show_bar_labels=show_bar_labels,
        selected_rasi_modes=selected_rasi_modes,
        official_px_override=_p1_ov,
        synth_wt_mode=_c_p1_wt,
        selected_emas=selected_emas,
        breadth_mode=breadth_mode,
        selected_breadth_curves=sel_b_curves,
        selected_rs_sets=sel_rs_sets,
        p1_wt_mode=p1_wt_choice,
        alt_px_series=_p1_alt,
        alt_rs_broad_px=_alt_rb,
        alt_rs_parent_px=(
            _alt_rb if p_nm == broad_bench_short_name else (
                build_synthetic_index_series(
                    df_tf[df_tf["symbol"].isin(
                        indices_map[p_nm] if p_nm in indices_map else (
                            scoped_meta[scoped_meta.apply(lambda r: p_nm in (str(r.get("macro_sector","")), str(r.get("sector","")), str(r.get("industry","")), str(r.get("basic_industry",""))), axis=1)]["symbol"].tolist()
                        )
                    )],
                    "MCap" if _c_rs_wt == "Equal" else "Equal"
                )
            )
        ),
        rs_wt_mode=rs_wt_choice,
        rs_target_px=_rs_tgt_px,
    )
    if stitched_res[1]:
        st.caption(stitched_res[1])

def main():
    st.title("📊 Institutional Market Breadth & RASI Terminal")

    c_mkt, c_tf, c_vol, c_wt = st.columns([1.2, 1.1, 1.0, 1.2])
    with c_mkt:
        market = os.environ.get("LOCKED_MARKET", "India NSE")
        st.markdown(f"**Market:** {market}")
        st.link_button("🇺🇸 Open US Market Terminal" if market == "India NSE" else "🇮🇳 Open India NSE Terminal", "https://us-market-breadth-terminal.streamlit.app" if market == "India NSE" else "https://market-breadth-terminal-7zkvzekxsk3jsm9zxeapcj.streamlit.app")
    with st.form("top_controls_form"):
        c_tf, c_vol, c_wt, c_dt = st.columns(4)
        with c_tf:
            tf = st.selectbox("Timeframe", ["Daily", "Weekly", "Monthly"], index=0)
        with c_vol:
            vol_lookback = st.selectbox("Vol/Del Lookback", [5, 20], index=0)
        with c_wt:
            is_nse = market == "India NSE"
            rasi_opts = ["Equal", "MCap", "Volume", "Delivery"] if is_nse else ["Equal", "MCap", "Volume"]
            rasi_weight = st.selectbox("RASI Weighting", rasi_opts, index=0)
        with c_dt:
            as_of_date = st.date_input("As-Of Date", value=None, help="Blank = latest date; pick a past date for historical snapshot")
        st.form_submit_button("✅ Apply Settings")

    status_all = load_status()
    mkt_key = "NSE" if is_nse else "US"
    mkt_status = status_all.get(mkt_key, {})
    if mkt_status:
        if mkt_status.get("is_latest", False):
            st.success(f"✅ {mkt_status.get('message', '')} (Checked: {mkt_status.get('checked_at_utc', '')})")
        else:
            st.warning(f"⚠️ {mkt_status.get('message', 'Today/latest data not updated yet.')}")

    df_raw, hier, idx_raw = load_market_data(market, tf)
    if df_raw.empty or not hier:
        st.error(f"No dataset found for {market} yet. Run the GitHub Actions workflow first.")
        return

    if as_of_date is not None:
        _cut = pd.Timestamp(as_of_date)
        df_raw = df_raw[df_raw["date"] <= _cut]
        if idx_raw is not None and not idx_raw.empty and "date" in idx_raw.columns:
            idx_raw = idx_raw[idx_raw["date"] <= _cut]
        if df_raw.empty:
            st.warning(f"No trading data on or before {as_of_date}. Pick a later date.")
            return
        st.info(f"📅 Historical Snapshot Mode — Showing data as of **{df_raw['date'].max().strftime('%Y-%m-%d')}** (clear As-Of Date to return to latest)")
    df_tf = resample_stock_df(df_raw, tf)
    indices_map = hier.get("indices", {})
    stocks_meta = hier.get("stocks", {})
    meta = pd.DataFrame.from_dict(stocks_meta, orient="index")
    meta.index.name = "symbol"
    meta = meta.reset_index()

    with st.expander("⚙️ Relative Strength (RS) & Benchmark Settings", expanded=False):
        with st.form("rs_bench_form"):
            r1, r2 = st.columns([1.5, 1.0])
            default_bench = "Nifty 500" if is_nse else "S&P 500"
            all_bench_options = [f"[Index] {k}" for k in indices_map.keys()]
            for tier_col, prefix in [("macro_sector", "[Macro]"), ("sector", "[Sector]"), ("industry", "[Industry]"), ("basic_industry", "[Basic Ind]")]:
                if tier_col in meta.columns:
                    for val in sorted(meta[tier_col].dropna().unique()):
                        all_bench_options.append(f"{prefix} {val}")

            def_idx = next((i for i, x in enumerate(all_bench_options) if default_bench in x), 0)
            with r1:
                custom_bench_label = st.selectbox("Primary RS Benchmark (Searchable)", all_bench_options, index=def_idx)
            with r2:
                synth_wt_choice = st.selectbox("RS Weighting Basis (Applies to Both Target & Primary Benchmark)", ["Equal-Weighted (Default)", "MCap"], index=0, help="Apples-to-Apples RS Rule: Selecting Equal-Weighted builds synthetic equal-weight indices for BOTH the target group/index and Primary Benchmark. Selecting MCap uses official exchange MCap indices (or synthetic MCap weights) for BOTH across all tabs & charts. (Dual Eq-All & MCap-All columns always compute both pairs in parallel.)")
                synth_wt_mode = "MCap" if synth_wt_choice.startswith("MCap") else "Equal"
                use_official_idx = (synth_wt_mode == "MCap")
                auto_parent = st.checkbox("Auto-Benchmark Against Parent Group", value=True)

            st.markdown("**Mansfield RS Baselines (EMA):**")
            m_c1, m_c2, m_c3 = st.columns(3)
            m_opts = [5, 13, 26, 50, 100, 200]
            m_short = m_c1.selectbox("Mansfield Short", m_opts, index=1)
            m_mid = m_c2.selectbox("Mansfield Mid", m_opts, index=3)
            m_long = m_c3.selectbox("Mansfield Long", m_opts, index=5)

            st.markdown("**StockEdge RS Periods (Lookback):**")
            s_c1, s_c2, s_c3 = st.columns(3)
            se_opts = [5, 13, 21, 34, 55, 89, 123]
            se_short = s_c1.selectbox("StockEdge Short", se_opts, index=1)
            se_mid = s_c2.selectbox("StockEdge Mid", se_opts, index=2)
            se_long = s_c3.selectbox("StockEdge Long", se_opts, index=4)
            st.caption("⚖️ **Active RS Rule:** **" + ("Equal-Weighted Target ÷ Equal-Weighted Benchmark" if synth_wt_mode=="Equal" else "Official/MCap Target ÷ Official/MCap Benchmark") + "** across all tabs & charts (while **Eq-All** & **MCap-All** columns always track both pairs side-by-side).")
            st.form_submit_button("✅ Apply RS & Benchmark Settings")

    m_trio = [m_short, m_mid, m_long]
    se_trio = [se_short, se_mid, se_long]
    use_official_idx = (synth_wt_mode == "MCap")
    broad_bench_px = resolve_benchmark_px(custom_bench_label, indices_map, meta, df_tf, idx_raw, tf, use_official_idx, synth_wt_mode)
    broad_bench_short_name = custom_bench_label.split("] ", 1)[-1]

    st.subheader("🧭 Interactive Hierarchy Drill-Down")
    with st.form("ctrl_batch_form"):
        d1, d2, d3 = st.columns(3)
    with d1:
        view_mode = st.radio("View Level", ["All Indices Overview", "All Basic Industries", "Drill-Down Hierarchy"], horizontal=True, key="vm_radio")
    with d2:
        index_list = ["All Universe"] + sorted(indices_map.keys())
        def_i = index_list.index("Nifty 500") if (is_nse and "Nifty 500" in index_list) else (index_list.index("S&P 500") if "S&P 500" in index_list else 0)
        sel_index = st.selectbox("1. Select Index Scope", index_list, index=def_i)
    with d3:
        bm_form_val = st.radio("Breadth Weighting Mode", ["% Stocks", "% MCap"], index=0, horizontal=True, key="bm_form_val")

        st.form_submit_button("🚀 Apply View & Filters", type="primary")
    scoped_syms = set(df_tf["symbol"]) if sel_index == "All Universe" else set(indices_map.get(sel_index, list()))
    for _hc in ["macro_sector","sector","industry","basic_industry"]:
        if _hc in meta.columns: meta[_hc] = meta[_hc].astype(str).str.strip().str.title()
    for _hc in ["symbol","macro_sector","sector","industry","basic_industry"]:
        if _hc in meta.columns: meta[_hc] = meta[_hc].fillna("").astype(str).str.strip()
    _vdf = df_tf[df_tf["close"] > 0]
    _max_dt = _vdf["date"].max()
    _grp_dt = _vdf.groupby("symbol")["date"].agg(["nunique", "max"])
    _live_syms = set(_grp_dt[(_grp_dt["nunique"] >= 2) & (_grp_dt["max"] >= _max_dt - pd.Timedelta(days=60))].index)
    meta = meta[meta["symbol"].isin(_live_syms)].copy()
    scoped_syms = [x for x in scoped_syms if x in _live_syms]
    scoped_meta = meta[meta["symbol"].isin(scoped_syms)].copy()

    rows_data = list()
    active_df = scoped_meta
    group_col = "macro_sector"

    if view_mode == "All Indices Overview":
        st.caption("Showing all tracked indices benchmarked against your selected primary benchmark.")
        for idx_name, idx_syms in sorted(indices_map.items()):
            off_ov = get_stitched_index_series(idx_raw, idx_name, tf, df_tf, idx_syms, "MCap")[0] if use_official_idx else None
            snap = evaluate_group_snapshot(
                df_tf, idx_syms, broad_bench_px, broad_bench_px, tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, synth_wt_mode, off_ov
            )
            if snap:
                rows_data.append({"Name": idx_name, **snap})
        chart_target_name = sel_index
        _act_s = set(df_tf["symbol"].unique()); chart_target_syms = [s for s in indices_map.get(sel_index, list(scoped_syms)) if s in _act_s] if sel_index in indices_map else list(scoped_syms)
        parent_px_for_chart = broad_bench_px
        parent_name_for_chart = broad_bench_short_name
    elif view_mode == "All Basic Industries":
        with d3:
            peer_tier_choice = st.selectbox(
                "Peer RS Benchmark Tier",
                [
                    "Auto (Immediate Parent Industry)",
                    "Tier 1: Macro Sector",
                    "Tier 2: Sector",
                    "Tier 3: Industry",
                    "Tier 4: Basic Industry (Self)",
                ],
                index=0,
            )
        tier_col_map = {
            "Auto (Immediate Parent Industry)": "industry",
            "Tier 1: Macro Sector": "macro_sector",
            "Tier 2: Sector": "sector",
            "Tier 3: Industry": "industry",
            "Tier 4: Basic Industry (Self)": "basic_industry",
        }
        peer_col = tier_col_map[peer_tier_choice]
        st.caption(f"Flat scan of all Basic Industries inside {sel_index} — Broad RS vs {broad_bench_short_name} | Peer RS vs each group's {peer_tier_choice}.")
        group_col = "basic_industry"
        active_df = scoped_meta
        peer_groups = {k: g["symbol"].tolist() for k, g in scoped_meta.groupby(peer_col)} if auto_parent else {}
        peer_px_cache = {k: build_synthetic_index_series(df_tf[df_tf["symbol"].isin(syms)], synth_wt_mode) for k, syms in peer_groups.items()}
        for grp_name, grp_df in scoped_meta.groupby("basic_industry"):
            g_syms = grp_df["symbol"].tolist()
            p_grp = grp_df[peer_col].dropna().iloc[0] if not grp_df[peer_col].dropna().empty else grp_name
            p_px = peer_px_cache.get(p_grp, broad_bench_px) if auto_parent else broad_bench_px
            snap = evaluate_group_snapshot(
                df_tf, g_syms, broad_bench_px, p_px, tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, synth_wt_mode
            )
            if snap:
                rows_data.append({"Name": grp_name, **snap})
        chart_target_name = sel_index
        chart_target_syms = list(scoped_syms)
        parent_px_for_chart = broad_bench_px
        parent_name_for_chart = broad_bench_short_name
    else:
        macro_opts = ["All Macro Sectors"] + sorted(scoped_meta["macro_sector"].dropna().unique().tolist())
        sel_macro = st.selectbox("2. Macro Sector", macro_opts, key="sel_macro_box")

        d4, d5, d6 = st.columns(3)
        sub_m1 = scoped_meta if sel_macro == "All Macro Sectors" else scoped_meta[scoped_meta["macro_sector"] == sel_macro]
        with d4:
            sec_opts = ["All Sectors"] + sorted(sub_m1["sector"].dropna().unique().tolist())
            sel_sec = st.selectbox("3. Sector", sec_opts, key="sel_sec_box")

        sub_m2 = sub_m1 if sel_sec == "All Sectors" else sub_m1[sub_m1["sector"] == sel_sec]
        with d5:
            ind_opts = ["All Industries"] + sorted(sub_m2["industry"].dropna().unique().tolist())
            sel_ind = st.selectbox("4. Industry", ind_opts, key="sel_ind_box")

        sub_m3 = sub_m2 if sel_ind == "All Industries" else sub_m2[sub_m2["industry"] == sel_ind]
        with d6:
            basic_opts = ["All Basic Industries"] + sorted(sub_m3["basic_industry"].dropna().unique().tolist())
            sel_basic = st.selectbox("5. Basic Industry", basic_opts, key="sel_basic_box")

        if sel_macro == "All Macro Sectors":
            group_col = "macro_sector"
            active_df = scoped_meta
            parent_syms = list(scoped_syms)
            parent_label = sel_index
        else:
            if sel_sec == "All Sectors":
                active_df, parent_label, tiers = sub_m1, sel_macro, ["sector", "industry", "basic_industry", "symbol"]
            elif sel_ind == "All Industries":
                active_df, parent_label, tiers = sub_m2, sel_sec, ["industry", "basic_industry", "symbol"]
            elif sel_basic == "All Basic Industries":
                active_df, parent_label, tiers = sub_m3, sel_ind, ["basic_industry", "symbol"]
            else:
                active_df = sub_m3[sub_m3["basic_industry"] == sel_basic]
                parent_label, tiers = sel_basic, ["symbol"]
            parent_syms = active_df["symbol"].tolist()
            group_col = tiers[-1]
            for t in tiers:
                if active_df[t].dropna().nunique() > 1:
                    group_col = t
                    break

        parent_px = build_synthetic_index_series(df_tf[df_tf["symbol"].isin(parent_syms)], synth_wt_mode) if auto_parent else broad_bench_px
        parent_name = parent_label if auto_parent else broad_bench_short_name

        for grp_name, grp_df in active_df.groupby(group_col):
            g_syms = grp_df["symbol"].tolist()
            snap = evaluate_group_snapshot(
                df_tf, g_syms, broad_bench_px, parent_px, tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, synth_wt_mode
            )
            if snap:
                rows_data.append({"Name": grp_name, **snap})

        chart_target_name = parent_label
        chart_target_syms = parent_syms
        _gp_df, _gp_nm = (sub_m3, sel_ind) if sel_basic != "All Basic Industries" and sel_ind != "All Industries" else ((sub_m2, sel_sec) if sel_ind != "All Industries" else ((sub_m1, sel_macro) if sel_sec != "All Sectors" else (scoped_meta, broad_bench_short_name)))
        parent_name_for_chart = _gp_nm if (auto_parent and _gp_nm != "All Macro Sectors") else broad_bench_short_name
        parent_px_for_chart = build_synthetic_index_series(df_tf[df_tf["symbol"].isin(_gp_df["symbol"])], synth_wt_mode) if parent_name_for_chart != broad_bench_short_name else broad_bench_px

    def _build_wt(_tf, _wt):
        _dft = resample_stock_df(df_raw, _tf)
        _bpx = resolve_benchmark_px(custom_bench_label, indices_map, meta, _dft, idx_raw, _tf, use_official_idx, _wt)
        out = []
        psn = None
        if view_mode == "All Indices Overview":
            for nm, syms in sorted(indices_map.items()):
                ov = get_stitched_index_series(idx_raw, nm, _tf, _dft, syms, "MCap")[0] if (use_official_idx and _wt=="MCap") else None
                sn = evaluate_group_snapshot(_dft, syms, _bpx, _bpx, _tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, _wt, ov)
                if sn:
                    if psn: sn.update({"Par Tac %":psn["Tac Stocks%" if _wt=="Equal" else "Tac MCap%"],"Par Str %":psn["Str Stocks%" if _wt=="Equal" else "Str MCap%"],"Par Tac Chg":psn["Tac Stocks Chg" if _wt=="Equal" else "Tac MCap Chg"],"Par Broad M-Str":psn["Broad M-Str"],"Par Broad SE-Tac":psn["Broad SE-Tac"]})
                    out.append({"Name": nm, **sn})
        elif view_mode == "All Basic Industries":
            pc = {k: build_synthetic_index_series(_dft[_dft["symbol"].isin(sy)], _wt) for k, sy in peer_groups.items()}
            for nm, gdf in scoped_meta.groupby("basic_industry"):
                pg = gdf[peer_col].dropna().iloc[0] if not gdf[peer_col].dropna().empty else None
                ppx = pc.get(pg, _bpx) if auto_parent and pg else _bpx
                psn = evaluate_group_snapshot(_dft, peer_groups[pg], _bpx, _bpx, _tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, _wt) if (auto_parent and pg and pg in peer_groups) else None
                sn = evaluate_group_snapshot(_dft, gdf["symbol"].tolist(), _bpx, ppx, _tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, _wt)
                if sn:
                    if psn: sn.update({"Par Tac %":psn["Tac Stocks%" if _wt=="Equal" else "Tac MCap%"],"Par Str %":psn["Str Stocks%" if _wt=="Equal" else "Str MCap%"],"Par Tac Chg":psn["Tac Stocks Chg" if _wt=="Equal" else "Tac MCap Chg"],"Par Broad M-Str":psn["Broad M-Str"],"Par Broad SE-Tac":psn["Broad SE-Tac"]})
                    out.append({"Name": nm, **sn})
        else:
            ppx = build_synthetic_index_series(_dft[_dft["symbol"].isin(parent_syms)], _wt) if parent_name != broad_bench_short_name else _bpx
            psn = evaluate_group_snapshot(_dft, parent_syms, _bpx, _bpx, _tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, _wt) if (parent_syms and parent_name != broad_bench_short_name and not (view_mode == "Drill-Down Hierarchy" and sel_macro == "All Macro Sectors")) else None
            for nm, gdf in active_df.groupby(group_col):
                sn = evaluate_group_snapshot(_dft, gdf["symbol"].tolist(), _bpx, ppx, _tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, _wt)
                if sn:
                    if psn: sn.update({"Par Tac %":psn["Tac Stocks%"],"Par Str %":psn["Str Stocks%"],"Par Tac Chg":psn["Tac Stocks Chg"],"Par Broad M-Str":psn["Broad M-Str"],"Par Broad SE-Tac":psn["Broad SE-Tac"]})
                    out.append({"Name": nm, **sn})
        return out
    def _cached_rows_impl(tf_p, vm_p, sc_p, ma_p, se_p, in_p, ba_p, vl_p, mt_p, st_p, rw_p, ns_p, sw_p, bb_p, aod_p=""):
        return _build_rows_uncached(tf_p)
    def build_rows_for_tf(_tf):
        return _cached_rows_impl(_tf, view_mode, len(scoped_syms), broad_bench_short_name, vol_lookback, m_trio, se_trio, rasi_weight, is_nse, synth_wt_mode, locals().get("sel_macro",""), locals().get("sel_sec",""), locals().get("sel_ind",""), locals().get("sel_basic",""), str(as_of_date))
    def _build_rows_uncached(_tf):
        eq_l, mc_l = _build_wt(_tf, "Equal"), _build_wt(_tf, "MCap")
        base_l = eq_l if synth_wt_mode == "Equal" else mc_l
        eq_m, mc_m = {r["Name"]: r for r in eq_l}, {r["Name"]: r for r in mc_l}
        for r in base_l:
            nm = r["Name"]
            for px, mp in [("Eq", eq_m.get(nm, r)), ("MCap", mc_m.get(nm, r))]:
                for k in ("Broad M-Str","Broad SE-Tac","Peer M-Str","Peer SE-Tac","Par Tac %","Par Str %","Par Tac Chg","Par Broad M-Str","Par Broad SE-Tac"):
                    if k in mp: r[f"{px} {k}"] = mp[k]
        return base_l
    rows_data = build_rows_for_tf(tf)
    render_heatmap_tabs(rows_data, vol_lookback, m_trio, se_trio, is_nse, tf, build_rows_for_tf, _sctx=(df_tf, scoped_meta, locals().get("active_df",scoped_meta), view_mode, locals().get("group_col","sector"), indices_map, idx_raw, custom_bench_label, use_official_idx, synth_wt_mode, rasi_weight, meta, broad_bench_px))
    res_df_main = pd.DataFrame(rows_data).sort_values("RASI", ascending=False)
    render_weighting_comparison_section(res_df_main, df_tf, idx_raw, indices_map, meta, scoped_meta, locals().get("active_df",scoped_meta), view_mode, locals().get("group_col","sector"), locals().get("peer_col","industry"), locals().get("peer_groups",{}), locals().get("parent_name",broad_bench_short_name), locals().get("parent_syms",[]), broad_bench_short_name, custom_bench_label, use_official_idx, auto_parent, synth_wt_mode, tf, vol_lookback, m_trio, se_trio, rasi_weight, is_nse)
    render_chart_selector_section(
        df_tf, rows_data, chart_target_name, chart_target_syms, scoped_meta, view_mode, indices_map, active_df, group_col,
        broad_bench_px, broad_bench_short_name, parent_px_for_chart, parent_name_for_chart, tf, vol_lookback, m_trio, se_trio, is_nse, idx_raw, use_official_idx, synth_wt_mode
    )

if __name__ == "__main__":
    main()
    
