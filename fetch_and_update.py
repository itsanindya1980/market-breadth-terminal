import io
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "cache"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

BACKFILL_YEARS = int(os.getenv("BACKFILL_YEARS", "2"))
TARGET_MARKET = os.getenv("TARGET_MARKET", "ALL").upper()
STATUS_FILE = DATA_DIR / "status.json"

NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://niftyindices.com" + "/",
}

US_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://nasdaq.com" + "/",
}

NSE_BASE = "https://niftyindices.com" + "/IndexConstituent/"
NSE_INDEX_FILES = {
    "Nifty 50": "ind_nifty50list.csv", "Nifty Next 50": "ind_niftynext50list.csv", "Nifty 100": "ind_nifty100list.csv", "Nifty 200": "ind_nifty200list.csv", "Nifty 500": "ind_nifty500list.csv", "Nifty Total Market": "ind_niftytotalmarket_list.csv", "Nifty LargeMidcap 250": "ind_niftylargemidcap250list.csv", "Nifty Midcap 150": "ind_niftymidcap150list.csv", "Nifty Midcap 100": "ind_niftymidcap100list.csv", "Nifty Midcap 50": "ind_niftymidcap50list.csv", "Nifty Midcap Select": "ind_niftymidcapselect_list.csv", "Nifty MidSmallcap 400": "ind_niftymidsmallcap400list.csv", "Nifty Smallcap 250": "ind_niftysmallcap250list.csv", "Nifty Smallcap 100": "ind_niftysmallcap100list.csv", "Nifty Smallcap 50": "ind_niftysmallcap50list.csv", "Nifty Microcap 250": "ind_niftymicrocap250_list.csv", "Nifty Smallcap 500": "ind_niftysmallcap500_list.csv", "Nifty 1000": "ind_nifty1000_list.csv",
    "Nifty Auto": "ind_niftyautolist.csv", "Nifty Bank": "ind_niftybanklist.csv", "Nifty Capital Goods": "ind_niftycapitalgoods_list.csv", "Nifty Capital Markets": "ind_niftycapitalmarkets_list.csv", "Nifty Cement": "ind_niftycement_list.csv", "Nifty Chemicals": "ind_niftychemicals_list.csv", "Nifty Construction": "ind_niftyconstruction_list.csv", "Nifty Consumer Durables": "ind_niftyconsumerdurableslist.csv", "Nifty Consumer Services": "ind_niftyconsumerservices_list.csv", "Nifty Financial Services": "ind_niftyfinancelist.csv", "Nifty Financial Services 25/50": "ind_niftyfinancialservices25-50list.csv", "Nifty Financial Services Ex-Bank": "ind_niftyfinancialservicesexbank_list.csv", "Nifty FMCG": "ind_niftyfmcglist.csv", "Nifty Healthcare Index": "ind_niftyhealthcarelist.csv", "Nifty Hospitals": "ind_niftyhospitals_list.csv", "Nifty Housing Finance": "ind_niftyhousingfinance_list.csv", "Nifty Insurance": "ind_niftyinsurance_list.csv", "Nifty IT": "ind_niftyitlist.csv", "Nifty Media": "ind_niftymedialist.csv", "Nifty Metal": "ind_niftymetallist.csv", "Nifty Oil & Gas": "ind_niftyoilgaslist.csv", "Nifty Pharma": "ind_niftypharmalist.csv", "Nifty Power": "ind_niftypower_list.csv", "Nifty Private Bank": "ind_nifty_privatebanklist.csv", "Nifty PSU Bank": "ind_niftypsubanklist.csv", "Nifty Realty": "ind_niftyrealtylist.csv", "Nifty Retail": "ind_niftyretail_list.csv", "Nifty Sugar & Ethanol": "ind_niftysugarethanol_list.csv", "Nifty Telecommunications": "ind_niftytelecommunications_list.csv",
    "Nifty Commodities": "ind_niftycommoditieslist.csv", "Nifty Conglomerate 50": "ind_niftyconglomerate50_list.csv", "Nifty Core Housing": "ind_niftycorehousing_list.csv", "Nifty CPSE": "ind_niftycpselist.csv", "Nifty Energy": "ind_niftyenergylist.csv", "Nifty EV & New Age Automotive": "ind_niftyEv_NewAgeAutomotive_list.csv", "Nifty Housing": "ind_niftyhousing_list.csv", "Nifty India Consumption": "ind_niftyconsumptionlist.csv", "Nifty India Corporate Group Index - Aditya Birla Group": "ind_nifty_adityabirlalist.csv", "Nifty India Corporate Group Index - Mahindra Group": "ind_nifty_mahindralist.csv", "Nifty India Corporate Group Index - Tata Group": "ind_nifty_tatalist.csv", "Nifty India Corporate Group Index - Tata Group 25% Cap": "ind_nifty_tata25caplist.csv", "Nifty India Defence": "ind_niftyindiadefence_list.csv", "Nifty India Digital": "ind_niftyindiadigital_list.csv", "Nifty India FPI 150": "ind_niftyindiafpi150_list.csv", "Nifty India Infrastructure & Logistics": "ind_niftyIndiaInfrastructure_Logistics_list.csv", "Nifty India Internet": "ind_niftyindiainternet_list.csv", "Nifty India Manufacturing": "ind_niftyindiamanufacturing_list.csv", "Nifty India New Age Consumption": "ind_niftyindianewageconsumption_list.csv", "Nifty India Railways PSU": "ind_niftyindiarailwayspsu_list.csv", "Nifty India Select 5 Corporate Groups (MAATR)": "ind_niftyindiaselect5corporategroupsmaatr_list.csv", "Nifty India Tourism": "ind_niftyindiatourism_list.csv", "Nifty Infrastructure": "ind_niftyinfralist.csv", "Nifty MidSmall Financial Services": "ind_niftymidsmallfinancailservice_list.csv", "Nifty MidSmall Healthcare": "ind_niftymidsmallhealthcare_list.csv", "Nifty MidSmall India Consumption": "ind_niftymidsmallindiaconsumption_list.csv", "Nifty MidSmall IT & Telecom": "ind_niftymidsmallitAndtelecom_list.csv", "Nifty MNC": "ind_niftymnclist.csv", "Nifty Mobility": "ind_niftymobility_list.csv", "Nifty Non-Cyclical Consumer": "ind_niftynon-cyclicalconsumer_list.csv", "Nifty PSE": "ind_niftypselist.csv", "Nifty Rural": "ind_niftyrural_list.csv", "Nifty Services Sector": "ind_niftyservicelist.csv", "Nifty Transportation & Logistics": "ind_niftytransportationandlogistics_list.csv", "Nifty Waves": "ind_niftywaves_list.csv", "Nifty500 Healthcare": "ind_nifty500healthcare_list.csv",
}

def load_status():
    if STATUS_FILE.exists():
        try:
            with open(STATUS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"NSE": {}, "US": {}}

def save_status(status_obj):
    with open(STATUS_FILE, "w", encoding="utf-8") as f:
        json.dump(status_obj, f, indent=2)

from zoneinfo import ZoneInfo

def get_market_clock_info(market):
    now_utc = datetime.now(timezone.utc)
    if market == "NSE":
        local_now = now_utc.astimezone(ZoneInfo("Asia/Kolkata"))
        is_weekend = local_now.weekday() >= 5
        exp = local_now
        if not is_weekend and (local_now.hour < 15 or (local_now.hour == 15 and local_now.minute < 30)):
            exp = local_now - timedelta(days=1)
        while exp.weekday() >= 5:
            exp -= timedelta(days=1)
        if is_weekend:
            next_run = "Monday at 6:30 PM IST"
        elif local_now.hour < 18 or (local_now.hour == 18 and local_now.minute < 30):
            next_run = "Today at 6:30 PM IST"
        elif local_now.hour < 23 or (local_now.hour == 23 and local_now.minute < 30):
            nxt_h = local_now.hour if local_now.minute < 30 else local_now.hour + 1
            disp_h = nxt_h - 12 if nxt_h > 12 else nxt_h
            next_run = f"Today at {disp_h}:30 PM IST"
        else:
            next_run = "Next trading day at 6:30 PM IST"
        return exp.strftime("%Y-%m-%d"), is_weekend, next_run
    else:
        local_now = now_utc.astimezone(ZoneInfo("America/New_York"))
        tz_abbr = local_now.tzname() or "EST"
        is_weekend = local_now.weekday() >= 5
        exp = local_now
        if not is_weekend and local_now.hour < 16:
            exp = local_now - timedelta(days=1)
        while exp.weekday() >= 5:
            exp -= timedelta(days=1)
        if is_weekend:
            next_run = f"Monday at 5:00 PM {tz_abbr} (Tuesday 3:30 AM IST)"
        elif local_now.hour < 17:
            next_run = f"Today at 5:00 PM {tz_abbr}"
        elif local_now.hour < 22:
            nxt_h = local_now.hour + 1
            disp_h = nxt_h - 12 if nxt_h > 12 else nxt_h
            next_run = f"Today at {disp_h}:00 PM {tz_abbr}"
        else:
            next_run = f"Next trading day at 5:00 PM {tz_abbr}"
        return exp.strftime("%Y-%m-%d"), is_weekend, next_run

def get_expected_trading_date(market):
    return get_market_clock_info(market)[0]

def fetch_csv_with_cache(url, cache_name, headers=None):
    cache_path = CACHE_DIR / cache_name
    try:
        resp = requests.get(url, headers=headers or NSE_HEADERS, timeout=20)
        resp.raise_for_status()
        text = resp.text
        if "<html" in text.lower() and "symbol" not in text.lower():
            raise ValueError("HTML block received")
        df = pd.read_csv(io.StringIO(text))
        df.to_csv(cache_path, index=False)
        return df
    except Exception as exc:
        if cache_path.exists():
            return pd.read_csv(cache_path)
        print(f"[WARN] Could not fetch {cache_name}: {exc}")
        return pd.DataFrame()

def build_nse_hierarchy_and_shares():
    print("--- [NSE] Checking Index Constituents & 4-Tier Hierarchy ---")
    tier_cache_path = DATA_DIR / "nse_hierarchy.json"
    if tier_cache_path.exists():
        with open(tier_cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("updated_date") == datetime.now(timezone.utc).strftime("%Y-%m-%d") and len(cached.get("indices", {})) > 0:
            return cached

    index_map = {}
    all_symbols = set()
    industry_lookup = {}

    for idx_name, fname in NSE_INDEX_FILES.items():
        df = fetch_csv_with_cache(NSE_BASE + fname, f"nse_{fname}")
        if df.empty or "Symbol" not in df.columns:
            continue
        df.columns = [c.strip() for c in df.columns]
        syms = df["Symbol"].dropna().astype(str).str.strip().tolist()
        index_map[idx_name] = syms
        all_symbols.update(syms)
        if "Industry" in df.columns:
            for _, row in df.iterrows():
                sym = str(row["Symbol"]).strip()
                ind = str(row.get("Industry", "Unclassified")).strip()
                if sym not in industry_lookup or industry_lookup[sym] == "Unclassified":
                    industry_lookup[sym] = ind
        time.sleep(0.08)

    pq_path = DATA_DIR / "nse_daily.parquet"
    if pq_path.exists():
        try:
            pq_df = pd.read_parquet(pq_path, columns=["date", "symbol"])
            pq_df["date"] = pd.to_datetime(pq_df["date"])
            cutoff_45 = pq_df["date"].max() - pd.Timedelta(days=45)
            active_pq_syms = pq_df[pq_df["date"] >= cutoff_45]["symbol"].dropna().astype(str).str.strip().unique().tolist()
            all_symbols.update(active_pq_syms)
        except Exception:
            pass

    shares_lookup = {}
    arch_domain = "nsearchives" + chr(46) + "nseindia" + chr(46) + "com"
    eq_arch = "https://" + arch_domain + "/content/equities/EQUITY_L.csv"
    eq_df = fetch_csv_with_cache(eq_arch, "nse_equity_l_official.csv", headers={"User-Agent": NSE_HEADERS["User-Agent"]})
    if not eq_df.empty:
        eq_df.columns = [c.strip().upper() for c in eq_df.columns]
        if "SYMBOL" in eq_df.columns and "PAID UP VALUE" in eq_df.columns and "FACE VALUE" in eq_df.columns:
            eq_eq = eq_df[eq_df.get("SERIES", "EQ").astype(str).str.strip() == "EQ"]
            for _, r in eq_eq.iterrows():
                sym = str(r["SYMBOL"]).strip()
                all_symbols.add(sym)
                try:
                    p_val = float(r["PAID UP VALUE"])
                    f_val = float(r["FACE VALUE"])
                    if p_val > 0 and f_val > 0:
                        shares_lookup[sym] = p_val / f_val
                except Exception:
                    pass

    existing_tiers = {}
    if tier_cache_path.exists():
        with open(tier_cache_path, "r", encoding="utf-8") as f:
            existing_tiers = json.load(f).get("stocks", {})

    # Bulk-load official 4-tier NSE classification master in 1 request
    master_df = fetch_csv_with_cache("https://raw.githubusercontent.com/dopawire/nse-relative-strength/main/nse_stock_master.csv", "nse_4tier_master.csv", headers={"User-Agent": NSE_HEADERS["User-Agent"]})
    if not master_df.empty:
        master_df.columns = [c.strip().lower() for c in master_df.columns]
        sym_col = next((c for c in ["symbol", "ticker"] if c in master_df.columns), None)
        mac_col = next((c for c in ["macro", "macro_sector", "macro_economic_sector"] if c in master_df.columns), None)
        sec_col = next((c for c in ["sector"] if c in master_df.columns), None)
        ind_col = next((c for c in ["industry"] if c in master_df.columns), None)
        bas_col = next((c for c in ["basic_industry", "basicindustry", "basic_ind"] if c in master_df.columns), None)
        if sym_col and mac_col and bas_col:
            for _, row in master_df.iterrows():
                sym = str(row[sym_col]).strip()
                if not sym or sym == "nan":
                    continue
                all_symbols.add(sym)
                mac = str(row.get(mac_col, "")).strip()
                sec = str(row.get(sec_col, mac)).strip() if sec_col else mac
                ind = str(row.get(ind_col, sec)).strip() if ind_col else sec
                bas = str(row.get(bas_col, ind)).strip()
                if mac and mac != "nan":
                    prev = existing_tiers.get(sym, {})
                    existing_tiers[sym] = {
                        "macro_sector": mac,
                        "sector": sec if sec and sec != "nan" else mac,
                        "industry": ind if ind and ind != "nan" else sec,
                        "basic_industry": bas if bas and bas != "nan" else ind,
                        "shares": float(shares_lookup.get(sym) or prev.get("shares", 0.0)),
                    }

    if all_symbols:
        index_map["All NSE Listed (EQ)"] = sorted(all_symbols)

    stocks_meta = {}
    for sym in sorted(all_symbols):
        if sym in existing_tiers:
            rec_copy = dict(existing_tiers[sym]); rec_copy["shares"] = float(shares_lookup.get(sym) or rec_copy.get("shares", 0.0)); stocks_meta[sym] = rec_copy
        else:
            ind_val = industry_lookup.get(sym, "Other")
            stocks_meta[sym] = {"macro_sector": ind_val, "sector": ind_val, "industry": ind_val, "basic_industry": ind_val, "shares": 0.0}

    hierarchy_payload = {
        "updated_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "indices": index_map,
        "stocks": stocks_meta,
    }
    with open(tier_cache_path, "w", encoding="utf-8") as f:
        json.dump(hierarchy_payload, f, indent=2)
    return hierarchy_payload

def download_nse_bhavcopy_for_date(dt, session):
    ddmmyyyy = dt.strftime("%d%m%Y")
    arch_domain = "nsearchives" + chr(46) + "nseindia" + chr(46) + "com"
    main_domain = "www" + chr(46) + "nseindia" + chr(46) + "com"
    urls = [
        f"https://{arch_domain}/products/content/sec_bhavdata_full_{ddmmyyyy}.csv",
        f"https://{main_domain}/products/content/sec_bhavdata_full_{ddmmyyyy}.csv",
    ]
    nse_ref = {"Referer": f"https://{main_domain}/"}
    for url in urls:
      try:
        resp = session.get(url, headers={**NSE_HEADERS, **nse_ref}, timeout=15)
        if resp.status_code == 200 and "SYMBOL" in resp.text:
            df = pd.read_csv(io.StringIO(resp.text))
            df.columns = [c.strip() for c in df.columns]
            df = df[df["SERIES"].astype(str).str.strip() == "EQ"].copy()
            if df.empty:
                return pd.DataFrame()
            out = pd.DataFrame()
            out["symbol"] = df["SYMBOL"].astype(str).str.strip()
            out["date"] = pd.to_datetime(dt.strftime("%Y-%m-%d"))
            out["close"] = pd.to_numeric(df["CLOSE_PRICE"], errors="coerce").astype("float32")
            out["volume"] = pd.to_numeric(df["TTL_TRD_QNTY"], errors="coerce").fillna(0).astype("float32")
            turnover_lacs = pd.to_numeric(df["TURNOVER_LACS"], errors="coerce").fillna(0)
            out["traded_val_cr"] = (turnover_lacs / 100.0).astype("float32")
            deliv_qty = pd.to_numeric(df["DELIV_QTY"], errors="coerce").fillna(0)
            out["deliv_qty"] = deliv_qty.astype("float32")
            out["deliv_val_cr"] = ((deliv_qty * out["close"]) / 1e7).astype("float32")
            out["deliv_pct"] = pd.to_numeric(df["DELIV_PER"], errors="coerce").fillna(0).astype("float32")
            return out.dropna(subset=["close"])
      except Exception as exc:
        print(f"[WARN] Bhavcopy error {ddmmyyyy}: {exc}")
    return pd.DataFrame()

def update_nse_daily_data(hierarchy, status_obj):
    expected_dt = get_expected_trading_date("NSE")
    parquet_path = DATA_DIR / "nse_daily.parquet"
    existing_df = pd.read_parquet(parquet_path) if parquet_path.exists() else pd.DataFrame()

    has_latest_price = False
    has_latest_delivery = False
    latest_saved = "None"
    latest_deliv_saved = "None"

    if not existing_df.empty:
        existing_df["date"] = pd.to_datetime(existing_df["date"])
        latest_saved = existing_df["date"].max().strftime("%Y-%m-%d")
        has_latest_price = latest_saved >= expected_dt

        deliv_days = existing_df.groupby("date")["deliv_val_cr"].sum()
        valid_deliv_dates = deliv_days[deliv_days > 0].index
        if len(valid_deliv_dates) > 0:
            latest_deliv_saved = valid_deliv_dates.max().strftime("%Y-%m-%d")
            has_latest_delivery = latest_deliv_saved >= expected_dt

        if has_latest_price and has_latest_delivery:
            print(f"[NSE] Both Price and Delivery data are up to date ({latest_saved}). Skipping.")
            status_obj["NSE"] = {
                "is_latest": True,
                "has_delivery": True,
                "latest_data_date": latest_saved,
                "latest_delivery_date": latest_deliv_saved,
                "expected_date": expected_dt,
                "message": f"NSE price & delivery data up to date ({latest_saved}).",
                "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            }
            return

        if len(valid_deliv_dates) > 0:
            start_date = valid_deliv_dates.max().to_pydatetime() + timedelta(days=1)
        else:
            start_date = existing_df["date"].max().to_pydatetime() + timedelta(days=1)
    else:
        start_date = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=365 * BACKFILL_YEARS)

    end_date = datetime.now(timezone.utc).replace(tzinfo=None)
    session = requests.Session()
    try:
        session.get("https://nseindia.com" + "/", headers=NSE_HEADERS, timeout=10)
    except Exception:
        pass

    bhav_frames = list()
    cur = start_date
    days_checked = 0
    while cur.date() <= end_date.date():
        if cur.weekday() < 5:
            day_df = download_nse_bhavcopy_for_date(cur, session)
            if not day_df.empty:
                bhav_frames.append(day_df)
                print(f"[NSE] Fetched official Bhavcopy + Delivery for {cur.strftime('%Y-%m-%d')}")
            days_checked += 1
            if days_checked >= 5 and len(bhav_frames) == 0:
                print("[NSE] Bhavcopy not available yet (or blocked on cloud IP).")
                break
            if days_checked % 15 == 0:
                time.sleep(1.0)
        cur += timedelta(days=1)

    shares_map = {k: v.get("shares", 0.0) for k, v in hierarchy["stocks"].items()}
    if not existing_df.empty and "mcap_cr" in existing_df.columns:
        _v = existing_df[(existing_df["mcap_cr"] > 1.0) & (existing_df["close"] > 0)]
        if not _v.empty:
            _imp = ((_v["mcap_cr"] * 1e7) / _v["close"]).groupby(_v["symbol"]).median().to_dict()
            for _s, _sh in _imp.items():
                if shares_map.get(_s, 0.0) <= 1.0:
                    shares_map[_s] = float(_sh)
    new_frames = list(bhav_frames)

    if not new_frames and not has_latest_price:
        all_nse_syms = sorted(hierarchy["stocks"].keys())
        period = "7d" if not existing_df.empty else f"{BACKFILL_YEARS}y"
        print(f"[NSE] Fetching provisional Price & Volume via .NS ({period}) for {len(all_nse_syms)} stocks...")
        chunk_size = 400
        for idx in range(0, len(all_nse_syms), chunk_size):
            chunk = all_nse_syms[idx : idx + chunk_size]
            yf_tickers = [f"{s}.NS" for s in chunk]
            try:
                raw = yf.download(
                    yf_tickers,
                    period=period,
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=True,
                    threads=True,
                    progress=False,
                )
                for sym, ytk in zip(chunk, yf_tickers):
                    try:
                        sub = raw[ytk].dropna(subset=["Close"]) if len(yf_tickers) > 1 else raw.dropna(subset=["Close"])
                        if sub.empty:
                            continue
                        df_s = pd.DataFrame({
                            "date": pd.to_datetime(sub.index).tz_localize(None),
                            "symbol": sym,
                            "close": sub["Close"].values.astype("float32"),
                            "volume": sub["Volume"].fillna(0).values.astype("float32"),
                        })
                        df_s["traded_val_cr"] = ((df_s["close"] * df_s["volume"]) / 1e7).astype("float32")
                        df_s["deliv_qty"] = np.float32(0.0)
                        df_s["deliv_val_cr"] = np.float32(0.0)
                        df_s["deliv_pct"] = np.float32(0.0)
                        new_frames.append(df_s)
                    except Exception:
                        continue
            except Exception as exc:
                print(f"[WARN] NSE .NS chunk {idx} error: {exc}")
            time.sleep(1.0)

    if new_frames:
        added_df = pd.concat(new_frames, ignore_index=True)
        added_df["mcap_cr"] = ((added_df["symbol"].map(shares_map).fillna(0.0) * added_df["close"]) / 1e7).astype("float32")
        if not existing_df.empty:
            combined = pd.concat([existing_df, added_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["date", "symbol"], keep="last")
        else:
            combined = added_df

        cutoff = pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(days=int(365 * 5.5))
        combined = combined[combined["date"] >= cutoff].sort_values(["symbol", "date"])
        combined.to_parquet(parquet_path, index=False, compression="zstd")

        latest_saved = combined["date"].max().strftime("%Y-%m-%d")
        deliv_days = combined.groupby("date")["deliv_val_cr"].sum()
        valid_deliv_dates = deliv_days[deliv_days > 0].index
        if len(valid_deliv_dates) > 0:
            latest_deliv_saved = valid_deliv_dates.max().strftime("%Y-%m-%d")

    expected_dt, is_wknd, next_run_str = get_market_clock_info("NSE")
    has_latest_price = latest_saved >= expected_dt
    has_latest_delivery = latest_deliv_saved >= expected_dt

    if has_latest_price and has_latest_delivery:
        if is_wknd:
            msg = f"Weekend — NSE is closed. Showing verified official Price, Volume & Delivery data up to Friday ({latest_saved}). Next scheduled update: {next_run_str}."
        else:
            msg = f"NSE Official Exchange Data (Price, Volume & Delivery) updated for {latest_saved}. Next scheduled check: {next_run_str}."
    elif has_latest_price and not has_latest_delivery:
        msg = f"NSE Provisional Price & Volume updated for {expected_dt}, but Official Exchange Delivery Bhavcopy is still pending (last official delivery: {latest_deliv_saved}). Next automatic retry: {next_run_str}."
    else:
        reason = "Weekend — NSE is closed." if is_wknd else f"NSE Market Holiday or exchange data not published yet for {expected_dt}."
        msg = f"{reason} Showing verified data up to {latest_saved}. Next automatic check: {next_run_str}."

    print(f"[NSE STATUS] {msg}")
    status_obj["NSE"] = {
        "is_latest": has_latest_price and has_latest_delivery,
        "has_delivery": has_latest_delivery,
        "latest_data_date": latest_saved,
        "latest_delivery_date": latest_deliv_saved,
        "expected_date": expected_dt,
        "message": msg,
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }

def fetch_all_us_stocks_master():
    cache_path = CACHE_DIR / "us_all_screener.csv"
    try:
        url = "https://nasdaq.com" + "/api/screener/stocks?tableonly=true&limit=25000&offset=0&download=true"
        resp = requests.get(url, headers=US_HEADERS, timeout=25)
        resp.raise_for_status()
        rows = resp.json().get("data", {}).get("rows", list())
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(cache_path, index=False)
            return df
    except Exception as exc:
        print(f"[WARN] NASDAQ Screener API failed ({exc}); using fallback...")

    if cache_path.exists():
        return pd.read_csv(cache_path)

    frames = list()
    base_dir = "https://nasdaqtrader.com" + "/dynamic/SymDir/"
    for fname, exch in [("nasdaqlisted.txt", "NASDAQ"), ("otherlisted.txt", "NYSE")]:
        try:
            r = requests.get(base_dir + fname, timeout=20)
            lines = [ln for ln in r.text.splitlines() if not ln.startswith("File Creation Time")]
            d = pd.read_csv(io.StringIO("\n".join(lines)), sep="|")
            sym_col = "Symbol" if "Symbol" in d.columns else "ACT Symbol"
            d = d[d.get("Test Issue", "N") == "N"]
            if "ETF" in d.columns:
                d = d[d["ETF"] == "N"]
            sub = pd.DataFrame({
                "symbol": d[sym_col].astype(str).str.strip(),
                "exchange": d["Exchange"].map({"N": "NYSE", "A": "AMEX", "P": "ARCA"}).fillna(exch) if "Exchange" in d.columns else exch,
                "sector": "Unclassified",
                "industry": "Unclassified",
                "marketCap": 0,
            })
            frames.append(sub)
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

def _enrich_us_tv(h):
    try:
        u = "https://" + ".".join(["scanner","tradingview","com"]) + "/america/scan"
        r = requests.post(u, json={"markets":["america"],"columns":["name","sector","industry","market_cap_basic","close","indexes"],"range":list((0,15000))}, timeout=20).json().get("data", [])
        tv = {x["d"][0]: x["d"] for x in r if x.get("s","").startswith(("NYSE:","NASDAQ:","AMEX:"))}
        sec_map, sp5, ndx, dji = {}, [], [], []
        for sym, info in h.get("stocks", {}).items():
            d = tv.get(sym) or tv.get(sym.replace("-","."))
            if d:
                sec, ind, mc, px = (d[1] or "Unclassified"), (d[2] or "Unclassified"), float(d[3] or 0), float(d[4] or 0)
                info.update({"macro_sector": sec, "sector": sec, "industry": ind, "basic_industry": ind, "shares": (mc / px) if (mc > 0 and px > 0) else info.get("shares", 0.0)})
                if sec != "Unclassified": sec_map.setdefault(f"US Sector: {sec}", []).append(sym)
                idxs = [ix.get("name","") for ix in (d[5] or []) if isinstance(ix, dict)]
                if any("S&P 500" in x for x in idxs): sp5.append(sym)
                if any("NASDAQ 100" in x for x in idxs): ndx.append(sym)
                if any("Dow Jones" in x for x in idxs): dji.append(sym)
        h["indices"] = {k: v for k, v in h.get("indices", {}).items() if not k.startswith("US Sector:")}
        if sp5: h["indices"]["S&P 500"] = sorted(sp5)
        if ndx: h["indices"]["NASDAQ 100"] = sorted(ndx)
        if dji: h["indices"]["Dow Jones 30"] = sorted(dji)
        for k, v in sorted(sec_map.items()): h["indices"][k] = sorted(v)
    except Exception as e:
        print("[WARN] TV US enrich skipped:", e)
    return h

def build_us_hierarchy_and_update(status_obj):
    expected_dt = get_expected_trading_date("US")
    us_hier_path = DATA_DIR / "us_hierarchy.json"
    us_parquet_path = DATA_DIR / "us_daily.parquet"
    existing_df = pd.read_parquet(us_parquet_path) if us_parquet_path.exists() else pd.DataFrame()

    if not existing_df.empty:
        existing_df["date"] = pd.to_datetime(existing_df["date"])
        latest_saved = existing_df["date"].max().strftime("%Y-%m-%d")
        _latest_cnt = int((existing_df["date"] == existing_df["date"].max()).sum())
        if latest_saved >= expected_dt and _latest_cnt >= 5500:
            print(f"[US] Already up to date ({latest_saved}). Skipping.")
            status_obj["US"] = {
                "is_latest": True,
                "latest_data_date": latest_saved,
                "expected_date": expected_dt,
                "message": f"US market data is up to date ({latest_saved}).",
                "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            }
            return
    else:
        latest_saved = "None"

    print("--- [US] Fetching Full NYSE + NASDAQ + AMEX Universe ---")
    master_df = fetch_all_us_stocks_master()
    if master_df.empty:
        msg = f"Today's/latest US data ({expected_dt}) not updated yet. Showing up to {latest_saved}."
        status_obj["US"] = {"is_latest": False, "latest_data_date": latest_saved, "expected_date": expected_dt, "message": msg}
        return

    master_df.columns = [c.strip() for c in master_df.columns]
    master_df["symbol"] = master_df["symbol"].astype(str).str.strip()
    master_df = master_df[~master_df["symbol"].str.contains(r"[\^/$]", regex=True, na=True)].copy()
    master_df["yf_symbol"] = master_df["symbol"].str.replace(".", "-", regex=False)

    indices_map = {
        "All US Listed (NYSE + NASDAQ + AMEX)": sorted(master_df["yf_symbol"].unique().tolist()),
    }
    if "exchange" in master_df.columns:
        for ex in ["NYSE", "NASDAQ", "AMEX"]:
            ex_syms = master_df[master_df["exchange"].astype(str).str.upper().str.contains(ex)]["yf_symbol"].unique().tolist()
            if ex_syms:
                indices_map[f"{ex} Listed"] = sorted(ex_syms)

    wiki_base = "https://wikipedia.org" + "/wiki/"
    gics_lookup = {}
    try:
        sp500_df = pd.read_html(wiki_base + "List_of_S%26P_500_companies")[0]
        sp500_df["yf_symbol"] = sp500_df["Symbol"].astype(str).str.replace(".", "-", regex=False).str.strip()
        indices_map["S&P 500"] = sorted(sp500_df["yf_symbol"].tolist())
        for _, r in sp500_df.iterrows():
            gics_lookup[r["yf_symbol"]] = (
                str(r.get("GICS Sector", "")).strip(),
                str(r.get("GICS Sub-Industry", "")).strip(),
            )
    except Exception:
        pass

    try:
        ndx_tables = pd.read_html(wiki_base + "Nasdaq-100")
        ndx_df = next((t for t in ndx_tables if "Ticker" in t.columns or "Symbol" in t.columns), pd.DataFrame())
        if not ndx_df.empty:
            col = "Ticker" if "Ticker" in ndx_df.columns else "Symbol"
            indices_map["NASDAQ 100"] = sorted(ndx_df[col].astype(str).str.replace(".", "-", regex=False).str.strip().tolist())
    except Exception:
        pass

    try:
        dow_tables = pd.read_html(wiki_base + "Dow_Jones_Industrial_Average")
        dow_df = next((t for t in dow_tables if "Symbol" in t.columns), pd.DataFrame())
        if not dow_df.empty:
            indices_map["Dow Jones 30"] = sorted(dow_df["Symbol"].astype(str).str.replace(".", "-", regex=False).str.strip().tolist())
    except Exception:
        pass

    existing_us = {}
    if us_hier_path.exists():
        with open(us_hier_path, "r", encoding="utf-8") as f:
            existing_us = json.load(f).get("stocks", {})

    stocks_meta = {}
    for _, row in master_df.iterrows():
        sym = row["yf_symbol"]
        raw_sec = str(row.get("sector", "")).strip()
        raw_ind = str(row.get("industry", "")).strip()
        if raw_sec in ("", "nan", "None"):
            raw_sec = "Other / Unclassified"
        if raw_ind in ("", "nan", "None"):
            raw_ind = raw_sec

        if ":" in raw_ind:
            parts = [p.strip() for p in raw_ind.split(":", 1)]
            ind_tier, basic_tier = parts[0], parts[1]
        elif " - " in raw_ind:
            parts = [p.strip() for p in raw_ind.split(" - ", 1)]
            ind_tier, basic_tier = parts[0], parts[1]
        else:
            ind_tier, basic_tier = raw_ind, raw_ind

        if sym in gics_lookup and gics_lookup[sym][0]:
            macro_tier = gics_lookup[sym][0]
            sec_tier = raw_sec if raw_sec != "Other / Unclassified" else macro_tier
            basic_tier = gics_lookup[sym][1] or basic_tier
        else:
            macro_tier = raw_sec
            sec_tier = raw_sec

        mcap_str = str(row.get("marketCap", "0")).replace("$", "").replace(",", "").strip()
        try:
            mcap_val = float(mcap_str)
        except Exception:
            mcap_val = 0.0

        last_sale_str = str(row.get("lastsale", "0")).replace("$", "").replace(",", "").strip()
        try:
            last_px = float(last_sale_str)
        except Exception:
            last_px = 0.0

        shares = (mcap_val / last_px) if (mcap_val > 0 and last_px > 0) else existing_us.get(sym, {}).get("shares", 0.0)
        stocks_meta[sym] = {
            "macro_sector": macro_tier,
            "sector": sec_tier,
            "industry": ind_tier,
            "basic_industry": basic_tier,
            "shares": float(shares),
        }

    sec_groups = {}
    for sym, meta in stocks_meta.items():
        sec_groups.setdefault(meta["macro_sector"], list()).append(sym)
    for sec_name, syms in sec_groups.items():
        if sec_name != "Other / Unclassified" and len(syms) >= 5:
            indices_map[f"US Sector: {sec_name}"] = sorted(syms)

    us_hierarchy = {
        "updated_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "indices": indices_map,
        "stocks": stocks_meta,
    }
    us_hierarchy = _enrich_us_tv(us_hierarchy)
    with open(us_hier_path, "w", encoding="utf-8") as f:
        json.dump(us_hierarchy, f, indent=2)

    all_us_syms = sorted(stocks_meta.keys())
    period = "7d" if not existing_df.empty else f"{BACKFILL_YEARS}y"
    print(f"[US] Downloading {period} history for {len(all_us_syms):,} tickers in chunks of 500...")

    records = list()
    shares_map = {k: v["shares"] for k, v in stocks_meta.items()}
    def _fetch_us_chunks(sym_list, c_size, pause_sec):
        got = set()
        for idx in range(0, len(sym_list), c_size):
            chunk = sym_list[idx : idx + c_size]
            try:
                raw = yf.download(
                    chunk,
                    period=period,
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=True,
                    threads=True,
                    progress=False,
                )
                for sym in chunk:
                    try:
                        sub = raw[sym].dropna(subset=["Close"]) if len(chunk) > 1 else raw.dropna(subset=["Close"])
                        if sub.empty:
                            continue
                        df_s = pd.DataFrame({
                            "date": pd.to_datetime(sub.index).tz_localize(None),
                            "symbol": sym,
                            "close": sub["Close"].values.astype("float32"),
                            "volume": sub["Volume"].fillna(0).values.astype("float32"),
                        })
                        df_s["traded_val_cr"] = ((df_s["close"] * df_s["volume"]) / 1e7).astype("float32")
                        df_s["deliv_qty"] = np.float32(0.0)
                        df_s["deliv_val_cr"] = np.float32(0.0)
                        df_s["deliv_pct"] = np.float32(0.0)
                        df_s["mcap_cr"] = ((df_s["close"] * shares_map.get(sym, 0.0)) / 1e7).astype("float32")
                        records.append(df_s)
                        got.add(sym)
                    except Exception:
                        continue
            except Exception as exc:
                print(f"[WARN] Chunk {idx} error: {exc}")
            time.sleep(pause_sec)
        return got

    fetched_syms = _fetch_us_chunks(all_us_syms, 150, 2.0)
    missing_syms = [s for s in all_us_syms if s not in fetched_syms]
    if missing_syms:
        print(f"[US] Retrying {len(missing_syms):,} throttled tickers in smaller chunks of 60...")
        _fetch_us_chunks(missing_syms, 60, 2.5)

    if records:
        added_df = pd.concat(records, ignore_index=True)
        if not existing_df.empty:
            combined = pd.concat([existing_df, added_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["date", "symbol"], keep="last")
        else:
            combined = added_df
        cutoff = pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(days=int(365 * 5.5))
        combined = combined[combined["date"] >= cutoff].sort_values(["symbol", "date"])
        combined.to_parquet(us_parquet_path, index=False, compression="zstd")
        latest_saved = combined["date"].max().strftime("%Y-%m-%d")

    expected_dt, is_wknd, next_run_str = get_market_clock_info("US")
    is_latest = latest_saved >= expected_dt
    if is_latest:
        if is_wknd:
            msg = f"Weekend — US Markets are closed. Showing verified data up to Friday ({latest_saved}). Next scheduled update: {next_run_str}."
        else:
            msg = f"US Official Market Data (NYSE/NASDAQ/AMEX Price & Volume) updated for {latest_saved}. Next scheduled check: {next_run_str}."
    else:
        reason = "Weekend — US Markets are closed." if is_wknd else f"US Market Holiday or exchange data not published yet for {expected_dt}."
        msg = f"{reason} Showing verified data up to {latest_saved}. Next automatic check: {next_run_str}." 
    print(f"[US STATUS] {msg}")
    status_obj["US"] = {
        "is_latest": is_latest,
        "latest_data_date": latest_saved,
        "expected_date": expected_dt,
        "message": msg,
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


NSE_INDEX_YF_MAP = {"Nifty 50": "^NSEI", "Nifty Next 50": "^NSMIDCP", "Nifty 100": "^CNX100", "Nifty 200": "^CNX200", "Nifty 500": "^CRSLDX", "Nifty Auto": "^CNXAUTO", "Nifty Bank": "^NSEBANK", "Nifty Financial Services": "^CNXFIN", "Nifty FMCG": "^CNXFMCG", "Nifty IT": "^CNXIT", "Nifty Media": "^CNXMEDIA", "Nifty Metal": "^CNXMETAL", "Nifty Pharma": "^CNXPHARMA", "Nifty PSU Bank": "^CNXPSUBANK", "Nifty Realty": "^CNXREALTY", "Nifty Commodities": "^CNXCMDT", "Nifty Energy": "^CNXENERGY", "Nifty Infrastructure": "^CNXINFRA", "Nifty MNC": "^CNXMNC", "Nifty PSE": "^CNXPSE", "Nifty Services Sector": "^CNXSERVICE"}
US_INDEX_YF_MAP = {"S&P 500": "^GSPC", "NASDAQ 100": "^NDX", "Dow Jones 30": "^DJI"}
def update_official_indices(market):
    from concurrent.futures import ThreadPoolExecutor
    is_nse = market == "NSE"
    out_path = DATA_DIR / ("nse_indices.parquet" if is_nse else "us_indices.parquet")
    existing = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame()
    if not existing.empty:
        existing["date"] = pd.to_datetime(existing["date"])
    frames = []
    if is_nse:
        arch = "nsearchives" + chr(46) + "nseindia" + chr(46) + "com"
        exp_s = get_expected_trading_date("NSE")
        end_dt = datetime.strptime(exp_s, "%Y-%m-%d")
        min_5y = end_dt - timedelta(days=int(365 * BACKFILL_YEARS))
        start_dt = min_5y if (existing.empty or existing["date"].min() > min_5y + timedelta(days=15)) else existing["date"].max().to_pydatetime()
        bdays = [start_dt + timedelta(days=i) for i in range((end_dt - start_dt).days + 1) if (start_dt + timedelta(days=i)).weekday() < 5]
        lk = {k.lower(): k for k in NSE_INDEX_FILES.keys()}
        def _one(d):
            u = "https://" + arch + f"/content/indices/ind_close_all_{d.strftime('%d%m%Y')}.csv"
            try:
                r = requests.get(u, headers=NSE_HEADERS, timeout=12)
                if r.status_code == 200 and "Index Name" in r.text:
                    idf = pd.read_csv(io.StringIO(r.text))
                    idf.columns = [c.strip() for c in idf.columns]
                    return [(d.strftime("%Y-%m-%d"), lk[str(x["Index Name"]).strip().lower()], float(x["Closing Index Value"])) for _, x in idf.iterrows() if str(x.get("Index Name", "")).strip().lower() in lk and pd.to_numeric(x.get("Closing Index Value"), errors="coerce") > 0]
            except Exception:
                pass
            return []
        rows = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            for idx, r in enumerate(ex.map(_one, bdays), 1):
                rows.extend(r)
                if idx % 250 == 0 or idx == len(bdays):
                    print(f"  -> NSE index days: {idx}/{len(bdays)} (rows: {len(rows)})", flush=True)
        off_dates = set()
        if rows:
            dfn = pd.DataFrame(rows, columns=["date", "index_name", "close"])
            off_dates = set(dfn["date"].unique())
            dfn["date"], dfn["close"] = pd.to_datetime(dfn["date"]), dfn["close"].astype("float32")
            frames.append(dfn)
        if exp_s not in off_dates:
            yrows = [(exp_s, k, float(v)) for k, y in NSE_INDEX_YF_MAP.items() for d_i, v in yf.download(y, period="5d", interval="1d", auto_adjust=True, progress=False).get("Close", pd.Series()).squeeze().dropna().items() if pd.to_datetime(d_i).strftime("%Y-%m-%d") == exp_s and float(v) > 0]
            if yrows:
                dfy = pd.DataFrame(yrows, columns=["date", "index_name", "close"])
                dfy["date"], dfy["close"] = pd.to_datetime(dfy["date"]), dfy["close"].astype("float32")
                frames.append(dfy)
    else:
        per = "7d" if not existing.empty else f"{BACKFILL_YEARS}y"
        for k, y in US_INDEX_YF_MAP.items():
            cs = yf.download(y, period=per, interval="1d", auto_adjust=True, progress=False).get("Close", pd.Series()).squeeze().dropna()
            if not cs.empty:
                frames.append(pd.DataFrame({"date": pd.to_datetime(cs.index).tz_localize(None), "index_name": k, "close": cs.values.astype("float32")}))
    if frames:
        comb = pd.concat([existing] + frames, ignore_index=True) if not existing.empty else pd.concat(frames, ignore_index=True)
        comb = comb.drop_duplicates(subset=["date", "index_name"], keep="last").sort_values(["index_name", "date"])
        comb.to_parquet(out_path, index=False, compression="zstd")
        print(f"[{market}] Official index prices updated ({comb['index_name'].nunique()} indices, {len(comb)} rows).")

if __name__ == "__main__":
    status = load_status()
    if TARGET_MARKET in ("ALL", "NSE"):
        nse_hier = build_nse_hierarchy_and_shares()
        update_nse_daily_data(nse_hier, status)
        update_official_indices("NSE")
    if TARGET_MARKET in ("ALL", "US"):
        build_us_hierarchy_and_update(status)
        update_official_indices("US")
    save_status(status)
    print("=== Data Pipeline Completed ===")
    
