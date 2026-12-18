import requests
import pandas as pd
import numpy as np
from datetime import date, timedelta

API = "https://api.finmindtrade.com/api/v4/data"
STRATEGY_DESCRIPTIONS = {
 "trend": {"title":"麥克莫菲趨勢型","summary":"尋找中長期均線呈多頭排列、價格走強且接近年度高點的股票。",
 "details":"核心條件：收盤價高於 50/150/200 日均線；50 日均線高於 150 日均線、150 日均線高於 200 日均線；200 日均線上揚；距 52 週高點不超過 25%。成交量相對 20 日均量放大會增加分數。這是常見趨勢模板的實作版本，並非任何投資人的官方原版規則。"},
 "growth": {"title":"低基期成長型","summary":"尋找營收年增改善、股價尚未大幅反映成長的公司。",
 "details":"核心條件：最近月份營收年增率為正，且近三個月平均年增率優於前期；近六個月股價漲幅不過熱。營收只代表成長線索，不代表獲利已改善；V1.0 尚未把完整毛利率、營業利益率與自由現金流納入硬性門檻。"},
 "value": {"title":"合理價價值型","summary":"以獲利能力搭配本益比、股價淨值比，尋找估值相對不昂貴的公司。",
 "details":"使用 FinMind 可取得的本益比/股價淨值比資料做初步估值排序。若取得 EPS，會以 EPS × 參考本益比估算簡化合理價；參考本益比採可用歷史資料中位數並設上限。沒有足夠 EPS 或估值資料時不硬算合理價。此模型不等同完整 DCF 或券商評價。"}
}

def _fetch(dataset, start_date, token=None, end_date=None, data_id=None):
    params={"dataset":dataset, "start_date":str(start_date)}
    if end_date: params["end_date"]=str(end_date)
    if data_id: params["data_id"]=str(data_id)
    headers={}
    if token: headers["Authorization"]=f"Bearer {token}"
    r=requests.get(API, params=params, headers=headers, timeout=90)
    r.raise_for_status()
    payload=r.json()
    if payload.get("status") not in (200, "200", None):
        raise RuntimeError(f"{dataset} API 回應：{payload.get('msg', payload)}")
    return pd.DataFrame(payload.get("data", []))

def _num(s):
    return pd.to_numeric(s, errors="coerce")

def _col(df, candidates):
    for c in candidates:
        if c in df.columns: return c
    return None

def _clean_price(df):
    if df.empty: return df
    mapping={}
    for target, opts in {
        "stock_id":["stock_id","stock_id"],
        "date":["date"],
        "close":["close","Close"],
        "Trading_Volume":["Trading_Volume","trading_volume","volume"],
    }.items():
        c=_col(df,opts)
        if c: mapping[c]=target
    df=df.rename(columns=mapping)
    if "close" in df: df["close"]=_num(df["close"])
    if "Trading_Volume" in df: df["Trading_Volume"]=_num(df["Trading_Volume"])
    return df

def _price_scores(prices):
    rows=[]
    for sid,g in prices.groupby("stock_id"):
        g=g.sort_values("date").dropna(subset=["close"])
        if len(g)<200: continue
        c=g["close"]; last=float(c.iloc[-1])
        ma50=c.tail(50).mean(); ma150=c.tail(150).mean(); ma200=c.tail(200).mean()
        ma200_prev=c.iloc[-220:-20].mean() if len(c)>=220 else np.nan
        high52=c.tail(252).max()
        vol_ratio=np.nan
        if "Trading_Volume" in g and g["Trading_Volume"].notna().sum()>=20:
            v=g["Trading_Volume"]
            vol_ratio=float(v.iloc[-5:].mean()/v.tail(20).mean()) if v.tail(20).mean()>0 else np.nan
        aligned=last>ma50>ma150>ma200
        rising=(pd.notna(ma200_prev) and ma200>ma200_prev)
        near_high=(last/high52)>=0.75 if high52 else False
        score=0
        score += 35 if aligned else 0
        score += 20 if rising else 0
        score += 20 if near_high else 0
        score += 15 if last>ma50 else 0
        score += 10 if pd.notna(vol_ratio) and vol_ratio>=1.3 else 0
        rows.append({"股票代碼":sid,"收盤價":round(last,2),"MA50":round(ma50,2),
          "MA150":round(ma150,2),"MA200":round(ma200,2),"距52週高點(%)":round((last/high52-1)*100,1),
          "量比":round(vol_ratio,2) if pd.notna(vol_ratio) else None,"趨勢分數":score,
          "_pass":bool(aligned and rising and near_high)})
    return pd.DataFrame(rows)

def _growth_scores(rev, prices):
    if rev.empty: return pd.DataFrame()
    rev=rev.copy()
    sid=_col(rev,["stock_id"]); dcol=_col(rev,["date"]); ycol=_col(rev,["revenue_year","revenue"])
    if not sid or not dcol: return pd.DataFrame()
    # FinMind TaiwanStockMonthRevenue commonly exposes revenue_year and revenue_month;
    # year/month are converted to a sortable date.
    if "date" not in rev:
        return pd.DataFrame()
    rev["date"]=pd.to_datetime(rev["date"],errors="coerce")
    if ycol is None: return pd.DataFrame()
    rev[ycol]=_num(rev[ycol])
    rows=[]
    for stock,g in rev.groupby(sid):
        g=g.sort_values("date").dropna(subset=[ycol])
        if len(g)<7: continue
        g["yoy"]=g[ycol].pct_change(12)*100
        recent=g.tail(3)["yoy"].mean()
        prior=g.iloc[-6:-3]["yoy"].mean() if len(g)>=9 else np.nan
        latest=g["yoy"].iloc[-1]
        if pd.isna(latest): continue
        price_change=np.nan
        if not prices.empty and stock in set(prices["stock_id"]):
            pg=prices[prices["stock_id"]==stock].sort_values("date")
            if len(pg)>=120:
                price_change=(float(pg["close"].iloc[-1])/float(pg["close"].iloc[-120])-1)*100
        score=0
        score += 35 if latest>0 else 0
        score += 30 if pd.notna(prior) and recent>prior else 0
        score += 20 if pd.notna(price_change) and price_change<30 else 0
        score += 15 if pd.notna(price_change) and price_change<15 else 0
        rows.append({"股票代碼":stock,"最新營收年增率(%)":round(latest,1),
          "近3月平均年增率(%)":round(recent,1) if pd.notna(recent) else None,
          "前3月平均年增率(%)":round(prior,1) if pd.notna(prior) else None,
          "約6個月股價漲幅(%)":round(price_change,1) if pd.notna(price_change) else None,
          "成長分數":score,"_pass":bool(latest>0 and pd.notna(prior) and recent>prior and pd.notna(price_change) and price_change<30)})
    return pd.DataFrame(rows)

def _value_scores(per):
    if per.empty: return pd.DataFrame()
    per=per.copy()
    sid=_col(per,["stock_id"]); dcol=_col(per,["date"])
    percol=_col(per,["PER","per"]); pbrcol=_col(per,["PBR","pbr"])
    if not sid or not dcol: return pd.DataFrame()
    per["date"]=pd.to_datetime(per["date"],errors="coerce")
    for c in [percol,pbrcol]:
        if c: per[c]=_num(per[c])
    rows=[]
    for stock,g in per.groupby(sid):
        g=g.sort_values("date")
        latest=g.iloc[-1]
        pe=float(latest[percol]) if percol and pd.notna(latest[percol]) else np.nan
        pbr=float(latest[pbrcol]) if pbrcol and pd.notna(latest[pbrcol]) else np.nan
        hist=g.tail(750)
        pe_med=hist.loc[hist[percol].between(1,40),percol].median() if percol else np.nan
        score=0
        score += 40 if pd.notna(pe) and 0<pe<=18 else (20 if pd.notna(pe) and pe<=25 else 0)
        score += 25 if pd.notna(pbr) and 0<pbr<=2 else (10 if pd.notna(pbr) and pbr<=3 else 0)
        score += 20 if pd.notna(pe_med) and pd.notna(pe) and pe<pe_med else 0
        eps= (float(latest["股價淨值比"]) if False else np.nan)
        rows.append({"股票代碼":stock,"本益比":round(pe,2) if pd.notna(pe) else None,
          "股價淨值比":round(pbr,2) if pd.notna(pbr) else None,
          "歷史本益比中位數":round(float(pe_med),2) if pd.notna(pe_med) else None,
          "價值分數":score,"簡化合理價":"需 EPS 資料，V1.0 暫不估算",
          "_pass":bool(pd.notna(pe) and 0<pe<=18 and pd.notna(pbr) and 0<pbr<=3)})
    return pd.DataFrame(rows)

def run_scan(token=None, price_days=300, revenue_months=12, tickers=None):
    today=date.today()
    start_price=today-timedelta(days=price_days+80)
    start_rev=today-timedelta(days=365*(2 if revenue_months>12 else 1)+60)
    start_per=today-timedelta(days=365*3)
    notes=[]
    # FinMind supports broad dataset queries; custom ticker mode filters after download.
    prices=_clean_price(_fetch("TaiwanStockPrice",start_price,token,today))
    if prices.empty: raise RuntimeError("沒有取得每日股價資料，請稍後重試或檢查 API Token。")
    prices["date"]=pd.to_datetime(prices["date"],errors="coerce")
    if tickers:
        prices=prices[prices["stock_id"].astype(str).isin(tickers)]
    trend=_price_scores(prices)
    trend=trend[trend["_pass"]].drop(columns=["_pass"]).sort_values("趨勢分數",ascending=False) if not trend.empty else trend
    rev=_fetch("TaiwanStockMonthRevenue",start_rev,token,today)
    if tickers and not rev.empty: rev=rev[rev["stock_id"].astype(str).isin(tickers)]
    growth=_growth_scores(rev,prices)
    growth=growth[growth["_pass"]].drop(columns=["_pass"]).sort_values("成長分數",ascending=False) if not growth.empty else growth
    per=_fetch("TaiwanStockPER",start_per,token,today)
    if tickers and not per.empty: per=per[per["stock_id"].astype(str).isin(tickers)]
    value=_value_scores(per)
    value=value[value["_pass"]].drop(columns=["_pass"]).sort_values("價值分數",ascending=False) if not value.empty else value
    # Add names from stock info when possible.
    try:
        info=_fetch(" TaiwanStockInfo".strip(),today-timedelta(days=10),token,today)
        namecol=_col(info,["stock_name","name"])
        if namecol and "stock_id" in info:
            names=info[["stock_id",namecol]].drop_duplicates("stock_id").rename(columns={namecol:"公司名稱"})
            for df in [trend,growth,value]:
                if not df.empty: df.insert(1,"公司名稱",df["股票代碼"].map(names.set_index("stock_id")["公司名稱"]))
    except Exception:
        notes.append("公司名稱資料未能取得，結果以股票代碼顯示。")
    notes.append("V1.0 為初版規則篩選；全市場結果受資料 API 回傳筆數、授權與資料完整度影響，請檢查資料日期。")
    notes.append("價值型目前使用本益比與股價淨值比初篩，尚未納入完整 EPS/現金流估值；合理價欄位不會憑空估算。")
    return {"trend":trend,"growth":growth,"value":value}, notes
