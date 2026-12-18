import streamlit as st
import pandas as pd
from datetime import date, timedelta
from scanner import run_scan, STRATEGY_DESCRIPTIONS

st.set_page_config(page_title="台股三策略選股雷達", page_icon="📡", layout="wide")
st.title("📡 台股三策略選股雷達")
st.caption("V1.0｜技術趨勢、低基期成長、合理價價值｜研究輔助工具，非投資建議")

with st.sidebar:
    st.header("掃描設定")
    token = st.text_input("FinMind API Token（選填）", type="password",
        help="可先不填；若資料量或 API 權限受限，再至 FinMind 申請 Token。")
    days = st.slider("技術資料回溯天數", 220, 500, 300, 20)
    rev_months = st.slider("營收回溯月數", 6, 24, 12)
    universe = st.radio("掃描範圍", ["上市＋上櫃（全市場）", "自訂股票代碼"])
    tickers_text = ""
    if universe == "自訂股票代碼":
        tickers_text = st.text_area("股票代碼（逗號或換行分隔）", "1795, 3704, 3563, 3217")
    run = st.button("🚀 開始掃描", type="primary", use_container_width=True)

st.info("資料來源：FinMind 公開資料 API。首次全市場掃描可能較久，且會受資料源流量與可用資料範圍影響。")

tabs = st.tabs(["麥克莫菲趨勢型", "低基期成長型", "合理價價值型", "策略說明"])
if run:
    custom = None
    if universe == "自訂股票代碼":
        custom = [x.strip() for x in tickers_text.replace("\n", ",").split(",") if x.strip()]
    with st.spinner("正在下載行情、營收與估值資料並計算分數……"):
        try:
            results, notes = run_scan(token=token or None, price_days=days,
                                      revenue_months=rev_months, tickers=custom)
            st.session_state["results"] = results
            st.session_state["notes"] = notes
        except Exception as e:
            st.error(f"掃描失敗：{e}")
            st.stop()

if "results" in st.session_state:
    results = st.session_state["results"]
    for note in st.session_state.get("notes", []):
        st.warning(note)
    labels = ["trend", "growth", "value"]
    for tab, key in zip(tabs[:3], labels):
        with tab:
            df = results.get(key, pd.DataFrame())
            st.subheader(STRATEGY_DESCRIPTIONS[key]["title"])
            st.caption(STRATEGY_DESCRIPTIONS[key]["summary"])
            if df.empty:
                st.warning("目前沒有股票通過最低篩選門檻。可調整條件或改用自訂股票代碼測試。")
            else:
                st.metric("符合條件檔數", len(df))
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.download_button("下載 CSV", df.to_csv(index=False).encode("utf-8-sig"),
                                   file_name=f"{key}_screen.csv", mime="text/csv")
    with tabs[3]:
        for key in labels:
            st.markdown(f"### {STRATEGY_DESCRIPTIONS[key]['title']}")
            st.write(STRATEGY_DESCRIPTIONS[key]["details"])
else:
    for tab, key in zip(tabs[:3], ["trend", "growth", "value"]):
        with tab:
            st.subheader(STRATEGY_DESCRIPTIONS[key]["title"])
            st.write(STRATEGY_DESCRIPTIONS[key]["summary"])
            st.write(STRATEGY_DESCRIPTIONS[key]["details"])
    with tabs[3]:
        for key, desc in STRATEGY_DESCRIPTIONS.items():
            st.markdown(f"### {desc['title']}")
            st.write(desc["details"])

st.divider()
st.caption("注意：資料可能延遲、缺漏或有修訂。V1.0 的合理價是簡化估值模型，不等同研究報告；請勿單憑篩選結果交易。")
