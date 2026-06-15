import json
import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from openai import OpenAI


st.set_page_config(page_title="오늘의 종목 대시보드", layout="wide")


KOREAN_STOCKS = [
    {"name": "삼성전자", "ticker": "005930.KS"},
    {"name": "SK하이닉스", "ticker": "000660.KS"},
    {"name": "LG에너지솔루션", "ticker": "373220.KS"},
    {"name": "현대차", "ticker": "005380.KS"},
    {"name": "삼성바이오로직스", "ticker": "207940.KS"},
    {"name": "기아", "ticker": "000270.KS"},
    {"name": "NAVER", "ticker": "035420.KS"},
    {"name": "KB금융", "ticker": "105560.KS"},
    {"name": "셀트리온", "ticker": "068270.KS"},
    {"name": "POSCO홀딩스", "ticker": "005490.KS"},
]

OVERSEAS_STOCKS = [
    {"name": "Apple", "ticker": "AAPL"},
    {"name": "Microsoft", "ticker": "MSFT"},
    {"name": "NVIDIA", "ticker": "NVDA"},
    {"name": "Amazon", "ticker": "AMZN"},
    {"name": "Alphabet", "ticker": "GOOGL"},
    {"name": "Meta", "ticker": "META"},
]


def _to_display_price(value: float) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if abs(value) >= 100:
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def _to_change_text(change_pct: float) -> tuple[str, str]:
    if change_pct is None or (isinstance(change_pct, float) and math.isnan(change_pct)):
        return "-", "#666666"
    color = "#FF4444" if change_pct >= 0 else "#0066CC"
    sign = "+" if change_pct >= 0 else ""
    return f"{sign}{change_pct:.2f}%", color


@st.cache_data(ttl=300)
def fetch_quote(ticker: str) -> dict[str, float]:
    stock = yf.Ticker(ticker)
    current_price = np.nan
    prev_close = np.nan

    try:
        fast_info = stock.fast_info
        current_price = float(fast_info.get("lastPrice") or fast_info.get("regularMarketPrice") or np.nan)
        prev_close = float(fast_info.get("previousClose") or fast_info.get("lastClose") or np.nan)
    except Exception:
        pass

    try:
        hist = stock.history(period="5d", interval="1d", auto_adjust=False)
    except Exception:
        hist = pd.DataFrame()

    if not hist.empty and "Close" in hist:
        closes = hist["Close"].dropna()
        if np.isnan(current_price) and not closes.empty:
            current_price = float(closes.iloc[-1])
        if np.isnan(prev_close) and len(closes) >= 2:
            prev_close = float(closes.iloc[-2])

    change_pct = np.nan
    if not np.isnan(prev_close) and prev_close != 0 and not np.isnan(current_price):
        change_pct = (current_price - prev_close) / prev_close * 100

    return {"price": current_price, "prev_close": prev_close, "change_pct": change_pct}


@st.cache_data(ttl=300)
def fetch_history(ticker: str, period: str) -> pd.DataFrame:
    try:
        hist = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=False)
    except Exception:
        return pd.DataFrame()

    if hist.empty:
        return pd.DataFrame()

    hist = hist.reset_index()
    if "Datetime" in hist.columns and "Date" not in hist.columns:
        hist = hist.rename(columns={"Datetime": "Date"})
    return hist


def build_chart_frame(stocks: list[dict[str, str]], period: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    close_frame = pd.DataFrame()
    vol_frame = pd.DataFrame()

    for stock in stocks:
        hist = fetch_history(stock["ticker"], period)
        if hist.empty:
            continue

        date_col = "Date" if "Date" in hist.columns else hist.columns[0]
        series = hist[[date_col, "Close", "High", "Low"]].copy()
        series[date_col] = pd.to_datetime(series[date_col])
        series = series.dropna(subset=["Close"])
        if series.empty:
            continue

        close_series = series.set_index(date_col)["Close"].rename(stock["name"])
        vol_series = (((series["High"] - series["Low"]) / series["Close"]) * 100.0).rename(stock["name"])
        vol_series.index = series[date_col]
        vol_series = vol_series.sort_index()

        close_frame = close_frame.join(close_series, how="outer")
        vol_frame = vol_frame.join(vol_series, how="outer")

    return close_frame.sort_index(), vol_frame.sort_index()


def render_cards(stocks: list[dict[str, str]]) -> None:
    cols = st.columns(5)
    for idx, stock in enumerate(stocks):
        data = fetch_quote(stock["ticker"])
        change_text, color = _to_change_text(data["change_pct"])
        price_text = _to_display_price(data["price"])
        with cols[idx % 5]:
            st.markdown(
                f"""
                <div class="stock-card">
                    <div class="stock-name">{stock["name"]}</div>
                    <div class="stock-ticker">{stock["ticker"]}</div>
                    <div class="stock-price">{price_text}</div>
                    <div class="stock-change" style="color: {color};">{change_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def make_line_chart(df: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    palette = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]

    for i, column in enumerate(df.columns):
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[column],
                mode="lines",
                name=column,
                line=dict(width=2.5, color=palette[i % len(palette)]),
            )
        )

    fig.update_layout(
        title=title,
        template="plotly_white",
        height=460,
        margin=dict(l=20, r=20, t=60, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        font=dict(family="Noto Sans KR, sans-serif", size=13),
        hovermode="x unified",
        yaxis_title="종가",
        xaxis_title="날짜",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0.08)")
    return fig


def make_bar_chart(df: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    palette = [
        "#5B8FF9",
        "#5AD8A6",
        "#F6BD16",
        "#E8684A",
        "#6DC8EC",
        "#9270CA",
        "#FF9D4D",
        "#269A99",
        "#78D3F8",
        "#F08BB4",
    ]

    for i, column in enumerate(df.columns):
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df[column],
                name=column,
                marker_color=palette[i % len(palette)],
                opacity=0.82,
            )
        )

    fig.update_layout(
        title=title,
        template="plotly_white",
        height=460,
        margin=dict(l=20, r=20, t=60, b=20),
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        font=dict(family="Noto Sans KR, sans-serif", size=13),
        hovermode="x unified",
        yaxis_title="일간 변동성 (%)",
        xaxis_title="날짜",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0.08)")
    return fig


def get_market_snapshot_text(selected_name: str | None, selected_ticker: str | None, period_days: int) -> str:
    if not selected_ticker:
        return "선택된 종목이 없습니다."

    hist = fetch_history(selected_ticker, f"{period_days}d")
    if hist.empty or "Close" not in hist:
        return f"{selected_name}({selected_ticker})의 시장 데이터가 없습니다."

    close = hist["Close"].dropna()
    if close.empty:
        return f"{selected_name}({selected_ticker})의 시장 데이터가 없습니다."

    current = float(close.iloc[-1])
    start = float(close.iloc[0])
    change_pct = ((current - start) / start * 100) if start else np.nan
    high = float(hist["High"].max()) if "High" in hist else np.nan
    low = float(hist["Low"].min()) if "Low" in hist else np.nan

    lines = [
        f"종목: {selected_name} ({selected_ticker})",
        f"조회 기간: 최근 {period_days}일",
        f"현재 종가: {current:,.2f}",
        f"기간 시작 종가: {start:,.2f}",
        f"기간 수익률: {change_pct:.2f}%" if not np.isnan(change_pct) else "기간 수익률: 계산 불가",
        f"기간 최고가: {high:,.2f}" if not np.isnan(high) else "기간 최고가: 계산 불가",
        f"기간 최저가: {low:,.2f}" if not np.isnan(low) else "기간 최저가: 계산 불가",
    ]
    return "\n".join(lines)


def build_chat_context(period_days: int) -> str:
    selected_korean = [fetch_quote(stock["ticker"]) for stock in KOREAN_STOCKS]
    rows = []
    for stock, data in zip(KOREAN_STOCKS, selected_korean, strict=False):
        change_text, _ = _to_change_text(data["change_pct"])
        rows.append(
            {
                "시장": "한국",
                "종목": stock["name"],
                "티커": stock["ticker"],
                "현재가": None if np.isnan(data["price"]) else round(float(data["price"]), 2),
                "등락률": change_text,
            }
        )

    df = pd.DataFrame(rows)
    return json.dumps(
        {
            "최근한국종목요약": df.to_dict(orient="records"),
            "기간": f"{period_days}일",
        },
        ensure_ascii=False,
    )


def answer_with_openai(api_key: str, question: str, period_days: int, selected_stock_name: str | None, selected_stock_ticker: str | None) -> str:
    client = OpenAI(api_key=api_key)

    snapshot = get_market_snapshot_text(selected_stock_name, selected_stock_ticker, period_days)
    context = build_chat_context(period_days)

    messages = [
        {
            "role": "system",
            "content": (
                "너는 주식 대시보드 기반 한국어 챗봇이다. "
                "사용자가 제공한 yfinance 요약 데이터와 질문만을 바탕으로 답변한다. "
                "불확실한 내용은 추측하지 말고, 데이터가 부족하면 부족하다고 말한다. "
                "간결하지만 핵심이 있는 한국어로 답변한다."
            ),
        },
        {
            "role": "user",
            "content": (
                f"[대시보드 전체 요약]\n{context}\n\n"
                f"[선택 종목 시장 스냅샷]\n{snapshot}\n\n"
                f"[사용자 질문]\n{question}"
            ),
        },
    ]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.2,
    )
    return response.choices[0].message.content or "답변을 생성하지 못했습니다."


st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700;800&display=swap');
        html, body, [class*="css"] { font-family: 'Noto Sans KR', sans-serif; }
        .block-container { padding-top: 1.25rem; padding-bottom: 1.5rem; }
        .stock-card {
            background: linear-gradient(180deg, rgba(255,255,255,0.98), rgba(250,252,255,0.96));
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 18px;
            padding: 1rem 1rem 0.9rem 1rem;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
            min-height: 150px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            margin-bottom: 0.8rem;
        }
        .stock-name { font-size: 1.08rem; font-weight: 800; color: #0f172a; line-height: 1.2; }
        .stock-ticker { margin-top: 0.25rem; font-size: 0.82rem; color: #64748b; }
        .stock-price { margin-top: 0.7rem; font-size: 1.4rem; font-weight: 800; color: #111827; }
        .stock-change { margin-top: 0.45rem; font-size: 1.05rem; font-weight: 800; }
        .section-label { font-size: 1.1rem; font-weight: 800; color: #0f172a; margin: 0.35rem 0 0.75rem 0; }
        .subtle-note { color: #64748b; font-size: 0.88rem; margin-top: -0.35rem; margin-bottom: 0.2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("오늘의 종목 대시보드")

with st.sidebar:
    st.header("조회 기간")
    period_days = st.selectbox("기간 선택", [7, 30, 90], index=1, format_func=lambda x: f"{x}일")
    period = f"{period_days}d"

    st.divider()
    st.subheader("OpenAI API")
    api_key = st.text_input("API Key", type="password", help="OpenAI API 키를 입력하세요.")
    st.caption("이 키는 앱 실행 중에만 사용됩니다.")

st.markdown('<div class="section-label">한국 종목 10개</div>', unsafe_allow_html=True)
render_cards(KOREAN_STOCKS)

st.markdown('<div class="section-label">종목별 종가 추이</div>', unsafe_allow_html=True)
st.markdown('<div class="subtle-note">아래 차트는 선택한 조회 기간을 기준으로 표시됩니다.</div>', unsafe_allow_html=True)

tabs = st.tabs(["한국", "해외"])

with tabs[0]:
    close_df, vol_df = build_chart_frame(KOREAN_STOCKS, period)
    if close_df.empty:
        st.info("한국 종목 차트를 그릴 데이터가 없습니다.")
    else:
        st.plotly_chart(make_line_chart(close_df, f"한국 종목 종가 추이 ({period_days}일)"), use_container_width=True)
        st.plotly_chart(make_bar_chart(vol_df, f"한국 종목 일간 변동성 ({period_days}일, 고가-저가 비율)"), use_container_width=True)

with tabs[1]:
    close_df, vol_df = build_chart_frame(OVERSEAS_STOCKS, period)
    if close_df.empty:
        st.info("해외 종목 차트를 그릴 데이터가 없습니다.")
    else:
        st.plotly_chart(make_line_chart(close_df, f"해외 종목 종가 추이 ({period_days}일)"), use_container_width=True)
        st.plotly_chart(make_bar_chart(vol_df, f"해외 종목 일간 변동성 ({period_days}일, 고가-저가 비율)"), use_container_width=True)

st.markdown('<div class="section-label">주식 데이터 챗봇</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtle-note">대시보드의 yfinance 데이터와 입력한 API 키를 사용해 답변합니다.</div>',
    unsafe_allow_html=True,
)

chat_cols = st.columns([1.2, 0.8])
with chat_cols[0]:
    selected_stock_name = st.selectbox(
        "분석할 종목",
        options=["전체 요약"] + [stock["name"] for stock in KOREAN_STOCKS + OVERSEAS_STOCKS],
        index=0,
    )
with chat_cols[1]:
    selected_lookup = None
    if selected_stock_name != "전체 요약":
        for stock in KOREAN_STOCKS + OVERSEAS_STOCKS:
            if stock["name"] == selected_stock_name:
                selected_lookup = stock
                break

question = st.text_area("질문", placeholder="예: 최근 30일 기준으로 가장 강한 종목은 무엇인가요?")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

ask_clicked = st.button("질문하기", type="primary")

if ask_clicked:
    if not api_key:
        st.error("먼저 API Key를 입력해 주세요.")
    elif not question.strip():
        st.error("질문을 입력해 주세요.")
    else:
        with st.spinner("답변 생성 중..."):
            try:
                answer = answer_with_openai(
                    api_key=api_key,
                    question=question.strip(),
                    period_days=period_days,
                    selected_stock_name=None if selected_stock_name == "전체 요약" else selected_lookup["name"],
                    selected_stock_ticker=None if selected_stock_name == "전체 요약" else selected_lookup["ticker"],
                )
                st.session_state.chat_history.append({"question": question.strip(), "answer": answer})
            except Exception as e:
                st.error(f"OpenAI 응답 생성에 실패했습니다: {e}")

if st.session_state.chat_history:
    st.markdown("### 대화 기록")
    for item in reversed(st.session_state.chat_history[-5:]):
        st.markdown(
            f"""
            <div class="stock-card">
                <div class="stock-name">질문</div>
                <div style="margin-top:0.4rem; white-space:pre-wrap;">{item["question"]}</div>
                <div class="stock-name" style="margin-top:1rem;">답변</div>
                <div style="margin-top:0.4rem; white-space:pre-wrap;">{item["answer"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

