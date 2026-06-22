"""
Walk-Forward Investment Strategy Simulator
Streamlit application entry point.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import sys
import traceback
from typing import List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Walk-Forward Strategy Simulator",
    page_icon="📈",
    layout="wide",
)

# ── Local imports ─────────────────────────────────────────────────────────────
from data.loader import get_close_prices
from data.universe import DEFAULT_UNIVERSE, BENCHMARK_TICKER, WINDOW_TRADING_DAYS
from engine.walkforward import SimulationConfig, run_simulation
from metrics.performance import compute_all_metrics
from strategy.risk import get_risk_profile, RISK_PROFILES

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Parâmetros")

    tickers_input = st.text_area(
        "Universo de tickers (um por linha)",
        value="\n".join(DEFAULT_UNIVERSE),
        height=160,
    )
    tickers: List[str] = [t.strip().upper() for t in tickers_input.splitlines() if t.strip()]

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Data início", value=pd.Timestamp("2020-01-02"))
    with col2:
        end_date = st.date_input("Data fim", value=pd.Timestamp("2024-12-31"))

    rebalance_options = {
        "Semanal": "W",
        "Mensal": "ME",
        "Diário": "B",
    }
    rebalance_label = st.selectbox("Frequência de rebalanceamento", list(rebalance_options))
    rebalance_freq = rebalance_options[rebalance_label]

    risk_label = st.selectbox(
        "Nível de risco",
        ["conservador", "equilibrado", "agressivo"],
        index=1,
    )

    commission_pct = st.slider("Comissão (%)", 0.0, 0.5, 0.1, 0.05) / 100
    slippage_pct = st.slider("Slippage (%)", 0.0, 0.5, 0.1, 0.05) / 100

    initial_capital = st.number_input(
        "Capital inicial (USD)", min_value=1_000, value=100_000, step=5_000
    )

    use_ml = st.toggle("Módulo ML (regressão logística)", value=False)

    run_button = st.button("▶ Simular", type="primary", use_container_width=True)

# ── Main area ─────────────────────────────────────────────────────────────────
st.title("📈 Simulador de Estratégia Walk-Forward")
st.caption(
    "Janela deslizante de 6 meses · Sem look-ahead · Comparação com buy-and-hold"
)

if not run_button:
    st.info(
        "Configure os parâmetros na barra lateral e clique em **▶ Simular** para iniciar."
    )
    st.stop()

# ── Validate inputs ───────────────────────────────────────────────────────────
if not tickers:
    st.error("Introduza pelo menos um ticker.")
    st.stop()

if start_date >= end_date:
    st.error("A data de início deve ser anterior à data de fim.")
    st.stop()

# ── Download data ─────────────────────────────────────────────────────────────
# We need data from (start_date - 6 months) for the first window warm-up
warmup_start = (pd.Timestamp(start_date) - pd.DateOffset(months=7)).strftime("%Y-%m-%d")
all_tickers = list(set(tickers + [BENCHMARK_TICKER]))

with st.spinner("A descarregar dados históricos…"):
    try:
        prices = get_close_prices(
            all_tickers,
            start=warmup_start,
            end=str(end_date),
        )
    except Exception as e:
        st.error(f"Erro ao descarregar dados: {e}")
        st.stop()

# Fill small gaps; drop columns with >20% missing
prices = prices.ffill(limit=5).dropna(axis=1, thresh=int(len(prices) * 0.8))
available_tickers = [t for t in tickers if t in prices.columns]

if not available_tickers:
    st.error("Nenhum ticker com dados disponíveis no período selecionado.")
    st.stop()

missing = set(tickers) - set(available_tickers)
if missing:
    st.warning(f"Tickers sem dados suficientes removidos: {', '.join(sorted(missing))}")

# ── Run simulation ────────────────────────────────────────────────────────────
risk_profile = get_risk_profile(risk_label)

config = SimulationConfig(
    tickers=available_tickers,
    start_date=str(start_date),
    end_date=str(end_date),
    initial_capital=float(initial_capital),
    rebalance_freq=rebalance_freq,
    window_days=WINDOW_TRADING_DAYS,
    commission_pct=commission_pct,
    slippage_pct=slippage_pct,
    risk_profile=risk_profile,
    benchmark_ticker=BENCHMARK_TICKER,
    use_ml=use_ml,
    random_seed=42,
)

with st.spinner("A simular estratégia walk-forward…"):
    try:
        result = run_simulation(prices, config)
    except Exception as e:
        st.error(f"Erro durante a simulação:\n\n{traceback.format_exc()}")
        st.stop()

# ── Compute metrics ───────────────────────────────────────────────────────────
strategy_metrics = compute_all_metrics(result.equity_curve, result.transactions)
bah_metrics = compute_all_metrics(result.benchmark_bah, [])
ew_metrics = compute_all_metrics(result.benchmark_ew, [])

# ── Metrics table ─────────────────────────────────────────────────────────────
st.subheader("📊 Métricas de Desempenho")

def fmt_pct(v: float) -> str:
    return f"{v:.2%}" if not np.isnan(v) else "—"

def fmt_x(v: float) -> str:
    return f"{v:.2f}" if not np.isnan(v) else "—"

def fmt_n(v: float) -> str:
    return f"{int(v):,}" if not np.isnan(v) else "—"

metric_rows = [
    ("Retorno Total",       fmt_pct, "total_return"),
    ("CAGR",                fmt_pct, "cagr"),
    ("Volatilidade Anual",  fmt_pct, "annualised_vol"),
    ("Sharpe Ratio",        fmt_x,   "sharpe"),
    ("Sortino Ratio",       fmt_x,   "sortino"),
    ("Max Drawdown",        fmt_pct, "max_drawdown"),
    ("Win Rate",            fmt_pct, "win_rate"),
    ("Nº Transações",       fmt_n,   "num_transactions"),
]

table_data = {
    "Métrica": [r[0] for r in metric_rows],
    "Estratégia WF": [r[1](strategy_metrics[r[2]]) for r in metric_rows],
    f"Buy & Hold {BENCHMARK_TICKER}": [r[1](bah_metrics[r[2]]) for r in metric_rows],
    "Buy & Hold EW": [r[1](ew_metrics[r[2]]) for r in metric_rows],
}
st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

# ── Equity curve chart ────────────────────────────────────────────────────────
st.subheader("📈 Curva de Capital")

fig_eq = go.Figure()
for label, series, color in [
    ("Estratégia Walk-Forward", result.equity_curve, "#2196F3"),
    (f"Buy & Hold {BENCHMARK_TICKER}", result.benchmark_bah, "#FF9800"),
    ("Buy & Hold Equal-Weight", result.benchmark_ew, "#4CAF50"),
]:
    if not series.empty:
        fig_eq.add_trace(go.Scatter(
            x=series.index, y=series.values,
            name=label, line=dict(color=color, width=2),
        ))

fig_eq.update_layout(
    xaxis_title="Data",
    yaxis_title="Valor da Carteira (USD)",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    height=420,
)
st.plotly_chart(fig_eq, use_container_width=True)

# ── Drawdown chart ────────────────────────────────────────────────────────────
st.subheader("📉 Drawdown")

from metrics.performance import drawdown_series as dd_series

fig_dd = go.Figure()
for label, series, color in [
    ("Estratégia Walk-Forward", result.equity_curve, "#2196F3"),
    (f"Buy & Hold {BENCHMARK_TICKER}", result.benchmark_bah, "#FF9800"),
]:
    if not series.empty:
        dd = dd_series(series) * 100
        fig_dd.add_trace(go.Scatter(
            x=dd.index, y=dd.values,
            name=label, line=dict(color=color, width=1.5),
            fill="tozeroy", fillcolor=color.replace(")", ", 0.1)").replace("rgb", "rgba") if color.startswith("rgb") else color + "1A",
        ))

fig_dd.update_layout(
    xaxis_title="Data",
    yaxis_title="Drawdown (%)",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    height=300,
)
st.plotly_chart(fig_dd, use_container_width=True)

# ── Exposure over time ────────────────────────────────────────────────────────
st.subheader("🔀 Exposição ao Mercado")

if not result.exposure_curve.empty:
    fig_exp = go.Figure()
    fig_exp.add_trace(go.Scatter(
        x=result.exposure_curve.index,
        y=(result.exposure_curve * 100).values,
        name="Exposição (%)",
        fill="tozeroy",
        line=dict(color="#9C27B0", width=1.5),
    ))
    fig_exp.update_layout(
        xaxis_title="Data",
        yaxis_title="Exposição (%)",
        yaxis=dict(range=[0, 110]),
        height=260,
    )
    st.plotly_chart(fig_exp, use_container_width=True)

# ── Walk-forward parameters history ──────────────────────────────────────────
if result.params_history:
    st.subheader("🔧 Parâmetros Walk-Forward Selecionados")
    params_df = pd.DataFrame(
        result.params_history, columns=["Data", "MA Window", "Momentum Lookback"]
    )
    params_df["Data"] = params_df["Data"].dt.date
    st.dataframe(params_df, use_container_width=True, hide_index=True)

# ── Transaction log ───────────────────────────────────────────────────────────
if result.transactions:
    st.subheader("🧾 Log de Transações")
    txn_df = pd.DataFrame([
        {
            "Data": t.date,
            "Ticker": t.ticker,
            "Ação": t.action,
            "Ações": round(t.shares, 4),
            "Preço (USD)": round(t.price, 2),
            "Comissão (USD)": round(t.commission, 2),
            "Slippage (USD)": round(t.slippage_cost, 2),
            "Valor (USD)": round(t.value, 2),
        }
        for t in result.transactions
    ])
    st.dataframe(txn_df, use_container_width=True, hide_index=True)
else:
    st.info("Nenhuma transação executada no período.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "⚠️ Esta é uma ferramenta de simulação educativa. "
    "Resultados de backtest não garantem desempenho futuro. "
    "Não constitui aconselhamento financeiro."
)
