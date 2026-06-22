"""Default ticker universe and benchmark definitions."""

DEFAULT_UNIVERSE = ["AAPL", "MSFT", "GOOGL", "AMZN", "JNJ", "SPY"]

BENCHMARK_TICKER = "SPY"

# Trading days per year (approximate)
TRADING_DAYS_PER_YEAR = 252

# Walk-forward window: 6 months ≈ 126 trading days
WINDOW_TRADING_DAYS = 126
