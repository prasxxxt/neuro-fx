"""
NeuroFX - Configuration
Prashant Kumar, Swansea University (2249164)

Central configuration for the NeuroFX hybrid forex forecasting system.
All tuneable parameters, API keys, data source mappings, and file paths
live here so that nothing is hard-coded across the codebase.
"""

# Supported currency pairs - the seven most liquid major pairs
CURRENCY_PAIRS = [
    "EURUSD", "GBPUSD", "USDJPY",
    "AUDUSD", "USDCAD", "USDCHF", "NZDUSD",
]

PRIMARY_PAIR = "EURUSD"

# Timeframes available for analysis
TIMEFRAMES = ["1h", "4h", "1d"]
PRIMARY_TIMEFRAME = "1d"

# Date range for historical training data
DATA_START_DATE = "2010-01-01"
DATA_END_DATE   = "2024-12-31"

# Chronological split ratios (no shuffling - preserves temporal order)
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# Volatility-adjusted labelling: threshold τ = TAU_FRACTION × ATR / price.
# A lower value produces more Up/Down labels; higher produces more Neutral.
TAU_ATR_FRACTION = 0.3

LABEL_MAP   = {-1: "Down", 0: "Neutral", 1: "Up"}
NUM_CLASSES = 3

# How many past trading days the time-series model receives as context
LOOKBACK_WINDOW = 10

# --- Sub-model hyperparameters ---

TIMESERIES_MODEL_PARAMS = {
    "hidden_layer_sizes": (256, 128, 64),
    "activation":         "relu",
    "solver":             "adam",
    "max_iter":           800,
    "early_stopping":     True,
    "validation_fraction": 0.1,
    "learning_rate":      "adaptive",
    "learning_rate_init": 5e-4,
    "alpha":              1e-4,
    "random_state":       42,
}

FUNDAMENTAL_MODEL_PARAMS = {
    "n_estimators":    300,
    "max_depth":       4,
    "learning_rate":   0.05,
    "subsample":       0.8,
    "min_samples_split": 5,
    "min_samples_leaf":  3,
    "random_state":    42,
}

SENTIMENT_MODEL_PARAMS = {
    "hidden_layer_sizes": (128, 64, 32),
    "activation":         "relu",
    "solver":             "adam",
    "max_iter":           800,
    "early_stopping":     True,
    "validation_fraction": 0.1,
    "learning_rate":      "adaptive",
    "learning_rate_init": 5e-4,
    "alpha":              1e-4,
    "random_state":       42,
}

ENSEMBLE_MODEL_PARAMS = {
    "n_estimators":      200,
    "max_depth":         3,
    "learning_rate":     0.1,
    "subsample":         0.8,
    "min_samples_split": 5,
    "random_state":      42,
}

WALK_FORWARD_FOLDS = 5

# --- File-system layout ---

RAW_DATA_DIR      = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
MODELS_DIR        = "models"
EVALUATION_DIR    = "evaluation"

# --- Currency-pair → (base, quote) mapping ---
# Used to decide which FRED series to pull for each pair.

PAIR_CURRENCY_MAP = {
    "EURUSD": ("EUR", "USD"),
    "GBPUSD": ("GBP", "USD"),
    "USDJPY": ("USD", "JPY"),
    "AUDUSD": ("AUD", "USD"),
    "USDCAD": ("USD", "CAD"),
    "USDCHF": ("USD", "CHF"),
    "NZDUSD": ("NZD", "USD"),
}

# --- FRED (Federal Reserve Economic Data) series IDs ---
# Each currency's key macro indicators.  Where a series is unavailable
# the pipeline falls back to synthetic data for that feature.

FRED_SERIES = {
    "USD": {
        "gdp_growth":    "A191RL1Q225SBEA",
        "interest_rate": "FEDFUNDS",
        "inflation":     "CPIAUCSL",
        "unemployment":  "UNRATE",
        "trade_balance": "BOPGSTB",
    },
    "EUR": {
        "gdp_growth":    "CLVMNACSCAB1GQEA19",
        "interest_rate": "IR3TIB01EZM156N",
        "inflation":     "CP0000EZ19M086NEST",
        "unemployment":  "LRHUTTTTEZM156S",
        "trade_balance": "BPBLTT01EZQ636S",
    },
    "GBP": {
        "gdp_growth":    "NAEXKP01GBQ189S",
        "interest_rate": "IR3TIB01GBM156N",
        "inflation":     "CPALTT01GBM659N",
        "unemployment":  "LRHUTTTTGBM156S",
        "trade_balance": "BPBLTT01GBQ636S",
    },
    "JPY": {
        "gdp_growth":    "NAEXKP01JPQ189S",
        "interest_rate": "IR3TIB01JPM156N",
        "inflation":     "CPALTT01JPM659N",
        "unemployment":  "LRHUTTTTJPM156S",
        "trade_balance": "BPBLTT01JPQ636S",
    },
    "AUD": {
        "gdp_growth":    "NAEXKP01AUQ189S",
        "interest_rate": "IR3TIB01AUM156N",
        "inflation":     "CPALTT01AUQ659N",
        "unemployment":  "LRHUTTTTAUM156S",
        "trade_balance": "BPBLTT01AUQ636S",
    },
    "CAD": {
        "gdp_growth":    "NAEXKP01CAQ189S",
        "interest_rate": "IR3TIB01CAM156N",
        "inflation":     "CPALTT01CAM659N",
        "unemployment":  "LRHUTTTTCAM156S",
        "trade_balance": "BPBLTT01CAQ636S",
    },
    "CHF": {
        "gdp_growth":    "NAEXKP01CHQ189S",
        "interest_rate": "IR3TIB01CHM156N",
        "inflation":     "CPALTT01CHM659N",
        "unemployment":  "LRHUTTTTCHM156S",
        "trade_balance": "BPBLTT01CHQ636S",
    },
    "NZD": {
        "gdp_growth":    "NAEXKP01NZQ189S",
        "interest_rate": "IR3TIB01NZM156N",
        "inflation":     "CPALTT01NZQ659N",
        "unemployment":  "LRHUTTPTNZM156S",
        "trade_balance": "BPBLTT01NZQ636S",
    },
}

# CFTC Commitment of Traders contract codes for each base currency
COT_CODES = {
    "EUR": "099741",
    "GBP": "096742",
    "JPY": "097741",
    "AUD": "232741",
    "CAD": "090741",
    "CHF": "092741",
    "NZD": "112741",
}
