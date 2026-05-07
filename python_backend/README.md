# NeuroFX Python Backend

This directory contains the complete Python implementation of NeuroFX, including the data pipeline, machine learning models, training scripts, and the Flask REST API that serves predictions to the dashboard.

## Prerequisites

- Python 3.11 or later
- pip package manager
- Approximately 500 MB of free disk space for data caching and trained models
- Internet connection for initial data download (not required once data is cached)

## Installation

1. Create and activate a virtual environment (recommended):

   ```
   python -m venv venv
   ```

   On Windows:
   ```
   venv\Scripts\activate
   ```

   On macOS or Linux:
   ```
   source venv/bin/activate
   ```

2. Install all required dependencies:

   ```
   pip install -r requirements.txt
   ```

3. (Optional) For macroeconomic fundamental data, set a FRED API key as an environment variable. The system falls back to synthetic data if this is not set, so setup will still complete without it.

   On Windows:
   ```
   set FRED_API_KEY=your_key_here
   ```

   On macOS or Linux:
   ```
   export FRED_API_KEY=your_key_here
   ```

   A free FRED API key can be obtained from https://fred.stlouisfed.org/docs/api/api_key.html.

## File structure and responsibilities

| File | Purpose |
|------|---------|
| `config.py` | Central configuration: currency pairs, hyperparameters, file paths, FRED series IDs |
| `data_pipeline.py` | Acquires OHLCV data from Yahoo Finance, fundamentals from FRED, positioning from CFTC. Computes all features. |
| `price_action.py` | Separate module containing ~40 candlestick and chart-structure features |
| `models_architecture.py` | Class definitions for the three sub-models and the ensemble meta-learner |
| `train_evaluate.py` | Trains models for a single currency pair, runs evaluation, generates plots |
| `train_all_pairs.py` | Trains models for all seven currency pairs and produces cross-pair reports |
| `compare_modes.py` | Runs the binary vs three-class labelling comparison experiment |
| `api_server.py` | Flask REST API that exposes eight endpoints for the dashboard |

## Data locations

The pipeline stores data and model artefacts in several subdirectories:

- **`data/`** - Cached raw data (CSV files) for each currency pair. Created automatically on first run. Once populated, subsequent runs skip network requests entirely.
- **`models/`** - Serialised trained models saved as `.joblib` files. One directory per currency pair. Created automatically during training.
- **`evaluation/`** - PNG plots and CSV metric files produced during evaluation. Includes the confusion matrix, cumulative returns chart, feature importance ranking, and walk-forward results.

If `data/` is pre-populated with cached CSV files from this submission, you can skip the download step entirely and proceed directly to training or running the API.

## Usage

### Option 1: Train from scratch

To train the primary EUR/USD model, generate evaluation plots, and save the trained artefacts:

```
python train_evaluate.py
```

This will take approximately 5 to 10 minutes on a standard laptop. The script will:

1. Download or load cached price, fundamental, and positioning data
2. Compute approximately 80 features per row
3. Split the data chronologically (70 percent train, 15 percent validation, 15 percent test)
4. Train the three sub-models
5. Construct the ensemble meta-learner
6. Train the Random Forest and single MLP baselines
7. Evaluate on the test set
8. Save plots to `evaluation/` and models to `models/EURUSD/`

To train all seven currency pairs:

```
python train_all_pairs.py
```

This takes 30 to 60 minutes depending on network speed and machine performance.

To run the binary versus three-class comparison experiment:

```
python compare_modes.py
```

### Option 2: Use pre-trained models

If pre-trained models are included in the `models/` directory of this submission, you can skip training entirely and proceed straight to running the API.

### Running the API server

Once models are trained (or pre-trained models are available), start the Flask API:

```
python api_server.py
```

The server will start on `http://localhost:5000` and load all available trained models into memory. You should see log output indicating which currency pairs have been successfully loaded.

### API endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Server status and list of loaded models |
| `/api/pairs` | GET | Available pairs with current prices |
| `/api/models/info` | GET | Architecture summary for all components |
| `/api/predict/demo?pair=EURUSD` | GET | Full prediction with sub-model breakdown |
| `/api/predict/all` | GET | Predictions for every loaded pair |
| `/api/metrics?pair=EURUSD` | GET | Classification and financial evaluation results |
| `/api/metrics/all` | GET | Cross-pair comparison results |
| `/api/feature-importance?pair=EURUSD` | GET | Fundamental model feature importance rankings |

You can test the API with curl or a browser:

```
curl http://localhost:5000/api/health
curl http://localhost:5000/api/predict/demo?pair=EURUSD
```

The API must be running before starting the Flutter dashboard.

## Troubleshooting

**"ModuleNotFoundError: No module named 'X'"**
Ensure the virtual environment is activated and `pip install -r requirements.txt` has completed without errors.

**Yahoo Finance returns no data**
Yahoo's API occasionally fails. The pipeline retries with alternative ticker formats. If both fail, check your internet connection or try again later. Cached data can be used in the meantime.

**FRED API returns 401 errors**
The FRED API key is missing or invalid. The system will fall back to synthetic fundamental data automatically. This is reported in the pipeline output.

**Port 5000 already in use**
Another application is using port 5000. Either stop that application, or edit the last line of `api_server.py` to use a different port.

## Notes on reproducibility

All training scripts use fixed random seeds (set in `config.py`) to ensure results can be reproduced exactly. Given the same data, the reported metrics will match the dissertation to several decimal places.

Market data from Yahoo Finance may have minor revisions over time. If you retrain several months after the original training, the most recent candles may have been adjusted by the data provider, producing small variations in the final metrics.
