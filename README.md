# NeuroFX: A Hybrid AI-Based Forex Forecasting System

**Author:** Prashant Kumar
**Student number:** 2249164
**Degree:** BSc Computer Science, Swansea University
**Submission:** Final Year Project, 24 April 2026

## Overview

NeuroFX is a hybrid multimodal forex forecasting system that predicts the short-term directional movement of major currency pairs. The system integrates three data modalities (technical indicators, macroeconomic fundamentals, and institutional positioning data) through a stacking ensemble architecture, and is served via a Flask REST API consumed by a Flutter web dashboard.

For a full description of the methodology, architecture, and results, please refer to the dissertation document submitted alongside this codebase.

## Repository structure

```
2249164/
├── README.md              (this file)
├── python_backend/        (ML pipeline, training, and API server)
│   └── README.md          (Python setup instructions)
└── flutter_dashboard/     (Flutter web frontend)
    └── README.md          (Flutter setup instructions)
```

## Quick start (for markers)

The system consists of two independent components that communicate over HTTP:

1. The Python backend trains the models and serves predictions via a REST API on port 5000.
2. The Flutter dashboard is a web application that fetches predictions from the API and displays them in an interactive interface.

**To run the full system end to end:**

1. Follow the instructions in `python_backend/README.md` to install dependencies, train the models (or use the provided pre-trained models), and start the Flask server.
2. In a separate terminal, follow the instructions in `flutter_dashboard/README.md` to start the Flutter web app.
3. Open a web browser to the URL shown by Flutter (typically `http://localhost:8080`) to interact with the dashboard.

Each README provides detailed instructions for its component, including prerequisites, installation steps, and usage examples.

## Key files

- **Dissertation:** submitted separately as a PDF document
- **Python source code:** `python_backend/`
- **Flutter source code:** `flutter_dashboard/`
- **Evaluation figures:** `python_backend/evaluation/` (confusion matrix, cumulative returns plot, feature importance plot)
- **Pre-trained models (if included):** `python_backend/models/`

## Results summary

Key results reported in the dissertation, evaluated on the EUR/USD test set (October 2022 to December 2024):

- Three-class classification accuracy: 40.7 percent
- Cumulative return: +8.24 percent over test period
- Sharpe ratio: 0.333 (0.543 with 60 percent confidence threshold)
- Maximum drawdown: 4.11 percent
- Outperforms buy-and-hold on four of seven currency pairs

## Acknowledgements

This project was developed under the supervision of the Department of Computer Science at Swansea University.
