# NeuroFX Flutter Dashboard

This directory contains the Flutter web application that serves as the interactive frontend for NeuroFX. The dashboard displays live predictions, model architecture, and evaluation metrics by consuming the Flask REST API provided by the Python backend.

## Prerequisites

- Flutter SDK 3.41 or later, including the Dart SDK
- A modern web browser (Chrome recommended for best compatibility during development)
- The NeuroFX Python backend running on `http://localhost:5000`

If Flutter is not installed, follow the official installation guide at https://docs.flutter.dev/get-started/install. Verify the installation by running:

```
flutter doctor
```

Ensure there are no reported issues related to Chrome or web development before proceeding.

## File structure

```
flutter_dashboard/
├── pubspec.yaml              Flutter package manifest, lists dependencies
├── analysis_options.yaml     Dart linting rules
├── .gitignore
├── lib/
│   ├── main.dart             Application entry point, theming, tab navigation
│   ├── services/
│   │   └── api_service.dart  HTTP client for the Flask API
│   └── screens/
│       ├── dashboard_screen.dart    Live prediction view with charts
│       ├── models_screen.dart       Architecture diagram and model details
│       └── metrics_screen.dart      Classification and financial metrics
└── web/
    ├── index.html            Web application HTML shell
    └── manifest.json         Progressive web app metadata
```

The auto-generated directories (`build/`, `.dart_tool/`, `android/`, `ios/`, and others) have been excluded from this submission as they are regenerated automatically by Flutter during setup.

## Installation

From the `flutter_dashboard/` directory, install the required packages:

```
flutter pub get
```

This downloads all dependencies listed in `pubspec.yaml`, including:

- `http` - for API requests to the Flask backend
- `fl_chart` - for rendering price charts and probability bars
- `provider` - for state management
- `intl` - for number and date formatting

## Running the dashboard

1. Ensure the Python backend is running (see `python_backend/README.md`). The dashboard will display errors if the backend is not reachable on `http://localhost:5000`.

2. From the `flutter_dashboard/` directory, start the Flutter web app:

   ```
   flutter run -d chrome
   ```

   On first run this will build the web application and launch it in Chrome. Subsequent runs are faster due to Flutter's hot reload.

   Alternatively, to run on a specific port:

   ```
   flutter run -d chrome --web-port=8080
   ```

3. The dashboard should open automatically in a new browser window. If not, open `http://localhost:8080` manually.

## Dashboard features

The dashboard is organised into three tabs.

**Dashboard tab** displays the current prediction for a selected currency pair. It shows the ensemble prediction (Up, Neutral, or Down), a confidence bar, a 30-day price chart, a breakdown of contributions from each sub-model, and the full probability distribution. Users can switch between currency pairs using the dropdown at the top.

**Models tab** presents the system architecture as a flow diagram and lists each component with its type, hyperparameters, and purpose. This tab is primarily informational and is useful for understanding how predictions are formed.

**Metrics tab** displays both classification and financial backtesting results in tabular and graphical form. Results are shown for every trained currency pair, allowing quick comparison of performance across instruments.

All data is fetched from the Flask API when the dashboard loads. A refresh button at the top right re-queries the API without reloading the page.

## Building for production

To produce a deployable build of the web application:

```
flutter build web
```

The compiled application will appear in the `build/web/` directory and can be served by any static web host.

## Troubleshooting

**"Unable to connect to the Flask API"**
The Python backend is not running or is running on a different port. Confirm it is accessible at `http://localhost:5000/api/health`. If the backend uses a different URL, edit the base URL constant in `lib/services/api_service.dart`.

**Flutter dependencies fail to resolve**
Run `flutter clean` followed by `flutter pub get` to reset the dependency cache.

**Browser shows a blank page or CORS errors**
The Flask API must have CORS enabled for cross-origin requests. The provided `api_server.py` handles this through `flask-cors`. If CORS errors persist, confirm the backend is running and has completed its startup sequence before loading the dashboard.

**"Flutter command not found"**
The Flutter SDK is not on the system PATH. Follow the instructions in the Flutter installation guide to add it, then verify with `flutter --version`.

## Notes

The dashboard is a client-side Flutter web application. It contains no business logic of its own; all predictions, metrics, and feature importance data are computed by the Python backend and served over HTTP. This separation ensures that the Flutter code remains a thin presentation layer and can be replaced with a different frontend (mobile, desktop) without modification to the machine learning pipeline.
