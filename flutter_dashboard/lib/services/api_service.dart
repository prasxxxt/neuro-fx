import 'dart:convert';
import 'package:http/http.dart' as http;

/// Handles all communication with the NeuroFX Flask API.
/// Change [baseUrl] if running the backend on a different host.
class ApiService {
  static const String baseUrl = 'http://localhost:5000/api';

  static Future<Map<String, dynamic>> healthCheck() async {
    final resp = await http.get(Uri.parse('$baseUrl/health'));
    return json.decode(resp.body);
  }

  static Future<Map<String, dynamic>> getModelInfo() async {
    final resp = await http.get(Uri.parse('$baseUrl/models/info'));
    return json.decode(resp.body);
  }

  static Future<List<Map<String, dynamic>>> getPairs() async {
    final resp = await http.get(Uri.parse('$baseUrl/pairs'));
    final data = json.decode(resp.body);
    return List<Map<String, dynamic>>.from(data['pairs']);
  }

  static Future<PredictionResult> getDemoPrediction(String pair) async {
    final resp = await http.get(Uri.parse('$baseUrl/predict/demo?pair=$pair'));
    if (resp.statusCode != 200) {
      throw Exception('Prediction failed: ${resp.statusCode}');
    }
    return PredictionResult.fromJson(json.decode(resp.body));
  }

  static Future<List<Map<String, dynamic>>> getAllPredictions() async {
    final resp = await http.get(Uri.parse('$baseUrl/predict/all'));
    final data = json.decode(resp.body);
    return List<Map<String, dynamic>>.from(data['predictions']);
  }

  static Future<Map<String, dynamic>> getMetrics({String pair = 'EURUSD'}) async {
    final resp = await http.get(Uri.parse('$baseUrl/metrics?pair=$pair'));
    return json.decode(resp.body);
  }

  static Future<Map<String, double>> getFeatureImportance({String pair = 'EURUSD'}) async {
    final resp = await http.get(Uri.parse('$baseUrl/feature-importance?pair=$pair'));
    final data = json.decode(resp.body);
    final imp = data['feature_importance'] as Map<String, dynamic>;
    return imp.map((k, v) => MapEntry(k, (v as num).toDouble()));
  }
}

/// Structured prediction response from the API
class PredictionResult {
  final String pair;
  final String prediction;
  final int predictionValue;
  final double confidence;
  final Map<String, double> probabilities;
  final Map<String, Map<String, double>> subModelOutputs;
  final List<PricePoint>? priceHistory;
  final double? currentPrice;
  final String timestamp;

  PredictionResult({
    required this.pair,
    required this.prediction,
    required this.predictionValue,
    required this.confidence,
    required this.probabilities,
    required this.subModelOutputs,
    this.priceHistory,
    this.currentPrice,
    required this.timestamp,
  });

  factory PredictionResult.fromJson(Map<String, dynamic> js) {
    final probs = (js['probabilities'] as Map<String, dynamic>)
        .map((k, v) => MapEntry(k, (v as num).toDouble()));

    final subs = <String, Map<String, double>>{};
    if (js['sub_model_outputs'] != null) {
      (js['sub_model_outputs'] as Map<String, dynamic>).forEach((model, out) {
        subs[model] = (out as Map<String, dynamic>)
            .map((k, v) => MapEntry(k, (v as num).toDouble()));
      });
    }

    List<PricePoint>? history;
    if (js['price_history'] != null) {
      history = (js['price_history'] as List)
          .map((p) => PricePoint.fromJson(p))
          .toList();
    }

    return PredictionResult(
      pair: js['pair'] ?? '',
      prediction: js['prediction'] ?? '',
      predictionValue: js['prediction_value'] ?? 0,
      confidence: (js['confidence'] as num?)?.toDouble() ?? 0.0,
      probabilities: probs,
      subModelOutputs: subs,
      priceHistory: history,
      currentPrice: (js['current_price'] as num?)?.toDouble(),
      timestamp: js['timestamp'] ?? '',
    );
  }
}

/// Single OHLC candle used for charting
class PricePoint {
  final String date;
  final double open, high, low, close;

  PricePoint({
    required this.date,
    required this.open,
    required this.high,
    required this.low,
    required this.close,
  });

  factory PricePoint.fromJson(Map<String, dynamic> js) => PricePoint(
        date: js['date'] ?? '',
        open: (js['open'] as num).toDouble(),
        high: (js['high'] as num).toDouble(),
        low: (js['low'] as num).toDouble(),
        close: (js['close'] as num).toDouble(),
      );
}
