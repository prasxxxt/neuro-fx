import 'package:flutter/material.dart';
import 'package:fl_chart/fl_chart.dart';
import '../services/api_service.dart';

class DashboardScreen extends StatefulWidget {
  const DashboardScreen({super.key});
  @override
  State<DashboardScreen> createState() => _DashboardScreenState();
}

class _DashboardScreenState extends State<DashboardScreen> {
  static const _pairs = [
    'EURUSD', 'GBPUSD', 'USDJPY',
    'AUDUSD', 'USDCAD', 'USDCHF', 'NZDUSD',
  ];

  String _activePair = 'EURUSD';
  PredictionResult? _pred;
  bool _loading = false;
  String? _err;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    setState(() { _loading = true; _err = null; });
    try {
      final r = await ApiService.getDemoPrediction(_activePair);
      setState(() { _pred = r; _loading = false; });
    } catch (e) {
      setState(() {
        _err = 'Cannot reach the API.\n'
            'Make sure the Flask server is running:\n'
            '  python api_server.py';
        _loading = false;
      });
    }
  }

  Color _colour(String dir) => switch (dir) {
        'Up'   => const Color(0xFF4CAF50),
        'Down' => const Color(0xFFFF5252),
        _      => const Color(0xFFFFC107),
      };

  IconData _icon(String dir) => switch (dir) {
        'Up'   => Icons.trending_up,
        'Down' => Icons.trending_down,
        _      => Icons.trending_flat,
      };

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('NeuroFX'),
        backgroundColor: const Color(0xFF1A1A2E),
        actions: [
          IconButton(icon: const Icon(Icons.refresh), onPressed: _load),
        ],
      ),
      body: _loading
          ? const Center(child: CircularProgressIndicator())
          : _err != null
              ? _errorView()
              : _pred != null
                  ? _dashboard()
                  : const SizedBox.shrink(),
    );
  }

  // -- Error --
  Widget _errorView() => Center(
        child: Padding(
          padding: const EdgeInsets.all(32),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Icon(Icons.cloud_off, size: 56, color: Colors.grey),
              const SizedBox(height: 16),
              Text(_err!, textAlign: TextAlign.center,
                  style: const TextStyle(color: Colors.grey)),
              const SizedBox(height: 20),
              ElevatedButton.icon(
                  onPressed: _load,
                  icon: const Icon(Icons.refresh),
                  label: const Text('Retry')),
            ],
          ),
        ),
      );

  // -- Dashboard --
  Widget _dashboard() {
    final p = _pred!;
    return SingleChildScrollView(
      padding: const EdgeInsets.all(16),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        _pairChips(),
        const SizedBox(height: 14),
        _predictionCard(p),
        const SizedBox(height: 14),
        if (p.priceHistory != null && p.priceHistory!.isNotEmpty)
          _priceChart(p),
        const SizedBox(height: 14),
        _subModelCard(p),
        const SizedBox(height: 14),
        _probaCard(p),
      ]),
    );
  }

  // -- Pair selector chips --
  Widget _pairChips() => Wrap(
        spacing: 8,
        children: _pairs.map((pair) {
          final active = pair == _activePair;
          return ChoiceChip(
            label: Text(pair),
            selected: active,
            selectedColor: const Color(0xFF2196F3),
            labelStyle: TextStyle(
              color: active ? Colors.white : Colors.grey,
              fontWeight: active ? FontWeight.bold : FontWeight.normal,
            ),
            onSelected: (sel) {
              if (sel) { setState(() => _activePair = pair); _load(); }
            },
          );
        }).toList(),
      );

  // -- Main prediction card --
  Widget _predictionCard(PredictionResult p) {
    final c = _colour(p.prediction);
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(22),
        child: Column(children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text(p.pair,
                    style: const TextStyle(fontSize: 26, fontWeight: FontWeight.bold)),
                if (p.currentPrice != null)
                  Text(p.currentPrice!.toStringAsFixed(5),
                      style: TextStyle(fontSize: 18, color: Colors.grey[400])),
              ]),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 10),
                decoration: BoxDecoration(
                  color: c.withOpacity(.15),
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: c.withOpacity(.3)),
                ),
                child: Row(children: [
                  Icon(_icon(p.prediction), color: c, size: 30),
                  const SizedBox(width: 8),
                  Text(p.prediction,
                      style: TextStyle(
                          color: c, fontSize: 22, fontWeight: FontWeight.bold)),
                ]),
              ),
            ],
          ),
          const SizedBox(height: 18),
          // Confidence bar
          Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [
            const Text('Confidence', style: TextStyle(color: Colors.grey)),
            Text('${(p.confidence * 100).toStringAsFixed(1)}%',
                style: TextStyle(color: c, fontWeight: FontWeight.bold)),
          ]),
          const SizedBox(height: 6),
          ClipRRect(
            borderRadius: BorderRadius.circular(6),
            child: LinearProgressIndicator(
              value: p.confidence,
              backgroundColor: Colors.grey[800],
              valueColor: AlwaysStoppedAnimation(c),
              minHeight: 7,
            ),
          ),
          const SizedBox(height: 10),
          Text('As of ${p.timestamp}',
              style: TextStyle(color: Colors.grey[600], fontSize: 11)),
        ]),
      ),
    );
  }

  // -- Price chart --
  Widget _priceChart(PredictionResult p) {
    final closes = p.priceHistory!.map((pt) => pt.close).toList();
    final lo = closes.reduce((a, b) => a < b ? a : b);
    final hi = closes.reduce((a, b) => a > b ? a : b);
    final pad = (hi - lo) * .1;

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          const Text('Price History (30 days)',
              style: TextStyle(fontSize: 15, fontWeight: FontWeight.bold)),
          const SizedBox(height: 14),
          SizedBox(
            height: 190,
            child: LineChart(LineChartData(
              gridData: FlGridData(
                show: true, drawVerticalLine: false,
                getDrawingHorizontalLine: (_) =>
                    FlLine(color: Colors.grey.withOpacity(.1), strokeWidth: 1)),
              titlesData: FlTitlesData(
                leftTitles: AxisTitles(sideTitles: SideTitles(
                  showTitles: true, reservedSize: 56,
                  getTitlesWidget: (v, _) => Text(v.toStringAsFixed(4),
                      style: const TextStyle(fontSize: 9, color: Colors.grey)))),
                bottomTitles: AxisTitles(sideTitles: SideTitles(showTitles: false)),
                topTitles: AxisTitles(sideTitles: SideTitles(showTitles: false)),
                rightTitles: AxisTitles(sideTitles: SideTitles(showTitles: false)),
              ),
              borderData: FlBorderData(show: false),
              minY: lo - pad, maxY: hi + pad,
              lineBarsData: [
                LineChartBarData(
                  spots: List.generate(closes.length,
                      (i) => FlSpot(i.toDouble(), closes[i])),
                  isCurved: true,
                  color: const Color(0xFF2196F3),
                  barWidth: 2,
                  dotData: FlDotData(show: false),
                  belowBarData: BarAreaData(
                      show: true,
                      color: const Color(0xFF2196F3).withOpacity(.08)),
                ),
              ],
            )),
          ),
        ]),
      ),
    );
  }

  // -- Sub-model breakdown --
  Widget _subModelCard(PredictionResult p) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          const Text('Sub-Model Contributions',
              style: TextStyle(fontSize: 15, fontWeight: FontWeight.bold)),
          const SizedBox(height: 14),
          ...p.subModelOutputs.entries.map((e) {
            final label = e.key[0].toUpperCase() + e.key.substring(1);
            final top = e.value.entries.reduce((a, b) => a.value > b.value ? a : b);
            return Padding(
              padding: const EdgeInsets.only(bottom: 11),
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Text(label, style: const TextStyle(fontWeight: FontWeight.w500)),
                    Container(
                      padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                      decoration: BoxDecoration(
                        color: _colour(top.key).withOpacity(.15),
                        borderRadius: BorderRadius.circular(4)),
                      child: Text(
                          '${top.key} (${(top.value * 100).toStringAsFixed(1)}%)',
                          style: TextStyle(color: _colour(top.key), fontSize: 11)),
                    ),
                  ],
                ),
                const SizedBox(height: 5),
                Row(children: e.value.entries.map((kv) {
                  return Expanded(
                    flex: (kv.value * 100).round().clamp(1, 100),
                    child: Container(
                      height: 5,
                      margin: const EdgeInsets.only(right: 2),
                      decoration: BoxDecoration(
                        color: _colour(kv.key),
                        borderRadius: BorderRadius.circular(3)),
                    ),
                  );
                }).toList()),
              ]),
            );
          }),
        ]),
      ),
    );
  }

  // -- Probability bars --
  Widget _probaCard(PredictionResult p) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          const Text('Ensemble Probabilities',
              style: TextStyle(fontSize: 15, fontWeight: FontWeight.bold)),
          const SizedBox(height: 14),
          SizedBox(
            height: 170,
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceEvenly,
              crossAxisAlignment: CrossAxisAlignment.end,
              children: p.probabilities.entries.map((e) {
                final c = _colour(e.key);
                return Column(mainAxisAlignment: MainAxisAlignment.end, children: [
                  Text('${(e.value * 100).toStringAsFixed(1)}%',
                      style: TextStyle(color: c, fontWeight: FontWeight.bold)),
                  const SizedBox(height: 4),
                  Container(
                    width: 55, height: e.value * 140,
                    decoration: BoxDecoration(
                        color: c.withOpacity(.7),
                        borderRadius: const BorderRadius.vertical(
                            top: Radius.circular(7))),
                  ),
                  const SizedBox(height: 6),
                  Text(e.key, style: const TextStyle(color: Colors.grey)),
                ]);
              }).toList(),
            ),
          ),
        ]),
      ),
    );
  }
}
