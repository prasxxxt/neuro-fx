import 'package:flutter/material.dart';
import '../services/api_service.dart';

class MetricsScreen extends StatefulWidget {
  const MetricsScreen({super.key});
  @override
  State<MetricsScreen> createState() => _MetricsScreenState();
}

class _MetricsScreenState extends State<MetricsScreen> {
  Map<String, dynamic>? _metrics;
  bool _loading = true;

  @override
  void initState() {
    super.initState();
    _fetch();
  }

  Future<void> _fetch() async {
    try {
      final m = await ApiService.getMetrics();
      setState(() { _metrics = m; _loading = false; });
    } catch (_) {
      setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
          title: const Text('Evaluation Metrics'),
          backgroundColor: const Color(0xFF1A1A2E)),
      body: _loading
          ? const Center(child: CircularProgressIndicator())
          : _metrics == null
              ? const Center(child: Text('No metrics available.\nTrain models first.',
                  textAlign: TextAlign.center))
              : SingleChildScrollView(
                  padding: const EdgeInsets.all(16),
                  child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    _classificationTable(),
                    const SizedBox(height: 14),
                    _financialCard(),
                    const SizedBox(height: 14),
                    _comparisonBars(),
                  ]),
                ),
    );
  }

  // -- Classification table --
  Widget _classificationTable() {
    final names = [
      'Time Series', 'Fundamental', 'Sentiment',
      'Ensemble (NeuroFX)', 'Random Forest (Baseline)', 'Single MLP (Baseline)',
    ];

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          const Text('Classification Metrics',
              style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
          const SizedBox(height: 12),
          SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: DataTable(
              headingRowColor: WidgetStateProperty.all(const Color(0xFF2A2A3E)),
              columns: const [
                DataColumn(label: Text('Model')),
                DataColumn(label: Text('Acc')),
                DataColumn(label: Text('F1')),
                DataColumn(label: Text('Prec')),
                DataColumn(label: Text('Recall')),
              ],
              rows: names.map((n) {
                final m = _metrics![n];
                final ens = n.contains('Ensemble') || n.contains('NeuroFX');
                if (m == null) {
                  return DataRow(cells: [
                    DataCell(Text(n)),
                    ...List.generate(4, (_) => const DataCell(Text('-'))),
                  ]);
                }
                return DataRow(
                  color: ens
                      ? WidgetStateProperty.all(
                          const Color(0xFF2196F3).withOpacity(.08))
                      : null,
                  cells: [
                    DataCell(Text(n, style: TextStyle(
                        fontWeight: ens ? FontWeight.bold : FontWeight.normal))),
                    DataCell(_coloured(m['accuracy'])),
                    DataCell(_coloured(m['f1_score'])),
                    DataCell(_coloured(m['precision'])),
                    DataCell(_coloured(m['recall'])),
                  ],
                );
              }).toList(),
            ),
          ),
        ]),
      ),
    );
  }

  Widget _coloured(dynamic v) {
    if (v == null) return const Text('-');
    final d = (v as num).toDouble();
    final c = d >= .55
        ? const Color(0xFF4CAF50)
        : d >= .40
            ? const Color(0xFFFFC107)
            : const Color(0xFFFF5252);
    return Text('${(d * 100).toStringAsFixed(1)}%',
        style: TextStyle(color: c, fontWeight: FontWeight.w500));
  }

  // -- Financial metrics --
  Widget _financialCard() {
    final fin = _metrics!['financial'];
    if (fin == null) return const SizedBox.shrink();

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          const Text('Financial Backtesting',
              style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
          const SizedBox(height: 4),
          Text('Strategy: Long on Up, Short on Down, Flat on Neutral',
              style: TextStyle(color: Colors.grey[500], fontSize: 11)),
          const SizedBox(height: 14),
          GridView.count(
            crossAxisCount: 2,
            shrinkWrap: true,
            childAspectRatio: 2.5,
            physics: const NeverScrollableScrollPhysics(),
            mainAxisSpacing: 7, crossAxisSpacing: 7,
            children: [
              _tile('Cum. Return',
                  '${((fin['cumulative_return'] as num) * 100).toStringAsFixed(2)}%',
                  (fin['cumulative_return'] as num) >= 0),
              _tile('Sharpe',
                  (fin['sharpe_ratio'] as num).toStringAsFixed(3),
                  (fin['sharpe_ratio'] as num) >= 0),
              _tile('Max Drawdown',
                  '${((fin['max_drawdown'] as num) * 100).toStringAsFixed(2)}%',
                  false),
              _tile('Win Rate',
                  '${((fin['win_rate'] as num) * 100).toStringAsFixed(1)}%',
                  (fin['win_rate'] as num) >= .5),
              _tile('Profit Factor',
                  (fin['profit_factor'] as num).toStringAsFixed(3),
                  (fin['profit_factor'] as num) >= 1),
              _tile('Ann. Return',
                  '${((fin['annualized_return'] as num) * 100).toStringAsFixed(2)}%',
                  (fin['annualized_return'] as num) >= 0),
            ],
          ),
        ]),
      ),
    );
  }

  Widget _tile(String label, String value, bool positive) {
    return Container(
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
          color: const Color(0xFF2A2A3E),
          borderRadius: BorderRadius.circular(8)),
      child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Text(label, style: TextStyle(color: Colors.grey[500], fontSize: 10)),
            const SizedBox(height: 3),
            Text(value,
                style: TextStyle(
                    fontSize: 15, fontWeight: FontWeight.bold,
                    color: positive
                        ? const Color(0xFF4CAF50)
                        : const Color(0xFFFF5252))),
          ]),
    );
  }

  // -- Model comparison bars --
  Widget _comparisonBars() {
    final names = [
      'Time Series', 'Fundamental', 'Sentiment',
      'Ensemble (NeuroFX)', 'Random Forest (Baseline)', 'Single MLP (Baseline)',
    ];
    const colours = [
      Color(0xFF2196F3), Color(0xFFFF9800), Color(0xFF00BCD4),
      Color(0xFF9C27B0), Color(0xFF9E9E9E), Color(0xFF9E9E9E),
    ];

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          const Text('Accuracy Comparison',
              style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
          const SizedBox(height: 14),
          ...List.generate(names.length, (i) {
            final m = _metrics![names[i]];
            final acc = m != null ? (m['accuracy'] as num).toDouble() : 0.0;
            return Padding(
              padding: const EdgeInsets.only(bottom: 10),
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [
                  Text(names[i], style: const TextStyle(fontSize: 12)),
                  Text('${(acc * 100).toStringAsFixed(1)}%',
                      style: TextStyle(
                          color: colours[i], fontWeight: FontWeight.bold)),
                ]),
                const SizedBox(height: 3),
                ClipRRect(
                  borderRadius: BorderRadius.circular(3),
                  child: LinearProgressIndicator(
                    value: acc,
                    backgroundColor: Colors.grey[800],
                    valueColor: AlwaysStoppedAnimation(colours[i]),
                    minHeight: 7),
                ),
              ]),
            );
          }),
        ]),
      ),
    );
  }
}
