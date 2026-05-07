import 'package:flutter/material.dart';
import '../services/api_service.dart';

class ModelsScreen extends StatefulWidget {
  const ModelsScreen({super.key});
  @override
  State<ModelsScreen> createState() => _ModelsScreenState();
}

class _ModelsScreenState extends State<ModelsScreen> {
  Map<String, dynamic>? _info;
  Map<String, double>? _importance;
  bool _loading = true;

  @override
  void initState() {
    super.initState();
    _fetch();
  }

  Future<void> _fetch() async {
    try {
      final info = await ApiService.getModelInfo();
      final imp  = await ApiService.getFeatureImportance();
      setState(() { _info = info; _importance = imp; _loading = false; });
    } catch (_) {
      setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Model Architecture'),
        backgroundColor: const Color(0xFF1A1A2E)),
      body: _loading
          ? const Center(child: CircularProgressIndicator())
          : SingleChildScrollView(
              padding: const EdgeInsets.all(16),
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                _overview(),
                const SizedBox(height: 14),
                if (_info != null)
                  ...(_info!['models'] as List).map((m) => Padding(
                      padding: const EdgeInsets.only(bottom: 10),
                      child: _modelCard(m))),
                if (_importance != null) ...[
                  const SizedBox(height: 14),
                  _importanceCard(),
                ],
              ]),
            ),
    );
  }

  Widget _overview() {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(18),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          const Text('NeuroFX Architecture',
              style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
          const SizedBox(height: 10),
          Text(
            'Three specialised sub-models each analyse a different data '
            'modality.  Their probability outputs feed into an ensemble '
            'meta-learner that produces the final directional forecast.',
            style: TextStyle(color: Colors.grey[400], height: 1.5)),
          const SizedBox(height: 14),
          _flowRow('Technical\n(OHLC + Indicators)', const Color(0xFF2196F3)),
          const SizedBox(height: 6),
          _flowRow('Fundamental\n(Macro Data)', const Color(0xFFFF9800)),
          const SizedBox(height: 6),
          _flowRow('Sentiment\n(COT + Retail)', const Color(0xFF00BCD4)),
        ]),
      ),
    );
  }

  Widget _flowRow(String label, Color c) {
    return Row(children: [
      Expanded(
        child: Container(
          padding: const EdgeInsets.symmetric(vertical: 10, horizontal: 8),
          decoration: BoxDecoration(
            color: c.withOpacity(.1),
            borderRadius: BorderRadius.circular(8),
            border: Border.all(color: c.withOpacity(.3))),
          child: Text(label, textAlign: TextAlign.center,
              style: TextStyle(fontSize: 11, color: c, fontWeight: FontWeight.w500)),
        ),
      ),
      const Padding(
        padding: EdgeInsets.symmetric(horizontal: 6),
        child: Icon(Icons.arrow_forward, color: Colors.grey, size: 18)),
      Expanded(
        child: Container(
          padding: const EdgeInsets.symmetric(vertical: 10),
          decoration: BoxDecoration(
            color: const Color(0xFF9C27B0).withOpacity(.1),
            borderRadius: BorderRadius.circular(8),
            border: Border.all(color: const Color(0xFF9C27B0).withOpacity(.3))),
          child: const Text('Ensemble\nMeta-Learner', textAlign: TextAlign.center,
              style: TextStyle(fontSize: 11, color: Color(0xFF9C27B0),
                  fontWeight: FontWeight.w500)),
        ),
      ),
      const Padding(
        padding: EdgeInsets.symmetric(horizontal: 6),
        child: Icon(Icons.arrow_forward, color: Colors.grey, size: 18)),
      Expanded(
        child: Container(
          padding: const EdgeInsets.symmetric(vertical: 10),
          decoration: BoxDecoration(
            color: const Color(0xFF4CAF50).withOpacity(.1),
            borderRadius: BorderRadius.circular(8),
            border: Border.all(color: const Color(0xFF4CAF50).withOpacity(.3))),
          child: const Text('Up / Neutral\n/ Down', textAlign: TextAlign.center,
              style: TextStyle(fontSize: 11, color: Color(0xFF4CAF50),
                  fontWeight: FontWeight.w500)),
        ),
      ),
    ]);
  }

  Widget _modelCard(Map<String, dynamic> m) {
    const palette = {
      'Time Series':   Color(0xFF2196F3),
      'Fundamental':   Color(0xFFFF9800),
      'Sentiment':     Color(0xFF00BCD4),
      'Ensemble':      Color(0xFF9C27B0),
    };
    final c = palette[m['name']] ?? Colors.grey;

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Row(children: [
            Container(width: 4, height: 22,
                decoration: BoxDecoration(color: c, borderRadius: BorderRadius.circular(2))),
            const SizedBox(width: 10),
            Text(m['name'], style: const TextStyle(fontSize: 15, fontWeight: FontWeight.bold)),
          ]),
          const SizedBox(height: 6),
          _row('Type', m['type']),
          _row('Role', m['description']),
        ]),
      ),
    );
  }

  Widget _row(String label, String value) => Padding(
        padding: const EdgeInsets.only(top: 4),
        child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          SizedBox(width: 60, child: Text(label,
              style: TextStyle(color: Colors.grey[500], fontSize: 11))),
          Expanded(child: Text(value,
              style: TextStyle(color: Colors.grey[300], fontSize: 11))),
        ]),
      );

  Widget _importanceCard() {
    final sorted = _importance!.entries.toList()
      ..sort((a, b) => b.value.compareTo(a.value));
    final top10 = sorted.take(10).toList();
    final peak  = top10.first.value;

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          const Text('Feature Importance (Fundamental Model)',
              style: TextStyle(fontSize: 15, fontWeight: FontWeight.bold)),
          const SizedBox(height: 4),
          Text('Top features driving macro predictions',
              style: TextStyle(color: Colors.grey[500], fontSize: 11)),
          const SizedBox(height: 14),
          ...top10.map((e) => Padding(
                padding: const EdgeInsets.only(bottom: 7),
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [
                    Text(e.key.replaceAll('_', ' '), style: const TextStyle(fontSize: 11)),
                    Text('${(e.value * 100).toStringAsFixed(1)}%',
                        style: TextStyle(fontSize: 11, color: Colors.grey[400])),
                  ]),
                  const SizedBox(height: 3),
                  ClipRRect(
                    borderRadius: BorderRadius.circular(3),
                    child: LinearProgressIndicator(
                      value: e.value / peak,
                      backgroundColor: Colors.grey[800],
                      valueColor:
                          const AlwaysStoppedAnimation(Color(0xFFFF9800)),
                      minHeight: 5),
                  ),
                ]),
              )),
        ]),
      ),
    );
  }
}
