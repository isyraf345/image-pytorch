import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import 'api_client.dart';

void main() {
  runApp(const Portrait2PixelApp());
}

class Portrait2PixelApp extends StatelessWidget {
  const Portrait2PixelApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Portrait → 16-bit Pixel Art',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        brightness: Brightness.dark,
        scaffoldBackgroundColor: const Color(0xFF0F1117),
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF6C8CFF),
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
      ),
      home: const ConverterHomePage(),
    );
  }
}

class ConverterHomePage extends StatefulWidget {
  const ConverterHomePage({super.key});

  @override
  State<ConverterHomePage> createState() => _ConverterHomePageState();
}

class _ConverterHomePageState extends State<ConverterHomePage> {
  // Defaults to your live Hugging Face Spaces HTTPS backend (works anywhere on 4G/5G).
  final TextEditingController _serverUrlController =
      TextEditingController(text: 'https://hafizisyraf-gambar-diy.hf.space/gradio_api/v1');
  final ImagePicker _picker = ImagePicker();

  String _healthText = 'Not connected';
  bool _isConnected = false;

  Uint8List? _selectedBytes;
  String _selectedFilename = 'portrait.jpg';

  String _mode = 'classical';
  int _gridSize = 64;
  int _numColors = 16;
  double _ditherStrength = 4.0;

  static const Map<String, Map<String, num>> _modePresets = {
    'classical': {'grid': 64, 'colors': 16, 'dither': 4.0},
    'hybrid': {'grid': 64, 'colors': 16, 'dither': 0.0},
    'cut': {'grid': 128, 'colors': 16, 'dither': 0.0},
  };

  bool get _usesQuantControls => _mode != 'cut';

  void _onModeChanged(String nextMode) {
    final preset = _modePresets[nextMode] ?? _modePresets['classical']!;
    setState(() {
      _mode = nextMode;
      _gridSize = preset['grid']!.toInt();
      _numColors = preset['colors']!.toInt();
      _ditherStrength = preset['dither']!.toDouble();
    });
  }

  bool _isConverting = false;
  String? _statusMessage;
  ConvertResponse? _result;
  String? _submittedRating;

  @override
  void initState() {
    super.initState();
    _checkHealth();
  }

  @override
  void dispose() {
    _serverUrlController.dispose();
    super.dispose();
  }

  PixelArtApiClient get _client => PixelArtApiClient(_serverUrlController.text);

  Future<void> _checkHealth() async {
    setState(() {
      _healthText = 'Checking...';
      _isConnected = false;
    });
    try {
      final h = await _client.checkHealth();
      final ver = h.defaultNeuralVersion ?? 'classical-only';
      setState(() {
        _isConnected = true;
        _healthText = 'Connected · $ver (${h.device})';
      });
    } catch (e) {
      setState(() {
        _isConnected = false;
        _healthText = 'Offline — check laptop IP & FastAPI';
      });
    }
  }

  Future<void> _pickImage(ImageSource source) async {
    try {
      final XFile? file = await _picker.pickImage(
        source: source,
        maxWidth: 1024,
        maxHeight: 1024,
        imageQuality: 92,
      );
      if (file == null) return;
      final bytes = await file.readAsBytes();
      setState(() {
        _selectedBytes = bytes;
        _selectedFilename = file.name;
        _result = null;
        _submittedRating = null;
        _statusMessage = 'Selected ${file.name}';
      });
    } catch (e) {
      setState(() {
        _statusMessage = 'Picker error: $e';
      });
    }
  }

  Future<void> _convert() async {
    if (_selectedBytes == null) return;
    setState(() {
      _isConverting = true;
      _submittedRating = null;
      _statusMessage = 'Running $_mode model...';
    });

    try {
      final res = await _client.convertPortrait(
        imageBytes: _selectedBytes!,
        filename: _selectedFilename,
        mode: _mode,
        gridSize: _gridSize,
        numColors: _numColors,
        ditherStrength: _ditherStrength,
      );
      setState(() {
        _result = res;
        _statusMessage = 'Done in ${res.metrics['runtime_ms']} ms';
      });
    } catch (e) {
      setState(() {
        _statusMessage = 'Error: $e';
      });
    } finally {
      setState(() {
        _isConverting = false;
      });
    }
  }

  Future<void> _sendFeedback(String rating) async {
    final res = _result;
    if (res == null) return;
    try {
      await _client.sendFeedback(jobId: res.jobId, rating: rating);
      setState(() {
        _submittedRating = rating;
        _statusMessage =
            'Feedback saved (${rating == 'up' ? '👍' : '👎'}) for job ${res.jobId}';
      });
    } catch (e) {
      setState(() {
        _statusMessage = 'Feedback error: $e';
      });
    }
  }

  Color _parseHexColor(String hex) {
    final clean = hex.replaceFirst('#', '');
    return Color(int.parse('FF$clean', radix: 16));
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        backgroundColor: const Color(0xFF171A23),
        title: const Text('Portrait → 16-bit Pixel Art'),
      ),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // 1. Server URL Card
              _buildCard(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        Icon(
                          Icons.circle,
                          size: 10,
                          color: _isConnected ? Colors.greenAccent : Colors.orangeAccent,
                        ),
                        const SizedBox(width: 8),
                        Expanded(
                          child: Text(
                            _healthText,
                            style: const TextStyle(fontSize: 13, color: Colors.white70),
                          ),
                        ),
                        TextButton(
                          onPressed: _checkHealth,
                          child: const Text('Test'),
                        ),
                      ],
                    ),
                    const SizedBox(height: 8),
                    TextField(
                      controller: _serverUrlController,
                      decoration: const InputDecoration(
                        labelText: 'FastAPI Server URL (Wi-Fi IP)',
                        hintText: 'http://192.168.1.15:8000',
                        border: OutlineInputBorder(),
                        isDense: true,
                      ),
                      onSubmitted: (_) => _checkHealth(),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 14),

              // 2. Photo Picker + Controls Card
              _buildCard(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Row(
                      children: [
                        Expanded(
                          child: OutlinedButton.icon(
                            onPressed: () => _pickImage(ImageSource.gallery),
                            icon: const Icon(Icons.photo_library_outlined),
                            label: const Text('Gallery'),
                          ),
                        ),
                        const SizedBox(width: 10),
                        Expanded(
                          child: OutlinedButton.icon(
                            onPressed: () => _pickImage(ImageSource.camera),
                            icon: const Icon(Icons.camera_alt_outlined),
                            label: const Text('Camera'),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 14),
                    DropdownButtonFormField<String>(
                      initialValue: _mode,
                      decoration: const InputDecoration(
                        labelText: 'ML Mode',
                        border: OutlineInputBorder(),
                        isDense: true,
                      ),
                      items: const [
                        DropdownMenuItem(
                          value: 'classical',
                          child: Text('Classical ML (CIELAB K-Means++)'),
                        ),
                        DropdownMenuItem(
                          value: 'hybrid',
                          child: Text('Hybrid (PyTorch CUT + K-Means)'),
                        ),
                        DropdownMenuItem(
                          value: 'cut',
                          child: Text('PyTorch CUT (Raw Neural)'),
                        ),
                      ],
                      onChanged: (v) => _onModeChanged(v ?? 'classical'),
                    ),
                    const SizedBox(height: 12),
                    Opacity(
                      opacity: _usesQuantControls ? 1.0 : 0.4,
                      child: IgnorePointer(
                        ignoring: !_usesQuantControls,
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            DropdownButtonFormField<int>(
                              key: ValueKey('grid_$_gridSize'),
                              initialValue: _gridSize,
                              decoration: const InputDecoration(
                                labelText: 'Pixel Grid Size',
                                border: OutlineInputBorder(),
                                isDense: true,
                              ),
                              items: const [
                                DropdownMenuItem(value: 32, child: Text('32 × 32 (Chunky Retro)')),
                                DropdownMenuItem(value: 64, child: Text('64 × 64 (Classic 16-bit)')),
                                DropdownMenuItem(value: 96, child: Text('96 × 96 (Detailed)')),
                                DropdownMenuItem(value: 128, child: Text('128 × 128 (Hi-Res)')),
                              ],
                              onChanged: (v) => setState(() => _gridSize = v ?? 64),
                            ),
                            const SizedBox(height: 12),
                            Text(
                              'Palette Colors: $_numColors',
                              style: const TextStyle(fontSize: 13, color: Colors.white70),
                            ),
                            Slider(
                              value: _numColors.toDouble(),
                              min: 8,
                              max: 32,
                              divisions: 12,
                              label: '$_numColors',
                              onChanged: (v) => setState(() => _numColors = v.round()),
                            ),
                            Text(
                              'Bayer Dither: ${_ditherStrength.toStringAsFixed(1)}',
                              style: const TextStyle(fontSize: 13, color: Colors.white70),
                            ),
                            Slider(
                              value: _ditherStrength,
                              min: 0,
                              max: 12,
                              divisions: 12,
                              label: _ditherStrength.toStringAsFixed(1),
                              onChanged: (v) => setState(() => _ditherStrength = v),
                            ),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(height: 8),
                    FilledButton(
                      onPressed: (_selectedBytes == null || _isConverting) ? null : _convert,
                      child: Padding(
                        padding: const EdgeInsets.symmetric(vertical: 12),
                        child: _isConverting
                            ? const SizedBox(
                                height: 18,
                                width: 18,
                                child: CircularProgressIndicator(strokeWidth: 2),
                              )
                            : const Text('Convert to 16-bit Pixel Art'),
                      ),
                    ),
                    if (_statusMessage != null) ...[
                      const SizedBox(height: 10),
                      Text(
                        _statusMessage!,
                        style: const TextStyle(fontSize: 12.5, color: Colors.white60),
                      ),
                    ],
                  ],
                ),
              ),

              // 3. Preview & Telemetry Feedback Card
              if (_selectedBytes != null) ...[
                const SizedBox(height: 14),
                _buildCard(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Row(
                        children: [
                          Expanded(
                            child: _buildImageBox(
                              title: 'Original',
                              bytes: _selectedBytes!,
                              pixelated: false,
                            ),
                          ),
                          const SizedBox(width: 12),
                          Expanded(
                            child: _result != null
                                ? _buildImageBox(
                                    title: '${_result!.mode.toUpperCase()} (${_result!.modelVersion})',
                                    bytes: _result!.upscaledPngBytes,
                                    pixelated: true,
                                  )
                                : Container(
                                    height: 170,
                                    alignment: Alignment.center,
                                    decoration: BoxDecoration(
                                      color: const Color(0xFF10131A),
                                      borderRadius: BorderRadius.circular(10),
                                      border: Border.all(color: const Color(0xFF262B38)),
                                    ),
                                    child: const Text(
                                      'Tap Convert',
                                      style: TextStyle(color: Colors.white54),
                                    ),
                                  ),
                          ),
                        ],
                      ),
                      if (_result != null) ...[
                        if (_result!.paletteHex.isNotEmpty) ...[
                          const SizedBox(height: 12),
                          ClipRRect(
                            borderRadius: BorderRadius.circular(6),
                            child: SizedBox(
                              height: 20,
                              child: Row(
                                children: _result!.paletteHex
                                    .map(
                                      (hex) => Expanded(
                                        child: Container(color: _parseHexColor(hex)),
                                      ),
                                    )
                                    .toList(),
                              ),
                            ),
                          ),
                        ],
                        const SizedBox(height: 12),
                        Text(
                          'Job ${_result!.jobId} · ${_result!.metrics['runtime_ms']} ms · SSIM ${_result!.metrics['ssim']}',
                          style: const TextStyle(fontSize: 12.5, color: Colors.white70),
                        ),
                        const SizedBox(height: 10),
                        Row(
                          children: [
                            Expanded(
                              child: OutlinedButton.icon(
                                onPressed: () => _sendFeedback('up'),
                                style: OutlinedButton.styleFrom(
                                  foregroundColor: _submittedRating == 'up'
                                      ? Colors.greenAccent
                                      : Colors.white,
                                ),
                                icon: const Icon(Icons.thumb_up_alt_outlined, size: 18),
                                label: const Text('Good'),
                              ),
                            ),
                            const SizedBox(width: 10),
                            Expanded(
                              child: OutlinedButton.icon(
                                onPressed: () => _sendFeedback('down'),
                                style: OutlinedButton.styleFrom(
                                  foregroundColor: _submittedRating == 'down'
                                      ? Colors.redAccent
                                      : Colors.white,
                                ),
                                icon: const Icon(Icons.thumb_down_alt_outlined, size: 18),
                                label: const Text('Needs Work'),
                              ),
                            ),
                          ],
                        ),
                      ],
                    ],
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildCard({required Widget child}) {
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: const Color(0xFF171A23),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: const Color(0xFF262B38)),
      ),
      child: child,
    );
  }

  Widget _buildImageBox({
    required String title,
    required Uint8List bytes,
    required bool pixelated,
  }) {
    return Column(
      children: [
        Text(
          title,
          style: const TextStyle(fontSize: 12, color: Colors.white70),
          overflow: TextOverflow.ellipsis,
        ),
        const SizedBox(height: 6),
        ClipRRect(
          borderRadius: BorderRadius.circular(10),
          child: AspectRatio(
            aspectRatio: 1,
            child: Image.memory(
              bytes,
              fit: BoxFit.cover,
              filterQuality: pixelated ? FilterQuality.none : FilterQuality.medium,
            ),
          ),
        ),
      ],
    );
  }
}
