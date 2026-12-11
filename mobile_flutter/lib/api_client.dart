import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;

class HealthResponse {
  final String status;
  final String device;
  final String? defaultNeuralVersion;
  final List<String> availableModes;

  HealthResponse({
    required this.status,
    required this.device,
    required this.defaultNeuralVersion,
    required this.availableModes,
  });

  factory HealthResponse.fromJson(Map<String, dynamic> json) {
    return HealthResponse(
      status: (json['status'] ?? 'unknown').toString(),
      device: (json['device'] ?? 'cpu').toString(),
      defaultNeuralVersion: json['default_neural_version']?.toString(),
      availableModes: List<String>.from(json['available_modes'] ?? const ['classical']),
    );
  }
}

class ConvertResponse {
  final String jobId;
  final String mode;
  final String modelVersion;
  final Uint8List upscaledPngBytes;
  final Uint8List nativePngBytes;
  final List<String> paletteHex;
  final Map<String, dynamic> metrics;

  ConvertResponse({
    required this.jobId,
    required this.mode,
    required this.modelVersion,
    required this.upscaledPngBytes,
    required this.nativePngBytes,
    required this.paletteHex,
    required this.metrics,
  });

  static Uint8List _decodeDataUrl(String dataUrl) {
    final comma = dataUrl.indexOf(',');
    final b64 = comma >= 0 ? dataUrl.substring(comma + 1) : dataUrl;
    return base64Decode(b64);
  }

  factory ConvertResponse.fromJson(Map<String, dynamic> json) {
    return ConvertResponse(
      jobId: json['job_id'].toString(),
      mode: json['mode'].toString(),
      modelVersion: json['model_version'].toString(),
      upscaledPngBytes: _decodeDataUrl(json['image_base64'].toString()),
      nativePngBytes: _decodeDataUrl(json['native_base64'].toString()),
      paletteHex: List<String>.from(json['palette_hex'] ?? const []),
      metrics: Map<String, dynamic>.from(json['metrics'] ?? const {}),
    );
  }
}

class PixelArtApiClient {
  final String baseUrl;

  PixelArtApiClient(String rawBaseUrl)
      : baseUrl = rawBaseUrl.trim().replaceAll(RegExp(r'/+$'), '');

  Future<HealthResponse> checkHealth() async {
    final uri = Uri.parse('$baseUrl/health');
    final resp = await http.get(uri).timeout(const Duration(seconds: 6));
    if (resp.statusCode != 200) {
      throw Exception('Health check failed (${resp.statusCode})');
    }
    return HealthResponse.fromJson(jsonDecode(resp.body) as Map<String, dynamic>);
  }

  Future<ConvertResponse> convertPortrait({
    required Uint8List imageBytes,
    required String filename,
    required String mode,
    required int gridSize,
    required int numColors,
    required double ditherStrength,
  }) async {
    final uri = Uri.parse('$baseUrl/convert');
    final request = http.MultipartRequest('POST', uri)
      ..fields['mode'] = mode
      ..fields['grid_size'] = gridSize.toString()
      ..fields['num_colors'] = numColors.toString()
      ..fields['dither_strength'] = ditherStrength.toStringAsFixed(1)
      ..files.add(
        http.MultipartFile.fromBytes('file', imageBytes, filename: filename),
      );

    final streamed = await request.send().timeout(const Duration(seconds: 30));
    final body = await streamed.stream.bytesToString();
    final decoded = jsonDecode(body) as Map<String, dynamic>;

    if (streamed.statusCode != 200) {
      throw Exception(decoded['detail'] ?? 'Conversion failed (${streamed.statusCode})');
    }
    return ConvertResponse.fromJson(decoded);
  }

  Future<void> sendFeedback({
    required String jobId,
    required String rating,
  }) async {
    final uri = Uri.parse('$baseUrl/feedback');
    final resp = await http
        .post(
          uri,
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({'job_id': jobId, 'rating': rating}),
        )
        .timeout(const Duration(seconds: 6));
    if (resp.statusCode != 200) {
      throw Exception('Feedback failed (${resp.statusCode})');
    }
  }
}
