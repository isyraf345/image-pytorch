import 'package:flutter_test/flutter_test.dart';
import 'package:portrait2pixel_app/main.dart';

void main() {
  testWidgets('ConverterHomePage renders title and convert button', (WidgetTester tester) async {
    await tester.pumpWidget(const Portrait2PixelApp());
    expect(find.text('Portrait → 16-bit Pixel Art'), findsOneWidget);
    expect(find.text('Convert to 16-bit Pixel Art'), findsOneWidget);
  });
}
