import 'dart:io';
import 'dart:typed_data';
import 'dart:ui'as ui;
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:flutter/services.dart';
import 'package:permission_handler/permission_handler.dart';
import 'dart:convert';

void main() {
  runApp(MaterialApp(
   debugShowCheckedModeBanner: false,
   theme: ThemeData(
    primarySwatch: Colors.green,
    scaffoldBackgroundColor: Colors.green.shade50,
    appBarTheme: AppBarTheme(
      backgroundColor: Colors.green.shade600,
      titleTextStyle: TextStyle(color: Colors.white, fontSize: 20),
      iconTheme: IconThemeData(color: Colors.white),
    ),
   ),
   home: DiseasePredictor(),
  ));
}

class DiseasePredictor extends StatefulWidget {
  @override
  _DiseasePredictorState createState() => _DiseasePredictorState();
}

class _DiseasePredictorState extends State<DiseasePredictor> {
  late Interpreter _interpreter;
  File? _image;
  String _prediction = "No prediction yet";
  String _remedy = "";
  bool _isLoadingRemedy = false;
  List<String> _labels = [];
  List<Map<String, String>> _history =[];

  final int inputSize = 224;
  
  bool _isModelLoaded = false;
  bool _areLabelsLoaded= false;

  @override
  void initState() {
    super.initState();
    _loadResources();
  }

Future<void> _fetchRemedy(String diseaseName) async {
  setState(() {
    _isLoadingRemedy = true;
    _remedy = "";
  });

  try {
    final url = Uri.parse('http://10.0.2.2:5001/precaution');
    final client = HttpClient();

    // Create POST request
    final request = await client.postUrl(url);
    request.headers.set('Content-Type', 'application/json');
    request.write(json.encode({'disease': diseaseName}));

    // Send request and get response
    final response = await request.close();

    if (response.statusCode == 200) {
      final responseBody = await response.transform(utf8.decoder).join();
      final data = json.decode(responseBody);
      print("Remedy from server: ${data['Precaution']}");
      setState(() {
        _remedy = data['Precaution'] ?? "No remedy found.";
      });
    } else {
      print("Failed to fetch remedy. Status code: ${response.statusCode}");
      setState(() {
        _remedy = "Error: Remedy not found.";
      });
    }

    client.close();
  } catch (e) {
    print("Error fetching remedy: $e");
    setState(() {
      _remedy = "Exception occurred.";
    });
  } finally {
    setState(() {
      _isLoadingRemedy = false;
      if (_prediction != "No prediction yet") {
        _history.insert(0, {"prediction": _prediction, "remedy": _remedy});
      }
    });
  }
}

  
  Future<void> _loadResources() async {
    await _loadModel();
    await _loadLabels();
    print(" Model and labels loaded, ready to pick image.");
  }

  Future<void> _loadModel() async {
    try{
    _interpreter = await Interpreter.fromAsset('assets/best1_model.tflite');
    _isModelLoaded = true;
    print("Model Loaded");

     // Step 1: Check input shape
    var inputShape = _interpreter.getInputTensor(0).shape;
    print('Expected input shape: $inputShape');
  } catch (e){
    print("failed to load model: $e");
  }
  }

  Future<void> _loadLabels() async {
    try{
    final raw = await rootBundle.loadString('assets/labels.txt');
    _labels = raw.split('\n').map((e) => e.trim()).where((e) => e.isNotEmpty).toList();

    _areLabelsLoaded = true;
    print("Loaded ${_labels.length} labels:");
    for (var label in _labels){
      print("$label");
    }
  }  catch (e){
        print(" Failed to load labels: $e");
  }
  }

  Future<void> _pickImage() async {
    if (!_isModelLoaded || !_areLabelsLoaded) {
      print("Model or labels not loaded yet.");
      return;
    }

    final source = await showDialog<ImageSource>(
    context: context,
    builder: (context) => AlertDialog(
      title: Text("Select Image Source"),
      actions: [
        TextButton(
          child: Text("Camera"),
          onPressed: () => Navigator.pop(context, ImageSource.camera),
        ),
        TextButton(
          child: Text("Gallery"),
          onPressed: () => Navigator.pop(context, ImageSource.gallery),
        ),
      ],
    ),
  );

  if (source == null) return;

    final pickedFile = await ImagePicker().pickImage(source: source);
    if (pickedFile == null) return;

    setState(() {
      _image = File(pickedFile.path); //pickedFile bata pick vayesi yesma save hunxa
    });

    print(" Image picked: ${pickedFile.path}");
    await _runModelOnImage(_image!);
    print(" Finished running model on image.");

  
  }
  Future<bool> _requestCameraPermission() async {
  var status = await Permission.camera.status;
  if (!status.isGranted) {
    status = await Permission.camera.request();
  }
  return status.isGranted;
}
  Future<void> _runModelOnImage(File imageFile) async {
    //
    final imageBytes = await imageFile.readAsBytes();
    ui.Image image = await decodeImageFromList(imageBytes);
    // resize to 128x128
  
    // //resize image to 224x224
    Future<Uint8List> resizeImage(ui.Image image, int width, int height) async {
      final recorder = ui.PictureRecorder();
      final canvas = Canvas(recorder);
      final paint = Paint();
        
      canvas.drawImageRect(
        image,
        Rect.fromLTWH(0, 0, image.width.toDouble(), image.height.toDouble()),
        Rect.fromLTWH(0, 0, width.toDouble(), height.toDouble()),
        paint,
        );
        
      final picture = recorder.endRecording();
      final resizedImage = await picture.toImage(width, height);
      final byteData = await resizedImage.toByteData(format: ui.ImageByteFormat.rawRgba);
      return byteData!.buffer.asUint8List();
    }

    //prepare input buffer
    Uint8List resizedBytes = await resizeImage(image, inputSize, inputSize);
    Float32List input = Float32List(inputSize* inputSize* 3);
    int index=0;

    for (int i = 0; i < resizedBytes.length; i += 4) {
      input[index++] = resizedBytes[i] / 255.0;     // R
      input[index++] = resizedBytes[i + 1] / 255.0; // G
      input[index++] = resizedBytes[i + 2] / 255.0; // B
   
    }

      var output = List<List<double>>.generate(1, (_) => List.filled(_labels.length, 0.0));

    // run interface
    try{
    _interpreter.run(input.reshape([1, inputSize, inputSize, 3]), output);

    } catch(e){
       print("Error during inference: $e");
    return;
  }

      List<double> confidences = output[0];
      double maxConfidence = output[0].reduce((a, b) => a > b ? a : b);
      int predictedIndex = output[0].indexOf(maxConfidence);

      print("Prediction confidence scores: $confidences");
      print("Predicted index: $predictedIndex");
      print("Predicted label: ${_labels[predictedIndex]}");
    
    setState(() {
      _prediction = "${_labels[predictedIndex]} (${(maxConfidence * 100).toStringAsFixed(2)}%)";
});
//fetch remedy for predicetd label 
await _fetchRemedy(_labels[predictedIndex]);

  }

  @override
  void dispose() {
    _interpreter.close();
    super.dispose();
    
  }

  @override
   Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('Tomato Disease Detector'),
        actions: [
          IconButton(
            icon: Icon(Icons.history),
            onPressed: () {
              showModalBottomSheet(
                context: context,
                builder: (_) => ListView.builder(
                  itemCount: _history.length,
                  itemBuilder: (context, index) {
                    final item = _history[index];
                    return ListTile(
                      title: Text(item["prediction"]!),
                      subtitle: Text(item["remedy"]!),
                    );
                  },
                ),
              );
            },
          )
        ],
      ),
      body: Center(
        child: SingleChildScrollView(
          padding: EdgeInsets.all(16),
          child: Column(
            children: [
              if (_image != null)
                Card(
                  elevation: 4,
                  shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12)),
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(12),
                    child: Image.file(_image!, height: 220, fit: BoxFit.cover),
                  ),
                )
              else
                Icon(Icons.image, size: 100, color: Colors.grey.shade400),
              SizedBox(height: 20),
              Wrap(
                spacing: 10,
                children: [
                  ElevatedButton.icon(
                    onPressed: () => _pickImage(),
                    icon: Icon(Icons.photo),
                    label: Text("Gallery"),
                  ),
                  ElevatedButton.icon(
                    onPressed: () async {
                      bool granted = await _requestCameraPermission();
                      if (granted) {
                        _pickImage();
                      } else {
                        ScaffoldMessenger.of(context).showSnackBar(
                          SnackBar(content: Text('Camera permission denied')),
                        );
                      }
                    },
                    icon: Icon(Icons.camera_alt),
                    label: Text("Camera"),
                  ),
                ],
              ),
              SizedBox(height: 20),
              Card(
                elevation: 4,
                margin: EdgeInsets.symmetric(vertical: 10),
                child: ListTile(
                  title: Text("Prediction"),
                  subtitle: Text(_prediction),
                ),
              ),
              SizedBox(height: 10),
              Card(
                elevation: 4,
                margin: EdgeInsets.symmetric(vertical: 10),
                child: _isLoadingRemedy
                    ? Padding(
                        padding: EdgeInsets.all(16),
                        child: Center(child: CircularProgressIndicator()))
                    : ListTile(
                        title: Text("Remedy"),
                        subtitle: Text(_remedy,
                            style: TextStyle(fontWeight: FontWeight.w500)),
                      ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
