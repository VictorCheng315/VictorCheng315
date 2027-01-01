# Yoga Pose Classifier: web app (Assignment 2b)

A Streamlit app that classifies a photo into one of 107 yoga poses using **int8-quantized ONNX models**.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

## Use

1. Pick a model in the sidebar dropdown. Each entry is an int8 (static, per-channel) quantized ONNX model. The sidebar shows its input size, file size, test accuracy and CPU latency.
2. Upload one or more images (jpg, png, gif, webp, bmp), or choose one of the bundled test images in `samples/`.
3. For each image the app shows the predicted pose (Sanskrit and English name), the confidence, the inference time and a bar chart of the top-k probabilities.
4. Tick **Also compare all models** to run every deployed model on the same image.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface |
| `inference.py` | Image loading, preprocessing (stretch or letterbox) and ONNX Runtime inference. The notebook imports this file to check the deployed pipeline end to end. |
| `models/*.onnx` | int8-quantized models exported from the notebook |
| `models/models.json` | Model metadata: display name, input size, resize mode, accuracy, size, latency |
| `models/classes.json` | The 107 class names (Sanskrit and English) |
| `samples/` | Test-set images (never used in training) for a quick demo |
| `take_screenshots.py` | Starts the app and saves screenshots with a headless Edge browser (Playwright) |
| `screenshots/` | Screenshots of the interface and sample predictions |

The models take raw RGB pixels (0-255). ImageNet normalisation is built into the ONNX graph, so the app only resizes the image.
