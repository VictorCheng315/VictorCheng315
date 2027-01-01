# 107-class image classification

**Group work · University of Chicago**

This was a collaborative course project. Results and code reflect the team's work and are not solely mine.

Our team compared image classifiers and tested INT8 inference in ONNX Runtime. The quantized model was 3.9 times smaller and ran 3.2 times faster on CPU without losing measured accuracy. The excerpt shows the Streamlit visualization of competing predictions. It depends on matplotlib.pyplot as plt and the app’s label helper.

### [Project source](source/)

Train and export using the notebook. See webapp/README.md for Streamlit setup. Supply your own yoga dataset and exported models.

Notebooks preserve the original code cells in order. Outputs, course prompts, markdown cells and metadata were removed for publication. Data and weights are not bundled. Full execution has not been verified in a clean environment.
