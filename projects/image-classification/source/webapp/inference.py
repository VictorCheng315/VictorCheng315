"""Preprocessing and int8 ONNX inference for the yoga-pose web app.

Kept separate from the Streamlit UI so the notebook can import exactly the same code and verify the
deployed pipeline end to end (raw image file -> preprocessing -> quantized model -> prediction).
"""
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

LETTERBOX_FILL = (124, 116, 104)   # ImageNet mean colour, the same padding used during training


def load_image(src):
    """Open a path or file-like object as RGB. Transparent pixels go on white, GIFs use their first frame."""
    with Image.open(src) as im:
        im.seek(0)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        return im.convert("RGB")


def preprocess(im, size, resize):
    """PIL RGB image -> float32 array (1, 3, size, size) with raw 0-255 pixels.

    resize = "stretch"   : plain resize to size x size (the custom CNN from Assignment 1 was trained this way)
    resize = "letterbox" : keep the aspect ratio and pad to a square (the pretrained models were trained this way)
    Normalisation is built into every ONNX model, so nothing else is needed here.
    """
    if resize == "stretch":
        im = im.resize((size, size), Image.BILINEAR)
    else:
        w, h = im.size
        s = size / max(w, h)
        small = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
        im = Image.new("RGB", (size, size), LETTERBOX_FILL)
        im.paste(small, ((size - small.size[0]) // 2, (size - small.size[1]) // 2))
    x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(x)


def softmax(z):
    z = np.exp(z - z.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


class Classifier:
    """Wraps one quantized ONNX model described by an entry of models.json."""

    def __init__(self, model_dir, cfg, threads=1):
        self.cfg = cfg
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads            # one thread: a fair stand-in for a phone CPU core
        self.session = ort.InferenceSession(str(Path(model_dir) / cfg["file"]), so, providers=["CPUExecutionProvider"])

    def predict(self, im):
        """Return (probabilities over the 107 poses, inference time in ms) for a PIL RGB image."""
        x = preprocess(im, self.cfg["input_size"], self.cfg["resize"])
        t0 = time.perf_counter()
        logits = self.session.run(None, {"image": x})[0][0]
        return softmax(logits), (time.perf_counter() - t0) * 1000
