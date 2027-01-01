# Street-level geolocation and synthetic image detection

**Group work · University of Chicago**

This was a collaborative course project. Results and code reflect the team's work and are not solely mine.

Our team compared location models and studied synthetic image detection. StreetCLIP reached 72.0% on the location test versus 57.1% for CLIP B/16 and 41.6% for ResNet-50. The excerpt shows how we perturbed images for robustness tests. It uses Pillow and the original q_of helper.

### Original source excerpt

From `scripts/x11_robustness.py`. This excerpt is for review, not a standalone program. The summary was prepared with AI assistance.

```python
def degrade(im, cond, iid):
    if cond == "jpeg50":
        return im, 50
    if cond == "down05":
        return im.resize((128, 128), Image.BICUBIC).resize((256, 256), Image.BICUBIC), q_of(iid)
    if cond == "crop80":
        return im.crop((26, 26, 230, 230)).resize((256, 256), Image.BICUBIC), q_of(iid)
    if cond == "blur1":
        return im.filter(ImageFilter.GaussianBlur(1)), q_of(iid)
```
