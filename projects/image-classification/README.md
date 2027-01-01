# 107-class image classification

**Group work · University of Chicago**

This was a collaborative course project. Results and code reflect the team's work and are not solely mine.

Our team compared image classifiers and tested INT8 inference in ONNX Runtime. The quantized model was 3.9 times smaller and ran 3.2 times faster on CPU without losing measured accuracy. The excerpt shows the Streamlit visualization of competing predictions. It depends on matplotlib.pyplot as plt and the app’s label helper.

### Original source excerpt

From `webapp/app.py`. This excerpt is for review, not a standalone program. The summary was prepared with AI assistance.

```python
def prob_chart(probs, k):
    """Horizontal bar chart of the k most likely poses; the predicted pose is highlighted."""
    top = probs.argsort()[::-1][:k]
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * k + 0.8))
    colors = ["#2a9d8f"] + ["#a8b5c2"] * (k - 1)
    ax.barh(range(k)[::-1], probs[top], color=colors)
    ax.set_yticks(range(k)[::-1])
    ax.set_yticklabels([label(i) for i in top], fontsize=9)
    for y, p in zip(range(k)[::-1], probs[top]):
        ax.text(p + 0.01, y, f"{p:.1%}", va="center", fontsize=9)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("probability")
    ax.set_title(f"Top-{k} predicted poses", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig
```
