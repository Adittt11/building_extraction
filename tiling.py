"""Segment proportional images with overlapping 512 px windows."""
import numpy as np
from PIL import Image


def segment(image, predict, clean, threshold):
    width, height = image.size
    scale = min(960 / max(image.size), max(1, 512 / min(image.size)))
    w, h = [max(1, round(n * scale)) for n in image.size]
    rgb = np.asarray(image.resize((w, h), Image.Resampling.BILINEAR))
    left, top = max(0, 512-w)//2, max(0, 512-h)//2
    padded = np.pad(rgb, ((top, max(0, 512-h)-top),
                          (left, max(0, 512-w)-left), (0, 0)), mode='symmetric')
    total = np.zeros(padded.shape[:2], dtype=np.float32)
    weight = np.zeros_like(total)
    ramp = np.maximum(np.hanning(512), 0.02).astype(np.float32)
    blend = np.outer(ramp, ramp)
    for y in sorted({0, padded.shape[0]-512}):
        for x in sorted({0, padded.shape[1]-512}):
            area = np.s_[y:y+512, x:x+512]
            total[area] += predict(padded[area]) * blend
            weight[area] += blend
    prob = (total / weight)[top:top+h, left:left+w]
    binary = clean((prob >= threshold).astype(np.uint8))
    return Image.fromarray(binary * 255).resize((width, height), Image.Resampling.NEAREST)
