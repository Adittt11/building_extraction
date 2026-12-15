from plain50 import build_model as plain50
from reference101 import build_model as ref101
from fda_rgb import fda_google_to_bpn
from history import api, record
from time import perf_counter
from tiling import segment
import base64
import io
import os
import threading
from pathlib import Path

import numpy as np
import torch
from flask import Flask, request
from PIL import Image, ImageOps
from scipy import ndimage as ndi

import config
from functools import lru_cache
from model import build_model
from model101 import build_model as build101
from backup_r50.model import build_model as build50

app = Flask(__name__)
app.register_blueprint(api)
app.config['MAX_CONTENT_LENGTH'] = 21 * 1024**2
root = Path(__file__).resolve().parent
path = Path(os.getenv("MODEL_PATH", root / "weights152.pt"))
lock = threading.Lock()
torch.set_num_threads(min(4, torch.get_num_threads()))

models = {
    'plain50': ('U-Net V3 · ResNet50', root / 'r50.pt', plain50),
    'ref101': ('ResNet101 · FDA + Entropy', root / 'ref101.pt', ref101),
    'resnet152': ('U-Net V3 · ResNet152 FDA', path, build_model),
    'resnet152_fda_adaptif': ('ResNet152 FDA Adaptif', root / 'weights152_fda_adaptif.pt', build_model),
    'resnet152_baseline': ('U-Net · ResNet152 Baseline', root / 'weights152_baseline.pt', build_model),
    'resnet152_no_fda': ('U-Net V3 · ResNet152 No FDA', root / 'weights152_no_fda.pt', build_model),
    'resnet101_grid': ('U-Net V3 · ResNet101 Grid', root / 'weights101_grid.pt', build101),
    'resnet101': ('U-Net V3 · ResNet101', root / 'weights101.pt', build101),
    'resnet50': ('U-Net V4 · ResNet50 + MSFA', root / 'backup_r50/weights.pt', build50),
}

@lru_cache(maxsize=1)
def load(key):
    _, path, builder = models[key]
    ck = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    net = builder(pretrained=False, arch=ck['model_arch'], options=ck['model_options'])
    net.load_state_dict(ck['model_state_dict'])
    return net.eval()


def normalize(x):
    return (x - x.new_tensor(config.IMAGE_MEAN)[None,:,None,None]) / x.new_tensor(config.IMAGE_STD)[None,:,None,None]

# Inferensi NO_FDA mengikuti evaluate.py V3
def _tta_ops():
    """Daftar (rot90 k, flip) untuk test-time augmentation."""
    mode = getattr(config, "TTA_MODE", "d4")
    if mode == "none":
        return [(0, False)]
    if mode == "flip":
        return [(0, False), (0, True), (2, False), (2, True)]
    # "d4": 4 rotasi x flip = 8 variasi (disarankan untuk citra udara)
    return [(k, flip) for k in range(4) for flip in (False, True)]


@torch.no_grad()
def predict_probability(model, images):
    """
    Probabilitas bangunan [B,H,W], dirata-ratakan dari beberapa variasi
    rotasi/flip. Input: citra RGB 0..1 (belum dinormalisasi).
    """
    ops = _tta_ops()
    total = 0.0
    for k, flip in ops:
        x = torch.rot90(images, k, dims=(-2, -1)) if k else images
        if flip:
            x = torch.flip(x, dims=(-1,))
        p = torch.softmax(model(normalize(x)), dim=1)[:, 1:2]
        if flip:
            p = torch.flip(p, dims=(-1,))
        if k:
            p = torch.rot90(p, -k, dims=(-2, -1))
        total = total + p
    return (total / len(ops))[:, 0]


def postprocess_mask(mask):
    """
    Rapikan mask biner: opening ringan dan hapus komponen kecil.
    Parameter (config.py, opsional):
      POSTPROCESS=True, POST_MIN_AREA=120 (piksel pada IMAGE_SIZE), POST_OPEN_ITER=1
    """
    if not getattr(config, "POSTPROCESS", True):
        return mask
    try:
        from scipy import ndimage as ndi
    except ImportError:
        print("scipy tidak terpasang; post-processing dilewati (pip install scipy).")
        return mask

    min_area = int(getattr(config, "POST_MIN_AREA", 120))
    open_iter = int(getattr(config, "POST_OPEN_ITER", 1))

    cleaned = mask.astype(bool)
    if open_iter > 0:
        cleaned = ndi.binary_opening(
            cleaned, structure=np.ones((3, 3), dtype=bool), iterations=open_iter
        )
    if min_area > 0:
        labels, count = ndi.label(cleaned)
        if count > 0:
            areas = ndi.sum(cleaned, labels, index=np.arange(1, count + 1))
            keep_ids = np.nonzero(areas >= min_area)[0] + 1
            cleaned = np.isin(labels, keep_ids)
    return cleaned.astype(np.uint8)


@app.get('/')
def home():
    return app.send_static_file('index.html')

@app.get('/api/model')
def info():
    return dict(model=models['resnet152'][0],
                models=[dict(id=k, label=v[0]) for k,v in models.items() if v[1].is_file()],
                size=config.IMAGE_SIZE, threshold=config.THRESHOLD)

@app.post('/api/predict')
def predict():
    key = request.form.get('model', 'resnet152')
    if key not in models or not models[key][1].is_file():
        return dict(error='Model tidak tersedia.'), 400
    file = request.files.get('image')
    if not file or len(file.read()) > 10*1024**2:
        return dict(error='Pilih gambar hingga 10 MB.'), 400
    file.seek(0)
    try:
        with Image.open(file, formats=['JPEG','PNG']) as im:
            if im.width * im.height > 20000000:
                return dict(error='Resolusi maksimal 20 megapiksel.'), 400
            rgb = ImageOps.exif_transpose(im).convert('RGB')
    except (OSError, ValueError, Image.DecompressionBombError):
        return dict(error='Gambar tidak valid. Pilih PNG atau JPG.'), 400
    ref = request.files.get('reference')
    reference = None
    ref_name = None
    if ref:
        if key != 'ref101' or len(ref.read()) > 10*1024**2:
            return dict(error='Referensi hanya untuk ResNet101 FDA, maksimal 10 MB.'), 400
        ref.seek(0)
        try:
            with Image.open(ref, formats=['JPEG','PNG']) as im:
                if im.width * im.height > 20000000:
                    raise ValueError()
                size = (config.IMAGE_SIZE,)*2
                style = ImageOps.exif_transpose(im).convert('RGB').resize(size, Image.Resampling.BILINEAR)
                reference = torch.from_numpy(np.array(style,dtype=np.float32)/255).permute(2,0,1)[None]
                ref_name = Path(ref.filename).name
        except (OSError, ValueError, Image.DecompressionBombError):
            return dict(error='Referensi harus JPG/PNG hingga 20 megapiksel.'), 400

    def infer(tile):
        x = torch.from_numpy(tile.astype(np.float32)/255).permute(2,0,1)[None].contiguous()
        if reference is not None:
            x = fda_google_to_bpn(x, reference, beta=0.01)
        return predict_probability(net,x)[0].numpy()

    with lock:
        net = load(key)
        start = perf_counter()
        mask = segment(rgb, infer, postprocess_mask, config.THRESHOLD)
        seconds = perf_counter()-start
    buf = io.BytesIO()
    mask.save(buf,format='PNG')
    coverage = 100 * mask.histogram()[255] / (mask.width * mask.height)
    run = record(Path(file.filename).name, key, rgb, buf.getvalue(), coverage, seconds, ref_name)
    return dict(model=key, reference=ref_name, id=run, seconds=seconds, coverage=coverage,
                mask='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode())

if __name__ == '__main__':
    app.run(port=5050)
