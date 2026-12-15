"""Ekstrak bobot inferensi U-Net ResNet152 baseline A."""
from pathlib import Path
import zipfile
import torch

root = Path(__file__).resolve().parent
folder = root.parent / 'output_unet_resnet152_baseline/unet_r152_baseline_b8/checkpoints'
path = next(folder.glob('best_*.pth'))
ck = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
options = ck['model_options']
print(ck['epoch'], options, len(ck['model_state_dict']), flush=True)
if (ck.get('ablation') != 'A' or ck['model_arch'] != 'unet_r152_custom'
        or ck.get('training_preprocessing') != 'BPN only'
        or any(options[k] for k in ('use_attention_gate','use_aspp','use_mixstyle','use_boundary_head'))):
    raise ValueError('Checkpoint tidak cocok dengan baseline A')
with zipfile.ZipFile(path) as archive:
    for i, (name, tensor) in enumerate(ck['model_state_dict'].items()):
        if archive.read(f'{path.stem}/data/{i}') != tensor.numpy().tobytes():
            raise ValueError(name)
torch.save({k:ck[k] for k in ('model_arch','model_options','model_state_dict','epoch','ablation')},
           root / 'weights152_baseline.pt')
