import torch, zipfile, zlib
from pathlib import Path
p = next(Path('../output_v3_resnet152_no_fda/v3_r152_bpn_only_b8/checkpoints').glob('best_*.pth'))
with zipfile.ZipFile(p) as archive:
    ck = torch.load(p, weights_only=True, mmap=True, map_location='cpu')
    if ck.get("training_preprocessing") != "BPN only" or ck["model_arch"] != "unet_r152_custom": raise ValueError("Checkpoint tidak cocok")
    print(ck["model_arch"],ck["epoch"],len(ck["model_state_dict"]),flush=True)
    for i, (name,t) in enumerate(ck['model_state_dict'].items()):
        raw = archive.read(f'{p.stem}/data/{i}')
        if raw != t.numpy().tobytes():
            raise ValueError(name)
    torch.save({k:ck[k] for k in ['model_arch','model_options','model_state_dict','epoch']},'weights152_no_fda.pt')
