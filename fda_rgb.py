"""RGB FDA adapted from Yang & Soatto (CVPR 2020), FDA-master/utils/__init__.py,
low_freq_mutate_np and FDA_source_to_target_np (centered square window).
Modern PyTorch batched implementation; input BCHW RGB in [0,1].
"""
import math
import torch
import torch.nn.functional as F
import config

@torch.no_grad()
def fda_source_to_target(bpn_content, google_reference, beta=None):
    beta = config.FDA_BETA if beta is None else float(beta)
    if not 0 <= beta < 0.5:
        raise ValueError("FDA beta must be in [0, 0.5).")
    source, target = bpn_content.float(), google_reference.float()
    if source.ndim != 4 or target.ndim != 4 or source.shape[1] != 3 or target.shape[1] != 3:
        raise ValueError("Expected BCHW RGB tensors.")
    target = target.to(source.device)
    h, w = source.shape[-2:]
    if target.shape[-2:] != (h,w):
        target = F.interpolate(target, size=(h,w), mode="bilinear", align_corners=False)
    if target.shape[0] == 1:
        target = target.expand(source.shape[0], -1, -1, -1)
    elif target.shape[0] != source.shape[0]:
        raise ValueError("Reference batch must be 1 or match source batch.")
    fft_src = torch.fft.fft2(source, dim=(-2,-1))
    fft_trg = torch.fft.fft2(target, dim=(-2,-1))
    amp_src = torch.fft.fftshift(fft_src.abs(), dim=(-2,-1))
    amp_trg = torch.fft.fftshift(fft_trg.abs(), dim=(-2,-1))
    b = math.floor(min(h,w)*beta)
    cy, cx = h//2, w//2
    amp_src[..., cy-b:cy+b+1, cx-b:cx+b+1] = amp_trg[..., cy-b:cy+b+1, cx-b:cx+b+1]
    amplitude = torch.fft.ifftshift(amp_src, dim=(-2,-1))
    reconstructed = torch.fft.ifft2(torch.polar(amplitude, fft_src.angle()), dim=(-2,-1)).real
    # Original NumPy FDA returns unclipped values; the existing image pipeline expects [0,1].
    return reconstructed.clamp(0,1)


def fda_google_to_bpn(google_content, bpn_reference, beta=None):
    return fda_source_to_target(google_content, bpn_reference, beta=beta)
