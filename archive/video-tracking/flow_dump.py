"""Dense forward/backward flow between consecutive bench keyframes.

usage: py -3.10 -I flow_dump.py <raft|neuflow> <run dir with target_*.png> <out dir>

Writes flow_<k>.f32 for k >= 1: float32 planes [fwd x, fwd y, bwd x, bwd y], each H×W,
fwd = keyframe k-1 -> k, bwd = k -> k-1, in canvas pixels.
"""
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

NEUFLOW_REPO = r"C:\tmp\neuflow\repo"


def load_frames(run_dir):
    paths = sorted(glob.glob(os.path.join(run_dir, "target_*.png")))
    return [np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) for p in paths]


def pad_to(img, multiple):
    """[1,3,H,W] -> replicate-padded to multiples of `multiple` on the right/bottom."""
    h, w = img.shape[-2:]
    ph, pw = (-h) % multiple, (-w) % multiple
    return F.pad(img, (0, pw, 0, ph), mode="replicate")


def neuflow_model(h, w):
    sys.path.insert(0, NEUFLOW_REPO)
    from NeuFlow.neuflow import NeuFlow
    from NeuFlow.backbone_v7 import ConvBlock

    def fuse(conv, bn):
        fused = torch.nn.Conv2d(conv.in_channels, conv.out_channels, kernel_size=conv.kernel_size,
                                stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
                                groups=conv.groups, bias=True).requires_grad_(False).to(conv.weight.device)
        w_conv = conv.weight.clone().view(conv.out_channels, -1)
        w_bn = torch.diag(bn.weight.div(torch.sqrt(bn.eps + bn.running_var)))
        fused.weight.copy_(torch.mm(w_bn, w_conv).view(fused.weight.shape))
        b_conv = torch.zeros(conv.weight.shape[0], device=conv.weight.device) if conv.bias is None else conv.bias
        b_bn = bn.bias - bn.weight.mul(bn.running_mean).div(torch.sqrt(bn.running_var + bn.eps))
        fused.bias.copy_(torch.mm(w_bn, b_conv.reshape(-1, 1)).reshape(-1) + b_bn)
        return fused

    model = NeuFlow().cuda()
    state = torch.load(os.path.join(NEUFLOW_REPO, "neuflow_mixed.pth"), map_location="cuda", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    for m in model.modules():
        if type(m) is ConvBlock:
            m.conv1 = fuse(m.conv1, m.norm1)
            m.conv2 = fuse(m.conv2, m.norm2)
            del m.norm1, m.norm2
            m.forward = m.forward_fuse
    model.eval().half()
    model.init_bhwd(1, h, w, "cuda")

    def flow(a, b):
        return model(a.half().clone(), b.half().clone())[-1].float()

    return flow, 16


def raft_model():
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    model = raft_large(weights=Raft_Large_Weights.DEFAULT).cuda().eval()

    def flow(a, b):
        return model(a / 127.5 - 1.0, b / 127.5 - 1.0)[-1]

    return flow, 8


def warp_error(prev, cur, fwd):
    """Mean |prev(p) - cur(p + fwd(p))| over pixels that land inside, in 0..255."""
    h, w = prev.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    tx, ty = xs + fwd[0], ys + fwd[1]
    inside = (tx >= 0) & (tx <= w - 1) & (ty >= 0) & (ty <= h - 1)
    grid = torch.from_numpy(np.stack([tx / (w - 1) * 2 - 1, ty / (h - 1) * 2 - 1], -1))[None]
    cur_t = torch.from_numpy(cur).permute(2, 0, 1)[None]
    warped = F.grid_sample(cur_t, grid, align_corners=True)[0].permute(1, 2, 0).numpy()
    return float(np.abs(warped - prev).mean(-1)[inside].mean())


def main():
    method, run_dir, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    frames = load_frames(run_dir)
    h, w = frames[0].shape[:2]
    if method == "neuflow":
        ph, pw = h + (-h) % 16, w + (-w) % 16
        flow, multiple = neuflow_model(ph, pw)
    else:
        flow, multiple = raft_model()
    tensors = [pad_to(torch.from_numpy(f).permute(2, 0, 1)[None].cuda(), multiple) for f in frames]
    times, errs, still = [], [], []
    with torch.no_grad():
        flow(tensors[0], tensors[1])  # warm-up
        for k in range(1, len(frames)):
            torch.cuda.synchronize()
            start = time.perf_counter()
            fwd = flow(tensors[k - 1], tensors[k])[0, :, :h, :w]
            bwd = flow(tensors[k], tensors[k - 1])[0, :, :h, :w]
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 500.0)  # ms per direction
            planes = torch.cat([fwd, bwd]).cpu().numpy().astype("<f4")
            planes.tofile(os.path.join(out_dir, f"flow_{k:05}.f32"))
            errs.append(warp_error(frames[k - 1], frames[k], planes[:2]))
            still.append(warp_error(frames[k - 1], frames[k], np.zeros_like(planes[:2])))
    print(f"{os.path.basename(out_dir)} {method} {w}x{h}: {np.median(times):.1f} ms/flow | "
          f"warp err {np.mean(errs):.2f} vs no-motion {np.mean(still):.2f}", flush=True)


main()
