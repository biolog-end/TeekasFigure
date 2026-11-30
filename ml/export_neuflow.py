"""Export NeuFlow v2 optical flow to ONNX for the app (`models/neuflow.onnx`).

NeuFlow v2 (https://github.com/neufieldrobotics/NeuFlow_v2, Apache-2.0) builds
its grids for one input size, so the graph has a fixed `[1, 3, 272, 464]`
input; the app fits each keyframe into it. Weights are fp16, inputs and
output fp32: DirectML fuses the fp16 graph, but fails to fuse the fp32 one.
Needs CUDA, where PyTorch runs fp16 convolutions.

usage: py -3.10 ml/export_neuflow.py --repo <NeuFlow_v2 checkout> [--out models/neuflow.onnx]
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

HEIGHT, WIDTH = 272, 464


def fuse_conv_bn(conv, bn):
    fused = torch.nn.Conv2d(conv.in_channels, conv.out_channels, kernel_size=conv.kernel_size,
                            stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
                            groups=conv.groups, bias=True).requires_grad_(False)
    w_conv = conv.weight.clone().view(conv.out_channels, -1)
    w_bn = torch.diag(bn.weight.div(torch.sqrt(bn.eps + bn.running_var)))
    fused.weight.copy_(torch.mm(w_bn, w_conv).view(fused.weight.shape))
    b_conv = torch.zeros(conv.weight.shape[0]) if conv.bias is None else conv.bias
    b_bn = bn.bias - bn.weight.mul(bn.running_mean).div(torch.sqrt(bn.running_var + bn.eps))
    fused.bias.copy_(torch.mm(w_bn, b_conv.reshape(-1, 1)).reshape(-1) + b_bn)
    return fused


class FlowWrapper(torch.nn.Module):
    """Two RGB frames in 0..255 -> forward flow from the first to the second, in pixels."""

    def __init__(self, net, half):
        super().__init__()
        self.net = net
        self.half = half

    def forward(self, previous, next):
        if self.half:
            return self.net(previous.half(), next.half())[-1].float()
        return self.net(previous, next)[-1]


def load(repo, weights, device, half):
    sys.path.insert(0, repo)
    from NeuFlow.backbone_v7 import ConvBlock
    from NeuFlow.neuflow import NeuFlow

    net = NeuFlow()
    state = torch.load(os.path.join(repo, weights), map_location="cpu", weights_only=True)
    net.load_state_dict(state["model"], strict=True)
    for m in net.modules():
        if type(m) is ConvBlock:
            m.conv1 = fuse_conv_bn(m.conv1, m.norm1)
            m.conv2 = fuse_conv_bn(m.conv2, m.norm2)
            del m.norm1, m.norm2
            m.forward = m.forward_fuse
    net = net.eval().to(device)
    if half:
        net = net.half()
    net.init_bhwd(1, HEIGHT, WIDTH, device, amp=half)
    return FlowWrapper(net, half).eval()


def frames(repo):
    from PIL import Image

    paths = sorted(glob.glob(os.path.join(repo, "test_images", "*.jpg")))[:2]
    return [
        torch.from_numpy(np.asarray(Image.open(p).convert("RGB").resize((WIDTH, HEIGHT)), dtype=np.float32))
        .permute(2, 0, 1)[None].contiguous()
        for p in paths
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--weights", default="neuflow_mixed.pth")
    parser.add_argument("--out", default="models/neuflow.onnx")
    args = parser.parse_args()

    a, b = frames(args.repo)
    with torch.no_grad():
        expected = load(args.repo, args.weights, "cpu", half=False)(a.clone(), b.clone()).numpy()
        model = load(args.repo, args.weights, "cuda", half=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        torch.onnx.export(model, (a.cuda(), b.cuda()), args.out, input_names=["previous", "next"],
                          output_names=["flow"], opset_version=17, do_constant_folding=True)

    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(onnx.load(args.out))
    session = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    got = session.run(None, {"previous": a.numpy(), "next": b.numpy()})[0]
    error = np.abs(got - expected)
    print(f"{args.out}: {os.path.getsize(args.out) / 1e6:.1f} MB | flow {got.shape} | "
          f"mean |flow| {np.abs(expected).mean():.3f} px | vs fp32 PyTorch: max {error.max():.3f} px, "
          f"mean {error.mean():.4f} px")
    assert error.mean() < 0.02 and error.max() < 0.5, "the fp16 graph drifts from fp32 PyTorch"


main()
