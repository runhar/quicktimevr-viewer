#!/usr/bin/env python3
"""Enlarge the frames of a prepared folder 4x with Real-ESRGAN (BSD-3 licence).

    python upscale.py out/Wen_4211                       -> out/Wen_4211/images_x4/
    python upscale.py out/Wen_4211 --model x4plus        (stronger, slower)
    python upscale.py out/Wen_4211 --denoise 0.3         (general model: 0 keeps grain, 1 smooths)

The model weights are downloaded once from the Real-ESRGAN GitHub releases into ./weights/.
Runs on the Mac's GPU (mps) when available, else on the CPU.
Needs: torch, numpy, opencv-python.
"""
import argparse
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

URLS = {
    "general": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
    "general_wdn": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
    "x4plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
}


class SRVGGNetCompact(nn.Module):
    """The small Real-ESRGAN network (realesr-general-x4v3)."""
    def __init__(self, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        body += [nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1)]
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for m in self.body:
            out = m(out)
        return self.upsampler(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


class RDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        return self.conv5(torch.cat((x, x1, x2, x3, x4), 1)) * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = RDB(nf, gc), RDB(nf, gc), RDB(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    """The large Real-ESRGAN network (RealESRGAN_x4plus)."""
    def __init__(self, nf=64, nb=23, gc=32):
        super().__init__()
        self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def weights(name, folder):
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / Path(URLS[name]).name
    if not p.exists():
        print(f"downloading {p.name} ...")
        urllib.request.urlretrieve(URLS[name], p)
    sd = torch.load(p, map_location="cpu", weights_only=True)
    return sd.get("params_ema", sd.get("params", sd))


def load_model(name, denoise, folder):
    if name == "x4plus":
        net = RRDBNet()
        net.load_state_dict(weights("x4plus", folder))
    else:
        net = SRVGGNetCompact()
        a = weights("general", folder)
        if denoise < 1:          # blend with the 'keep grain' weights, as Real-ESRGAN's own -dn option does
            b = weights("general_wdn", folder)
            a = {k: denoise * a[k] + (1 - denoise) * b[k] for k in a}
        net.load_state_dict(a)
    return net.eval()


@torch.no_grad()
def enlarge(net, img, device, tile=0):
    x = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    h, w = x.shape[2:]
    pad = 10                     # reflect-pad so the borders upscale cleanly
    x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    y = net(x)[:, :, pad * 4:(pad + h) * 4, pad * 4:(pad + w) * 4]
    y = y.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return (y[:, :, ::-1] * 255 + 0.5).astype(np.uint8)


def pick_device():
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def upscale_folder(folder, net, device, only=None, log=print):
    """Enlarge folder/images/*.png into folder/images_x4/. Returns the number of frames done."""
    folder = Path(folder)
    src = sorted((folder / "images").glob("*.png"))
    if only:
        src = [src[i - 1] for i in only]
    out = folder / "images_x4"
    out.mkdir(exist_ok=True)
    t0 = time.time()
    for k, p in enumerate(src, 1):
        if (out / p.name).exists() and not only:
            continue
        img = cv2.imread(str(p))
        big = enlarge(net, img, device)
        bg = cv2.resize((img.max(2) > 3).astype(np.float32), big.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        big[bg < 0.02] = 0          # keep a pure black background pure black
        cv2.imwrite(str(out / p.name), big)
        log(f"  {k}/{len(src)} {p.name}  ({time.time() - t0:.0f} s)")
    return len(src)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="output folder of prepare.py, e.g. out/Wen_4211")
    ap.add_argument("--model", choices=("general", "x4plus"), default="general")
    ap.add_argument("--denoise", type=float, default=0.5,
                    help="general model only: 0 keeps more texture, 1 smooths more (default 0.5)")
    ap.add_argument("--only", type=int, nargs="*", help="frame numbers to do (1-based), for a quick test")
    a = ap.parse_args()
    device = pick_device()
    net = load_model(a.model, a.denoise, Path(__file__).with_name("weights")).to(device)
    print(f"model {a.model}, on {device}")
    upscale_folder(a.folder, net, device, a.only)
    print(f"done: {Path(a.folder) / 'images_x4'}")


if __name__ == "__main__":
    main()
