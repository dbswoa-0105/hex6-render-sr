"""학습한 HEX6 모델로 빠른 렌더 프레임 (540p) → 고화질 (1080p) 변환 REV 06 (엘리스 GPU)

python3 apply_sr.py --model ~/hex6_out/train/model/model.pt --in ~/hex6_out/train/clip_lq --out ~/hex6_out/train/clip_sr
결과 r_*.png (1920x1080) → compose_hex6.py 로 자막 합성 · mp4
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
from PIL import Image

from train_sr import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.expanduser(a.model), map_location=dev)
    net = build(ck.get("model", "edsr")).to(dev).eval()
    net.load_state_dict(ck["state_dict"])
    src, out = os.path.expanduser(a.src), os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    fs = sorted(glob.glob(os.path.join(src, "r_*.png")))
    todo = [f for f in fs if not os.path.isfile(os.path.join(out, os.path.basename(f)))]
    print(f"[변환] 학습 모델 ({ck.get('arch', '')}, 반복 {ck.get('iters', '?')}) · {dev} · {len(todo)} / {len(fs)} 장", flush=True)
    t0 = time.time()
    for k, f in enumerate(todo):
        x = torch.from_numpy(np.array(Image.open(f).convert("RGB"))).permute(2, 0, 1)[None].to(dev).float() / 255
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            y = net(x).float().clamp(0, 1)
        Image.fromarray((y[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)).save(os.path.join(out, os.path.basename(f)))
        if (k + 1) % 50 == 0 or k == len(todo) - 1:
            print(f"[변환] {k + 1}/{len(todo)} · {(time.time() - t0) / (k + 1):.2f} s/장", flush=True)
    print(f"[변환] 완료 → {out}", flush=True)


if __name__ == "__main__":
    main()
