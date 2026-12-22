"""HEX6 장면 전용 AI 모델 학습 — 빠른 렌더 (540p · 8샘플) → 고화질 (1080p · 64샘플) REV 06 (엘리스 GPU)

입력: 같은 프레임을 두 설정으로 렌더한 폴더 (render_hex6.py 결과)
  --lq  ~/hex6_out/train/render_lq   (r_000000.png …, 960x540)
  --hq  ~/hex6_out/train/render_hq   (r_000000.png …, 1920x1080)
학습: 작은 초해상도 신경망 (잔차 블록 + PixelShuffle ×2, 바이큐빅 확대 + 학습한 보정)
      작은 조각 (LQ 96 px ↔ HQ 192 px) 을 GPU 에서 무작위로 잘라 L1 손실로 학습, 시간 예산 (--minutes) 만큼
검증: 학습에 안 쓴 프레임 (7 장마다 1 장) 으로 PSNR · SSIM — 최근접 확대 · 바이큐빅 확대 · 학습 모델 비교
결과 (--out): model.pt · log.csv · 비교 그림 · 학습_리포트.html

실행:  python3 train_sr.py --lq … --hq … --out ~/hex6_out/train/model_edsr --model edsr --minutes 15
       python3 train_sr.py --lq … --hq … --out ~/hex6_out/train/model_espcn --model espcn --minutes 15
"""
import argparse
import csv
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def log(msg):
    print(f"[학습] {msg}", flush=True)


# ---------------------------------------------------------------- 모델
class RB(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return x + 0.1 * self.c2(F.relu(self.c1(x), inplace=True))


class SRNet(nn.Module):
    """바이큐빅 ×2 확대 + 신경망이 학습한 보정 (모서리 · 작은 부품 · 렌더 노이즈 흔적)"""

    def __init__(self, ch=64, nb=10):
        super().__init__()
        self.head = nn.Conv2d(3, ch, 3, padding=1)
        self.body = nn.Sequential(*[RB(ch) for _ in range(nb)])
        self.mid = nn.Conv2d(ch, ch, 3, padding=1)
        self.tail = nn.Sequential(nn.Conv2d(ch, 3 * 4, 3, padding=1), nn.PixelShuffle(2))
        nn.init.zeros_(self.tail[0].weight)   # 처음에는 보정 0 = 바이큐빅과 같게 시작 → 학습할수록 나아짐
        nn.init.zeros_(self.tail[0].bias)

    def forward(self, x):
        up = F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
        f = self.head(x)
        f = f + self.mid(self.body(f))
        return up + self.tail(f)


class ESPCN(nn.Module):
    """ESPCN (Shi 외, 2016) — 저해상도에서 특징을 뽑고 서브픽셀 합성곱 (PixelShuffle) 으로 ×2 확대. 아주 가볍고 빠름"""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 64, 5, padding=2)
        self.c2 = nn.Conv2d(64, 32, 3, padding=1)
        self.c3 = nn.Conv2d(32, 3 * 4, 3, padding=1)
        self.ps = nn.PixelShuffle(2)

    def forward(self, x):
        return self.ps(self.c3(torch.tanh(self.c2(torch.tanh(self.c1(x))))))


MODELS = {
    "edsr": {"name": "EDSR형 (잔차 블록 10 · 채널 64 · 바이큐빅 + 학습 보정)", "short": "EDSR형", "make": lambda: SRNet(), "lr": 2e-4},
    "espcn": {"name": "ESPCN (합성곱 3 층 + 서브픽셀, Shi 2016)", "short": "ESPCN", "make": lambda: ESPCN(), "lr": 1e-3},
}


def build(key):
    return MODELS[key]["make"]()


# ---------------------------------------------------------------- 품질 지표
def psnr(a, b):
    mse = F.mse_loss(a.clamp(0, 1), b).item()
    return 99.0 if mse <= 1e-12 else 10 * math.log10(1.0 / mse)


def ssim(a, b):
    """RGB 평균 SSIM (가우스 창 11, σ 1.5) — a, b: [1,3,H,W] 0~1"""
    g = torch.exp(-(torch.arange(11, device=a.device, dtype=torch.float32) - 5) ** 2 / (2 * 1.5 ** 2))
    g = (g / g.sum())
    w = (g[:, None] * g[None, :]).expand(3, 1, 11, 11).contiguous()
    a, b = a.float().clamp(0, 1), b.float()
    mu_a, mu_b = F.conv2d(a, w, groups=3), F.conv2d(b, w, groups=3)
    s_aa = F.conv2d(a * a, w, groups=3) - mu_a ** 2
    s_bb = F.conv2d(b * b, w, groups=3) - mu_b ** 2
    s_ab = F.conv2d(a * b, w, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return m.mean().item()


# ---------------------------------------------------------------- 데이터
def load_png(p):
    return torch.from_numpy(np.array(Image.open(p).convert("RGB"))).permute(2, 0, 1).contiguous()   # uint8 [3,H,W]


def pairs(lq_dir, hq_dir):
    out = []
    for h in sorted(glob.glob(os.path.join(hq_dir, "r_*.png"))):
        l = os.path.join(lq_dir, os.path.basename(h))
        if os.path.isfile(l):
            out.append((l, h))
    return out


def to_img(t):
    return Image.fromarray((t.clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy() * 255 + 0.5).astype(np.uint8))


def detail_crop(hq, size=(480, 270)):
    """정답 그림에서 모서리 (세부) 가 가장 많은 곳 — 비교 그림 자리"""
    y = hq.float().mean(0, keepdim=True)[None] / 255
    gx = (y[..., :, 1:] - y[..., :, :-1]).abs()[..., :-1, :]
    gy = (y[..., 1:, :] - y[..., :-1, :]).abs()[..., :, :-1]
    e = F.avg_pool2d(gx + gy, kernel_size=(size[1], size[0]), stride=(size[1] // 3, size[0] // 3))
    i = int(e.flatten().argmax())
    ny, nx = e.shape[-2:]
    yy, xx = (i // nx) * (size[1] // 3), (i % nx) * (size[0] // 3)
    return xx // 2 * 2, yy // 2 * 2


# ---------------------------------------------------------------- 실행
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lq", required=True)
    ap.add_argument("--hq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patch", type=int, default=96, help="LQ 조각 크기 (HQ 는 2 배)")
    ap.add_argument("--val-every", type=int, default=7, help="이 간격마다 1 장을 검증용으로 뺌")
    ap.add_argument("--times", default=None, help="렌더 시간 기록 (_times.json) 폴더 둘: lq,hq")
    ap.add_argument("--model", default="edsr", choices=list(MODELS), help="edsr = EDSR형 · espcn = ESPCN")
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    os.makedirs(os.path.join(out, "비교"), exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gname = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
    log(f"장치: {gname} · PyTorch {torch.__version__}")
    if dev != "cuda":
        log("⚠ GPU 를 못 찾음 — CPU 로 학습 (매우 느림)")

    P = pairs(os.path.expanduser(a.lq), os.path.expanduser(a.hq))
    if len(P) < 4:
        raise SystemExit(f"학습 쌍이 부족함 ({len(P)} 쌍) — 빠른 렌더 · 고화질 렌더를 먼저 끝내세요")
    val_idx = set(range(a.val_every - 1, len(P), a.val_every)) or {len(P) - 1}
    tr = [p for i, p in enumerate(P) if i not in val_idx]
    va = [p for i, p in enumerate(P) if i in val_idx]
    log(f"학습 쌍 {len(P)} 개 → 학습 {len(tr)} · 검증 {len(va)} (학습에 안 씀)")
    LQ = torch.stack([load_png(l) for l, _ in tr]).to(dev)        # uint8 [N,3,540,960]
    HQ = torch.stack([load_png(h) for _, h in tr]).to(dev)        # uint8 [N,3,1080,1920]
    if HQ.shape[-1] != LQ.shape[-1] * 2 or HQ.shape[-2] != LQ.shape[-2] * 2:
        raise SystemExit(f"크기가 2 배 관계가 아님: LQ {tuple(LQ.shape[-2:])} · HQ {tuple(HQ.shape[-2:])}")
    VL = [load_png(l)[None].to(dev).float() / 255 for l, _ in va]
    VH = [load_png(h)[None].to(dev).float() / 255 for _, h in va]

    torch.manual_seed(0)
    M = MODELS[a.model]
    net = build(a.model).to(dev)
    npar = sum(p.numel() for p in net.parameters())
    LR = M["lr"]
    log(f"모델: {M['name']} · 파라미터 {npar / 1e6:.3f} M · 학습률 {LR:g}")
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    amp = dev == "cuda"
    p, B = a.patch, a.batch
    N, _, Hl, Wl = LQ.shape

    def batch():
        k = torch.randint(0, N, (B,), device=dev)
        ys = torch.randint(0, Hl - p + 1, (B,), device=dev)
        xs = torch.randint(0, Wl - p + 1, (B,), device=dev)
        ar = torch.arange(p, device=dev)
        ar2 = torch.arange(2 * p, device=dev)
        yl = (ys[:, None] + ar)[:, :, None].expand(B, p, p)
        xl = (xs[:, None] + ar)[:, None, :].expand(B, p, p)
        yh = (2 * ys[:, None] + ar2)[:, :, None].expand(B, 2 * p, 2 * p)
        xh = (2 * xs[:, None] + ar2)[:, None, :].expand(B, 2 * p, 2 * p)
        kk = k[:, None, None]
        l = LQ.permute(0, 2, 3, 1)[kk.expand(B, p, p), yl, xl].permute(0, 3, 1, 2).float() / 255
        h = HQ.permute(0, 2, 3, 1)[kk.expand(B, 2 * p, 2 * p), yh, xh].permute(0, 3, 1, 2).float() / 255
        if torch.rand(1).item() < 0.5:
            l, h = l.flip(-1), h.flip(-1)
        if torch.rand(1).item() < 0.5:
            l, h = l.flip(-2), h.flip(-2)
        return l, h

    def val_psnr():
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            r = [psnr(net(l).float(), h) for l, h in zip(VL, VH)]
        net.train()
        return float(np.mean(r))

    base_bic = float(np.mean([psnr(F.interpolate(l, scale_factor=2, mode="bicubic", align_corners=False), h) for l, h in zip(VL, VH)]))
    log(f"학습 전 기준 — 바이큐빅 확대 검증 PSNR {base_bic:.2f} dB")
    rows = []
    t0 = time.time()
    budget = a.minutes * 60
    it, run = 0, 0.0
    best = [-1.0, None, 0]
    log(f"학습 시작 — 시간 예산 {a.minutes:g} 분 · 묶음 {B} · 조각 {p}→{2 * p} px")
    while time.time() - t0 < budget:
        frac = (time.time() - t0) / budget
        for g in opt.param_groups:                      # 코사인으로 학습률 줄임
            g["lr"] = LR * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
        l, h = batch()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = F.l1_loss(net(l).float(), h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        it += 1
        run = loss.item() if it == 1 else 0.98 * run + 0.02 * loss.item()
        if it % 500 == 0 or it == 1:
            vp = val_psnr()
            if vp > best[0]:                              # 검증 점수가 가장 좋았던 순간의 모델을 남김
                best[0], best[1] = vp, {k: v.detach().clone() for k, v in net.state_dict().items()}
                best[2] = it
            el = time.time() - t0
            rows.append({"iter": it, "sec": round(el, 1), "loss": round(run, 6), "val_psnr": round(vp, 3), "lr": opt.param_groups[0]["lr"]})
            with open(os.path.join(out, "log.csv"), "w", newline="", encoding="utf-8") as f:   # 노트북이 실시간으로 읽음
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            json.dump({"bicubic_psnr": base_bic, "minutes": a.minutes, "running": True, "model": a.model}, open(os.path.join(out, "state.json"), "w"))
            log(f"반복 {it:>6} · {el / 60:4.1f} 분 · 손실 {run:.5f} · 검증 PSNR {vp:.2f} dB (바이큐빅 {base_bic:.2f})")
    vp = val_psnr()
    if vp >= best[0]:
        best = [vp, {k: v.detach().clone() for k, v in net.state_dict().items()}, it]
    net.load_state_dict(best[1])
    log(f"가장 좋았던 모델: 반복 {best[2]} · 검증 PSNR {best[0]:.2f} dB")
    torch.save({"state_dict": net.state_dict(), "model": a.model, "arch": M["name"], "iters": best[2]}, os.path.join(out, "model.pt"))
    with open(os.path.join(out, "log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump({"bicubic_psnr": base_bic, "minutes": a.minutes, "running": False, "model": a.model}, open(os.path.join(out, "state.json"), "w"))
    log(f"학습 끝 — 반복 {it} 번 · {(time.time() - t0) / 60:.1f} 분 → model.pt")

    # ---------------- 검증 프레임 전체 평가 + 비교 그림
    net.eval()
    res = []
    t_inf = []
    for k, ((lp, hp), l, h) in enumerate(zip(va, VL, VH)):
        with torch.no_grad():
            if dev == "cuda":
                torch.cuda.synchronize()
            ti = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                y = net(l).float()
            if dev == "cuda":
                torch.cuda.synchronize()
            t_inf.append(time.time() - ti)
        nn_ = F.interpolate(l, scale_factor=2, mode="nearest")
        bic = F.interpolate(l, scale_factor=2, mode="bicubic", align_corners=False)
        name = os.path.splitext(os.path.basename(hp))[0]
        r = {"frame": name, "psnr_nn": psnr(nn_, h), "psnr_bic": psnr(bic, h), "psnr_net": psnr(y, h),
             "ssim_nn": ssim(nn_, h), "ssim_bic": ssim(bic, h), "ssim_net": ssim(y, h)}
        res.append(r)
        x0, y0 = detail_crop(load_png(hp))
        cw, ch = 480, 270
        for tag, img in (("1_빠른렌더_최근접", nn_), ("2_바이큐빅", bic), ("3_학습모델", y), ("4_정답_고화질", h)):
            to_img(img[..., y0:y0 + ch, x0:x0 + cw]).save(os.path.join(out, "비교", f"{name}_{tag}.png"))
        log(f"검증 {name}: PSNR 바이큐빅 {r['psnr_bic']:.2f} → 학습 모델 {r['psnr_net']:.2f} dB · SSIM {r['ssim_bic']:.4f} → {r['ssim_net']:.4f}")
    mean = {k: float(np.mean([r[k] for r in res])) for k in res[0] if k != "frame"}
    mean["infer_s"] = float(np.mean(t_inf[1:] if len(t_inf) > 1 else t_inf))
    tm = {}
    if a.times:
        for key, d in zip(("lq", "hq"), a.times.split(",")):
            fp = os.path.join(os.path.expanduser(d), "_times.json")
            if os.path.isfile(fp):
                v = list(json.load(open(fp, encoding="utf-8")).values())
                if v:
                    tm[key] = float(np.median(v))
    json.dump({"model": a.model, "model_name": M["name"], "gpu": gname, "iters": it, "minutes": a.minutes, "train": len(tr), "val": len(va), "params": npar,
               "mean": mean, "frames": res, "render_s": tm, "log": rows}, open(os.path.join(out, "결과.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    report(out, gname, it, a.minutes, len(tr), len(va), npar, mean, res, rows, tm, base_bic, M)
    log(f"평균 — PSNR 바이큐빅 {mean['psnr_bic']:.2f} → 학습 모델 {mean['psnr_net']:.2f} dB ({mean['psnr_net'] - mean['psnr_bic']:+.2f}) · "
        f"SSIM {mean['ssim_bic']:.4f} → {mean['ssim_net']:.4f} · 1 장 변환 {mean['infer_s'] * 1000:.0f} ms")
    log(f"리포트: {os.path.join(out, '학습_리포트.html')}")


# ---------------------------------------------------------------- HTML 리포트
def svg_chart(rows, key, label, color, w=560, h=220):
    xs = [r["sec"] / 60 for r in rows]
    ys = [r[key] for r in rows]
    if len(xs) < 2:
        return ""
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    if y1 - y0 < 1e-9:
        y1 = y0 + 1
    px = lambda x: 50 + (x - x0) / (x1 - x0 or 1) * (w - 70)
    py = lambda y: h - 30 - (y - y0) / (y1 - y0) * (h - 50)
    pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, ys))
    return (f'<svg width="{w}" height="{h}" style="background:#11151c;border-radius:8px">'
            f'<text x="12" y="18" fill="#9fb0cc" font-size="12">{label}</text>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>'
            f'<text x="50" y="{h - 10}" fill="#7f8ca3" font-size="11">{x0:.1f} 분</text>'
            f'<text x="{w - 60}" y="{h - 10}" fill="#7f8ca3" font-size="11">{x1:.1f} 분</text>'
            f'<text x="4" y="{py(y1) + 4:.0f}" fill="#7f8ca3" font-size="11">{y1:.4g}</text>'
            f'<text x="4" y="{py(y0) + 4:.0f}" fill="#7f8ca3" font-size="11">{y0:.4g}</text></svg>')


def report(out, gname, it, minutes, ntr, nva, npar, m, res, rows, tm, base_bic, M):
    spd = ""
    if "lq" in tm and "hq" in tm:
        fast = tm["lq"] + m["infer_s"]
        spd = (f"<tr><td>렌더 1 장 시간 (중앙값)</td><td>{tm['lq']:.1f} s + 변환 {m['infer_s'] * 1000:.0f} ms</td><td>{tm['hq']:.1f} s</td>"
               f"<td><b>{tm['hq'] / fast:.1f} 배 빠름</b></td></tr>")
    trs = "".join(f"<tr><td>{r['frame']}</td><td>{r['psnr_nn']:.2f}</td><td>{r['psnr_bic']:.2f}</td><td><b>{r['psnr_net']:.2f}</b></td>"
                  f"<td>{r['ssim_nn']:.4f}</td><td>{r['ssim_bic']:.4f}</td><td><b>{r['ssim_net']:.4f}</b></td></tr>" for r in res)
    imgs = ""
    for r in res:
        n = r["frame"]
        cells = "".join(f'<td><img src="비교/{n}_{t}.png"><div>{lab}</div></td>' for t, lab in
                        (("1_빠른렌더_최근접", "빠른 렌더 (540p · 8샘플) 그대로 확대"), ("2_바이큐빅", "바이큐빅 확대"),
                         ("3_학습모델", f"학습 모델 ({M['short']})"), ("4_정답_고화질", "정답 (1080p · 64샘플)")))
        imgs += f"<h3>{n}</h3><table class='im'><tr>{cells}</tr></table>"
    html = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>HEX6 장면 전용 AI 모델 학습 리포트</title>
<style>body{{background:#0d1016;color:#e6ecf5;font-family:"Noto Sans KR","Malgun Gothic",sans-serif;margin:28px;max-width:1500px}}
h1{{font-size:24px}}h2{{font-size:18px;margin-top:28px;color:#38e1ff}}h3{{font-size:14px;color:#9fb0cc}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #2a3240;padding:6px 10px;font-size:13px;text-align:right}}
th{{background:#161c26;color:#9fb0cc}}td:first-child,th:first-child{{text-align:left}}.im td{{border:none;text-align:center;font-size:12px;color:#9fb0cc}}
.im img{{width:360px;display:block;border-radius:6px}}.note{{color:#9fb0cc;font-size:13px}}.big{{font-size:28px;color:#7dffb2}}</style>
<h1>HEX6 장면 전용 AI 모델 학습 리포트 — {M['short']} <span class="note">REV 06</span></h1>
<p class="note">엘리스 GPU ({gname}) 에서 학습 · 학습 {ntr} 쌍 · 검증 {nva} 쌍 (학습에 안 쓴 프레임) · 반복 {it:,} 번 · {minutes:g} 분 · 파라미터 {npar / 1e6:.2f} M</p>
<h2>목적</h2><p>Blender 고화질 렌더 (1920×1080 · 64샘플) 는 느리다. 같은 장면을 빠르게 (960×540 · 8샘플) 렌더한 뒤,
HEX6 장면으로 학습한 신경망으로 고화질에 가깝게 되살려 렌더 시간을 줄인다.</p>
<h2>결과 요약 (검증 프레임 평균)</h2>
<table><tr><th>지표</th><th>바이큐빅 확대</th><th>학습 모델</th><th>차이</th></tr>
<tr><td>PSNR (높을수록 정답에 가까움)</td><td>{m['psnr_bic']:.2f} dB</td><td><b>{m['psnr_net']:.2f} dB</b></td><td><span class="big">{m['psnr_net'] - m['psnr_bic']:+.2f} dB</span></td></tr>
<tr><td>SSIM (1 = 정답과 같음)</td><td>{m['ssim_bic']:.4f}</td><td><b>{m['ssim_net']:.4f}</b></td><td>{(m['ssim_net'] - m['ssim_bic']) * 100:+.2f} %p</td></tr>
{spd}</table>
<h2>학습 곡선</h2>{svg_chart(rows, 'loss', '손실 (L1, 낮을수록 좋음)', '#ff8095')} {svg_chart(rows, 'val_psnr', f'검증 PSNR dB (바이큐빅 기준 {base_bic:.2f})', '#7dffb2')}
<h2>프레임별</h2><table><tr><th>프레임</th><th>PSNR 최근접</th><th>PSNR 바이큐빅</th><th>PSNR 학습 모델</th><th>SSIM 최근접</th><th>SSIM 바이큐빅</th><th>SSIM 학습 모델</th></tr>{trs}</table>
<h2>비교 (세부가 가장 많은 부분 480×270 확대)</h2>{imgs}
<p class="note">모델: {M['name']} · L1 손실 · Adam (학습률 {M['lr']:g}) · 코사인 학습률 · bfloat16.
정답 = 같은 프레임을 1920×1080 · 64샘플 · AI 노이즈 제거 (OIDN) 로 렌더한 그림. 검증 프레임은 학습에 쓰지 않음.</p></html>"""
    open(os.path.join(out, "학습_리포트.html"), "w", encoding="utf-8").write(html)


if __name__ == "__main__":
    main()
