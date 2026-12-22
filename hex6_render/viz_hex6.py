"""HEX6 학습 시각화 (주피터 노트북용) REV 06 — 모델 2 개 (EDSR형 · ESPCN) 따로 학습한 결과 비교 — 진행 상황 · 학습 곡선 · 지표 · 비교 그림 · 속도 · 영상

노트북에서:  import viz_hex6 as V;  V.progress();  V.monitor();  V.curves() …
"""
import base64
import csv
import glob
import json
import os
import re
import time

import numpy as np

OUT = os.path.expanduser(os.environ.get("HEX6_OUT", "~/hex6_out"))
TR = os.path.join(OUT, "train")
N_DEFAULT = int(os.environ.get("N", "48"))


def _plt():
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    if not getattr(_plt, "done", False):
        for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                  "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
            if os.path.isfile(f):
                fm.fontManager.addfont(f)
                matplotlib.rcParams["font.family"] = fm.FontProperties(fname=f).get_name()
                break
        matplotlib.rcParams["axes.unicode_minus"] = False
        plt.style.use("dark_background")
        matplotlib.rcParams.update({"figure.facecolor": "#0d1016", "axes.facecolor": "#11151c", "axes.edgecolor": "#2a3240",
                                    "grid.color": "#2a3240", "axes.grid": True, "font.size": 11})
        _plt.done = True
    return plt


MODELS = [("espcn", "ESPCN", "#38e1ff"), ("edsr", "EDSR형", "#7dffb2")]


def _md(m):
    return os.path.join(TR, f"model_{m}")


def _count(d):
    return len(glob.glob(os.path.join(TR, d, "r_*.png")))


def _rows(m="edsr"):
    p = os.path.join(_md(m), "log.csv")
    if not os.path.isfile(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def _state(m="edsr"):
    p = os.path.join(_md(m), "state.json")
    return json.load(open(p)) if os.path.isfile(p) else {}


def _nframes(d):
    p = os.path.join(TR, d, "frames.jsonl")
    return sum(1 for _ in open(p, encoding="utf-8")) if os.path.isfile(p) else 0


# ---------------------------------------------------------------- 진행 상황
def stages():
    n = _nframes("rec") or N_DEFAULT
    nc = _nframes("clip_rec")
    out = [
        ("1 학습 데이터 녹화", min(1.0, _nframes("rec") / max(1, n)) if os.path.isfile(os.path.join(TR, "rec", "meta.json")) else 0.0),
        ("2 고화질 렌더 (정답)", _count("render_hq") / max(1, n)),
        ("3 빠른 렌더 (입력)", _count("render_lq") / max(1, n)),
    ]
    for m, nm, _ in MODELS[::-1]:
        rows, st = _rows(m), _state(m)
        done = os.path.isfile(os.path.join(_md(m), "model.pt"))
        out.append((f"4 GPU 학습 · {nm}", 1.0 if done else (min(0.99, rows[-1]["sec"] / 60 / st.get("minutes", 15)) if rows else 0.0)))
    for m, nm, _ in MODELS[::-1]:
        k = len(glob.glob(os.path.join(TR, f"clip_sr_{m}", "r_*.png")))
        out.append((f"5 클립 · {nm}", (_count("clip_lq") + k) / max(1, 2 * nc) if nc else 0.0))
    return out


def progress(show_log=12):
    plt = _plt()
    S = stages()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    names = [s for s, _ in S][::-1]
    vals = [min(1, v) * 100 for _, v in S][::-1]
    cols = ["#7dffb2" if v >= 100 else ("#38e1ff" if v > 0 else "#3a4250") for v in vals]
    ax.barh(names, [100] * len(vals), color="#1a2029")
    ax.barh(names, vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(min(v, 92) + 1, i, f"{v:.0f}%", va="center", fontsize=10, color="#eef3ff")
    ax.set_xlim(0, 100)
    ax.set_title("HEX6 장면 전용 AI 모델 학습 — 진행 상황 (엘리스 GPU)", loc="left", fontsize=13)
    ax.grid(False)
    ax.set_xticks([])
    plt.tight_layout()
    plt.show()
    lp = os.path.join(OUT, "train.log")
    if show_log and os.path.isfile(lp):
        lines = [l.rstrip() for l in open(lp, encoding="utf-8", errors="replace") if l.startswith("[")]
        print("\n".join(lines[-show_log:]))


def monitor(every=30, max_minutes=240):
    """자동 새로고침 (every 초). 학습 · 클립까지 끝나면 멈춤 · 중간에 멈추려면 ■ (Interrupt)"""
    from IPython.display import clear_output
    t0 = time.time()
    while time.time() - t0 < max_minutes * 60:
        clear_output(wait=True)
        print(f"자동 새로고침 {every} 초 · {time.strftime('%H:%M:%S')}  (멈추기: 위 ■ 버튼)")
        progress()
        if any(_rows(m) for m, _, _ in MODELS):
            curves(small=True)
        lp = os.path.join(OUT, "train.log")
        if os.path.isfile(lp) and "✅ 끝" in open(lp, encoding="utf-8", errors="replace").read()[-3000:]:
            print("✅ 이번 회차 끝 — 아래 셀로 결과를 보세요")
            return
        time.sleep(every)


# ---------------------------------------------------------------- 학습 데이터
def _img(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"))


def pairs(k=3):
    plt = _plt()
    hq = sorted(glob.glob(os.path.join(TR, "render_hq", "r_*.png")))
    hq = [h for h in hq if os.path.isfile(os.path.join(TR, "render_lq", os.path.basename(h)))]
    if not hq:
        print("아직 렌더 쌍이 없습니다 (2 · 3 단계 진행 중)")
        return
    pick = [hq[int(i)] for i in np.linspace(0, len(hq) - 1, min(k, len(hq)))]
    fig, axs = plt.subplots(len(pick), 2, figsize=(14, 4.1 * len(pick)))
    axs = np.atleast_2d(axs)
    for r, h in enumerate(pick):
        l = os.path.join(TR, "render_lq", os.path.basename(h))
        axs[r, 0].imshow(_img(l), interpolation="nearest")
        axs[r, 0].set_title(f"입력: 빠른 렌더 960×540 · 8샘플  ({os.path.basename(l)})", fontsize=10)
        axs[r, 1].imshow(_img(h))
        axs[r, 1].set_title("정답: 고화질 렌더 1920×1080 · 64샘플", fontsize=10)
        for a in axs[r]:
            a.axis("off")
    plt.suptitle(f"학습 데이터 쌍 — 총 {len(hq)} 쌍 (엘리스 GPU 렌더)", x=0.01, ha="left", fontsize=13)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- 학습 곡선
def curves(small=False):
    plt = _plt()
    have = [(m, nm, c, _rows(m)) for m, nm, c in MODELS if _rows(m)]
    if not have:
        print("아직 학습 기록이 없습니다 (4 단계 전)")
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 3.6 if small else 4.6))
    base = None
    for m, nm, c, R in have:
        st = _state(m)
        base = st.get("bicubic_psnr", base)
        x = [r["sec"] / 60 for r in R]
        tag = f"{nm} — 반복 {int(R[-1]['iter']):,}" + (" (학습 중)" if st.get("running") else "")
        a1.plot(x, [r["loss"] for r in R], color=c, lw=2, marker="o", ms=3, label=tag)
        a2.plot(x, [r["val_psnr"] for r in R], color=c, lw=2, marker="o", ms=3, label=nm)
    if base is not None:
        a2.axhline(base, color="#ffb23a", ls="--", lw=1.5, label=f"바이큐빅 확대 {base:.2f} dB")
    a1.set_title("손실 (L1 — 낮을수록 정답에 가까움)", loc="left")
    a2.set_title("검증 PSNR dB (높을수록 정답에 가까움)", loc="left")
    for a in (a1, a2):
        a.set_xlabel("학습 시간 (분)")
        a.legend(loc="best", fontsize=9)
    plt.suptitle("GPU 학습 곡선 — 모델별 (엘리스 GPU, 같은 학습 데이터)", x=0.01, ha="left", fontsize=13)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- 결과 지표 · 비교 · 속도
def _res(m):
    p = os.path.join(_md(m), "결과.json")
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None


def _all():
    return [(m, nm, c, _res(m)) for m, nm, c in MODELS if _res(m)]


def metrics():
    """모델별 결과를 나란히 — 판단용 표 + 막대그래프"""
    from IPython.display import HTML, display
    plt = _plt()
    A = _all()
    if not A:
        print("아직 평가 결과가 없습니다 (4 단계 끝나면 나옴)")
        return
    m0 = A[0][3]["mean"]
    labs = ["빠른 렌더\n그대로 확대", "바이큐빅 확대"] + [nm for _, nm, _, _ in A]
    ps = [m0["psnr_nn"], m0["psnr_bic"]] + [r["mean"]["psnr_net"] for _, _, _, r in A]
    ss = [m0["ssim_nn"], m0["ssim_bic"]] + [r["mean"]["ssim_net"] for _, _, _, r in A]
    cols = ["#5a6372", "#ffb23a"] + [c for _, _, c, _ in A]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.4))
    b = a1.bar(labs, ps, color=cols)
    a1.bar_label(b, fmt="%.2f dB", color="#eef3ff")
    a1.set_ylim(min(ps) - 2, max(ps) + 1.5)
    a1.set_title("PSNR (검증 프레임 평균, 높을수록 좋음)", loc="left")
    b = a2.bar(labs, ss, color=cols)
    a2.bar_label(b, fmt="%.4f", color="#eef3ff")
    a2.set_ylim(min(ss) - 0.02, min(1.0, max(ss) + 0.01))
    a2.set_title("SSIM (1 = 정답과 같음)", loc="left")
    plt.suptitle(f"모델 비교 — 검증 {A[0][3]['val']} 장 (학습에 안 쓴 같은 프레임) · {A[0][3]['gpu']}", x=0.01, ha="left", fontsize=13)
    plt.tight_layout()
    plt.show()
    th = "".join(f"<th>{nm}</th>" for _, nm, _, _ in A)
    def row(lab, f):
        return f"<tr><td>{lab}</td>" + "".join(f"<td>{f(r)}</td>" for _, _, _, r in A) + "</tr>"
    rows = [
        row("모델", lambda r: r.get("model_name", "")),
        row("파라미터 수", lambda r: f"{r['params'] / 1e6:.3f} M"),
        row("학습 시간 · 반복", lambda r: f"{r['minutes']:g} 분 · {r['iters']:,} 번"),
        row("검증 PSNR (바이큐빅 대비)", lambda r: f"<b>{r['mean']['psnr_net']:.2f} dB</b> ({r['mean']['psnr_net'] - r['mean']['psnr_bic']:+.2f})"),
        row("검증 SSIM (바이큐빅 대비)", lambda r: f"<b>{r['mean']['ssim_net']:.4f}</b> ({(r['mean']['ssim_net'] - r['mean']['ssim_bic']) * 100:+.2f} %p)"),
        row("1 장 변환 시간 (1080p)", lambda r: f"{r['mean']['infer_s'] * 1000:.0f} ms"),
    ]
    display(HTML(f"<h4>판단용 비교표</h4><table><tr><th>항목</th>{th}</tr>{''.join(rows)}</table>"
                 f"<p style='color:#9fb0cc'>바이큐빅 확대 기준: PSNR {m0['psnr_bic']:.2f} dB · SSIM {m0['ssim_bic']:.4f}</p>"))


def compare(k=3):
    plt = _plt()
    A = _all()
    if not A:
        print("아직 평가 결과가 없습니다")
        return
    names = [f["frame"] for f in A[0][3]["frames"]][:k]
    cols = [("1_빠른렌더_최근접", "빠른 렌더 그대로 확대", A[0][0]), ("2_바이큐빅", "바이큐빅 확대", A[0][0])]
    cols += [("3_학습모델", nm, m) for m, nm, _, _ in A]
    cols += [("4_정답_고화질", "정답 (고화질 렌더)", A[0][0])]
    fig, axs = plt.subplots(len(names), len(cols), figsize=(4.4 * len(cols), 2.9 * len(names)))
    axs = np.atleast_2d(axs)
    for r, n in enumerate(names):
        for c, (t, lab, m) in enumerate(cols):
            p = os.path.join(_md(m), "비교", f"{n}_{t}.png")
            if os.path.isfile(p):
                axs[r, c].imshow(_img(p))
            axs[r, c].set_title(lab + (f"  ·  {n}" if c == 0 else ""), fontsize=10, color="#7dffb2" if t == "3_학습모델" else "#eef3ff")
            axs[r, c].axis("off")
    plt.suptitle("세부 비교 — 검증 프레임에서 모서리가 가장 많은 부분 (같은 자리, 480×270)", x=0.01, ha="left", fontsize=13)
    plt.tight_layout()
    plt.show()


def speed():
    plt = _plt()
    A = [a for a in _all() if a[3].get("render_s") and "hq" in a[3]["render_s"]]
    if not A:
        print("렌더 시간 기록이 아직 없습니다")
        return
    hq, lq = A[0][3]["render_s"]["hq"], A[0][3]["render_s"]["lq"]
    fig, ax = plt.subplots(figsize=(12, 1.4 + 0.8 * len(A)))
    labels = ["고화질 렌더 (1080p · 64샘플)"] + [f"빠른 렌더 + {nm}" for _, nm, _, _ in A]
    ax.barh(labels[0], hq, color="#ffb23a")
    ax.text(hq, 0, f"  {hq:.1f} s", va="center")
    for i, (_, nm, c, r) in enumerate(A, 1):
        inf = r["mean"]["infer_s"]
        ax.barh(labels[i], lq, color="#3a6f8a")
        ax.barh(labels[i], inf, left=lq, color=c)
        ax.text(lq + inf, i, f"  {lq:.1f} s + 변환 {inf * 1000:.0f} ms  →  {hq / (lq + inf):.1f} 배 빠름", va="center")
    ax.set_xlim(0, hq * 1.6)
    ax.invert_yaxis()
    ax.set_xlabel("프레임 1 장 시간 (초, 중앙값)")
    ax.set_title("렌더 속도 — 엘리스 GPU", loc="left", fontsize=13)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- 영상 · 리포트
def _rel(path):
    """노트북 위치 기준 상대 주소 → 주피터 /files/ 경로 (엘리스 주소 앞부분이 달라도 동작)"""
    home = os.path.expanduser("~")
    rel = os.path.relpath(path, home)
    return "../" * (os.getcwd().replace(home, "").count("/") + 1) + "files/" + rel


def videos():
    from IPython.display import HTML, display
    vs = [os.path.join(OUT, n) for n in ("HEX6_클립_비교_확대_ESPCN_EDSR형.mp4", "HEX6_클립_ESPCN.mp4", "HEX6_클립_EDSR형.mp4", "HEX6_클립_단순확대.mp4")]
    shown = False
    for v in vs:
        if not os.path.isfile(v):
            continue
        shown = True
        mb = os.path.getsize(v) / 1e6
        src = "data:video/mp4;base64," + base64.b64encode(open(v, "rb").read()).decode() if mb < 40 else _rel(v)
        display(HTML(f"<h4>{os.path.basename(v)} · {mb:.1f} MB</h4><video src='{src}' controls loop style='width:100%;max-width:1200px;border-radius:8px'></video>"))
    if not shown:
        print("아직 영상이 없습니다 (5 단계 끝나면 나옴)")


def report():
    from IPython.display import HTML, display
    links = []
    for m, nm, _ in MODELS:
        p = os.path.join(_md(m), "학습_리포트.html")
        if os.path.isfile(p):
            links.append(f"<a href='{_rel(p)}' target='_blank' style='font-size:16px;margin-right:24px'>📄 {nm} 학습 리포트 새 탭으로 열기</a>")
    display(HTML(" ".join(links) if links else "아직 리포트가 없습니다"))
