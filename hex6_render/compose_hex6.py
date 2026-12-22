"""HEX6 영상 합성 — Blender 렌더 (3D) 위에 앱 글자 화면 (자막 · 축 값 · 장면 칩) 을 얹어 정지 화면 / mp4 로 만듦 (ffmpeg).

정지 화면:  python3 compose_hex6.py --rec ~/rec/stills --render ~/render/stills --stills ~/out/stills
영상:       python3 compose_hex6.py --rec ~/rec/s3 --render ~/render/s3 --mp4 ~/out/HEX6_EFEM_영상.mp4 [--speed 2]
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys


def log(msg):
    print(f"[합성] {msg}", flush=True)


def run(cmd):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        raise SystemExit(f"ffmpeg 실패 (코드 {r.returncode})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--render", required=True)
    ap.add_argument("--stills", default=None, help="정지 화면 결과 폴더")
    ap.add_argument("--mp4", default=None, help="영상 결과 파일")
    ap.add_argument("--speed", type=float, nargs="*", default=[], help="배속본도 만듦 (예: 2 4)")
    ap.add_argument("--crf", type=int, default=16, help="화질 (낮을수록 좋음, 16 ≈ 거의 무손실)")
    a = ap.parse_args()
    rec, ren = os.path.expanduser(a.rec), os.path.expanduser(a.render)
    meta = json.load(open(os.path.join(rec, "meta.json"), encoding="utf-8"))
    fps = meta["fps"]
    rs = sorted(glob.glob(os.path.join(ren, "r_*.png")))
    if not rs:
        raise SystemExit(f"렌더 결과가 없음: {ren}")
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg 이 없음 (setup_render.sh 를 먼저 실행)")
    flt = "[0:v]scale=1920:1080:flags=lanczos[b];[1:v]format=rgba[o];[b][o]overlay=0:0"

    if a.stills:
        out = os.path.expanduser(a.stills)
        os.makedirs(out, exist_ok=True)
        for p in rs:
            i = int(os.path.basename(p)[2:8])
            ov = os.path.join(rec, "ov", f"{i:06d}.png")
            dst = os.path.join(out, f"정지화면_{i + 1:02d}.png")
            if os.path.isfile(ov):
                run(["ffmpeg", "-y", "-loglevel", "error", "-i", p, "-i", ov, "-filter_complex", flt, dst])
            else:
                run(["ffmpeg", "-y", "-loglevel", "error", "-i", p, "-vf", "scale=1920:1080:flags=lanczos", dst])
            ref = os.path.join(rec, "ref", f"{i:06d}.jpg")     # 앱 화면과 나란히 (위 = 앱 WebGL, 아래 = Blender)
            if os.path.isfile(ref) and os.path.isfile(ov):
                cmp_ = os.path.join(out, f"비교_{i + 1:02d}.jpg")
                run(["ffmpeg", "-y", "-loglevel", "error", "-i", ref, "-i", ov, "-i", dst, "-filter_complex",
                     "[0:v]scale=1920:1080[a];[1:v]format=rgba[o];[a][o]overlay[ao];[ao][2:v]vstack,scale=1280:-2", "-q:v", "3", cmp_])
        n = len(rs)
        cols = 2 if n > 1 else 1
        rows = (n + cols - 1) // cols
        run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "1", "-i", os.path.join(out, "정지화면_%02d.png"), "-start_number", "1",
             "-vf", f"scale=960:-2,tile={cols}x{rows}:padding=6:color=black", "-frames:v", "1", "-q:v", "3", os.path.join(out, "정지화면_모음.jpg")])
        log(f"정지 화면 {n} 장 → {out} (정지화면_모음.jpg · 비교_NN.jpg = 위 앱 / 아래 Blender)")

    if a.mp4:
        dst = os.path.expanduser(a.mp4)
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        first = int(os.path.basename(rs[0])[2:8])
        if len(rs) != int(os.path.basename(rs[-1])[2:8]) - first + 1:
            log("⚠ 렌더 프레임 번호가 중간에 빠져 있음 — 빠진 곳은 앞 프레임이 이어 보임")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-start_number", str(first), "-i", os.path.join(ren, "r_%06d.png"),
               "-framerate", f"{fps:g}", "-start_number", str(first), "-i", os.path.join(rec, "ov", "%06d.png"),
               "-filter_complex", flt + ",format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf),
               "-r", f"{fps:g}", "-movflags", "+faststart", dst]
        log(f"mp4 만드는 중: 프레임 {len(rs)} 개 · {fps:g} fps")
        run(cmd)
        log(f"완료: {dst}")
        for sp in a.speed:
            d2 = os.path.splitext(dst)[0] + f"_{sp:g}배속.mp4"
            run(["ffmpeg", "-y", "-loglevel", "error", "-i", dst, "-vf", f"setpts=PTS/{sp:g}", "-r", f"{fps:g}", "-c:v", "libx264", "-preset", "slow",
                 "-crf", str(a.crf), "-movflags", "+faststart", d2])
            log(f"배속본: {d2}")


if __name__ == "__main__":
    main()
