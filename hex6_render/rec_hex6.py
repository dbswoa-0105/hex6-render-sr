"""HEX6 Studio 영상 녹화 (Blender 렌더용 데이터 뽑기) REV 06 — 엘리스 주피터에서 실행.

하는 일
  1) HEX6 Studio 서버 (studio/server.py) 를 띄움 (앱 파일은 고치지 않음)
  2) 화면 없는 크롬으로 앱을 열고 rec_inject.js 를 넣음
  3) 앱의 '고화질 영상' 과 같은 방식으로 1/fps 씩 시간을 넘기며 프레임마다 저장
       - 형상 (처음 나올 때 한 번) · 노드 행렬 · 보임 · 재질 상태 · 카메라 (바뀐 것만)
       - 글자 화면 (자막 · 축 값 · 장면 칩) 투명 PNG
  4) 결과 폴더 → render_hex6.py (Blender) 가 읽음

실행 예
  python3 rec_hex6.py --app ~/hex6/HEX6_Studio --out ~/rec/stills --at 10,35,70,100,130,160,200,240,280,305
  python3 rec_hex6.py --app ~/hex6/HEX6_Studio --out ~/rec/full --fps 30            # 전체
  python3 rec_hex6.py --app ~/hex6/HEX6_Studio --out ~/rec/s3 --fps 30 --scene 3   # 장면 하나 (1 부터)
"""
import argparse
import base64
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def log(msg):
    print(f"[녹화] {msg}", flush=True)


def find_studio(app):
    for c in (os.path.join(app, "EFEM_HEX6", "studio"), os.path.join(app, "studio"), app):
        if os.path.isfile(os.path.join(c, "server.py")) and os.path.isdir(os.path.join(c, "web")):
            return os.path.abspath(c)
    raise SystemExit(f"HEX6 Studio 를 찾지 못함: {app} (EFEM_HEX6/studio/server.py 가 있는 폴더를 지정하세요)")


def start_server(studio, port):
    log(f"HEX6 Studio 서버 시작 (포트 {port})")
    p = subprocess.Popen([sys.executable, "server.py", str(port), "--no-browser"], cwd=studio,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    url = f"http://127.0.0.1:{port}/"
    for _ in range(120):
        if p.poll() is not None:
            out = p.stdout.read().decode("utf-8", "replace")[-2000:]
            raise SystemExit(f"서버가 바로 꺼짐:\n{out}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    log("서버 준비 완료")
                    return p
        except Exception:
            time.sleep(1)
    raise SystemExit("서버가 120 초 안에 뜨지 않음")


def stop_server(p):
    if p and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)   # ATM Studio 자식 프로세스까지 같이 끔
            p.wait(10)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser(description="HEX6 Studio 영상 → Blender 렌더용 데이터")
    ap.add_argument("--app", required=True, help="압축 푼 HEX6_Studio 폴더")
    ap.add_argument("--out", required=True, help="결과 폴더 (있으면 지우고 새로 만듦)")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--from", dest="t0", type=float, default=None, help="시작 s")
    ap.add_argument("--to", dest="t1", type=float, default=None, help="끝 s")
    ap.add_argument("--scene", type=int, default=None, help="장면 번호 하나만 (1 부터)")
    ap.add_argument("--at", default=None, help="정지 화면 시각 목록 s (쉼표) — 시각마다 카메라를 바로 맞춤")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--chrome", default=None, help="크롬 실행 파일 (기본: playwright 크롬)")
    ap.add_argument("--no-overlay", action="store_true", help="글자 화면 PNG 안 뽑음")
    ap.add_argument("--ref", action="store_true", help="비교용 앱 화면 (WebGL) 도 저장 — 정지 화면 확인용, 느림")
    a = ap.parse_args()

    studio = find_studio(os.path.expanduser(a.app))
    out = os.path.expanduser(a.out)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "geoms"))
    os.makedirs(os.path.join(out, "ov"))

    from playwright.sync_api import sync_playwright

    srv = start_server(studio, a.port)
    t_start = time.time()
    try:
        with sync_playwright() as pw:
            args = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--disable-gpu-sandbox",
                    "--font-render-hinting=none", "--lang=ko-KR"]
            # 크롬: '헤드리스 셸' (기본) 은 3D 를 CPU 코어 1 개로 그려 매우 느림 → 전체 크롬 (channel=chromium, GPU 프로세스 따로 · 여러 코어) 을 먼저 씀
            br = None
            if a.chrome:
                br = pw.chromium.launch(headless=True, args=args, executable_path=a.chrome)
            else:
                try:
                    br = pw.chromium.launch(headless=True, args=args, channel="chromium")
                    log("크롬: 전체 크롬 (새 헤드리스)")
                except Exception as e:
                    log(f"전체 크롬을 못 띄움 → 헤드리스 셸로 (느릴 수 있음): {str(e)[:120]}")
                    br = pw.chromium.launch(headless=True, args=args)
            pg = br.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1, locale="ko-KR")
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)[:300]))
            pg.on("console", lambda m: print("[앱] " + m.text[6:], flush=True) if m.text.startswith("[REC] ") else None)
            pg.set_default_timeout(600000)
            log("앱 여는 중 (메시 불러오기 · 사이클 계산)")
            pg.goto(f"http://127.0.0.1:{a.port}/", wait_until="load", timeout=300000)
            for i in range(300):
                ok = pg.evaluate("() => !!(window.HEX && HEX.film && HEX.V && HEX.V.meshes && HEX.V.meshes.length && HEX.PL && HEX.PL.P)")
                if ok:
                    break
                time.sleep(1)
            else:
                raise SystemExit("앱이 준비되지 않음: " + " / ".join(errs[-5:]))
            log(f"앱 준비 완료 ({i} s) · 메시 {pg.evaluate('() => HEX.V.meshes.length')} 개")
            pg.add_script_tag(path=os.path.join(HERE, "rec_inject.js"))
            log("영상 모드 준비 (6 단계 — 단계마다 [앱] 줄이 나옴)")
            info = pg.evaluate("""() => Promise.race([REC.init({W:1920, H:1080}),
                new Promise((_, rej) => setTimeout(() => rej(new Error('영상 모드 준비가 10 분 안에 안 끝남')), 600000))])""")
            for _ in range(120):   # LPM 3D (작은 창 · LPM 장면) 이 불러와질 때까지
                if pg.evaluate("() => !!(REC.R.LS && REC.R.LS.scene)"):
                    break
                time.sleep(1)
            else:
                log("⚠ LPM 3D 를 찾지 못함 — LPM 장면은 빈 화면이 됨")
            total = info["total"]
            scenes = info["scenes"]

            # 녹화할 시각 목록
            if a.at:
                times = [float(x) for x in a.at.split(",") if x.strip()]
                snaps = [True] * len(times)
            else:
                t0, t1 = 0.0, total
                if a.scene:
                    k = a.scene - 1
                    if not 0 <= k < len(scenes):
                        raise SystemExit(f"장면 번호는 1 ~ {len(scenes)}")
                    t0 = sum(s["dur"] for s in scenes[:k])
                    t1 = t0 + scenes[k]["dur"]
                if a.t0 is not None:
                    t0 = a.t0
                if a.t1 is not None:
                    t1 = a.t1
                n = max(1, int(round((t1 - t0) * a.fps)))
                times = [t0 + i / a.fps for i in range(n)]
                snaps = [i == 0 for i in range(n)]
            n = len(times)
            log(f"전체 길이 {total:.1f} s · 장면 {len(scenes)} 개 · 이번에 뽑을 프레임 {n} 개 ({'정지 화면' if a.at else f'{a.fps:g} fps'})")

            mats = {}
            nodes = []
            fj = open(os.path.join(out, "frames.jsonl"), "w", encoding="utf-8")
            tl = time.time()
            for i, (ft, sn) in enumerate(zip(times, snaps)):
                r = pg.evaluate("([ft, dt, sn, ov, rf]) => REC.step(ft, dt, sn, {overlay: ov, ref: rf})", [ft, 1.0 / a.fps, sn, not a.no_overlay, a.ref])
                ng_ = r.pop("newGeoms")
                if ng_:
                    tg = time.time()
                    for b in range(0, len(ng_), 40):
                        for g in pg.evaluate("(gids) => REC.geoms(gids)", ng_[b:b + 40]):
                            arr = {"pos": np.frombuffer(base64.b64decode(g["pos"]), np.float32)}
                            for k, dt_ in (("nrm", np.float32), ("idx", np.uint32), ("uv", np.float32), ("col", np.float32)):
                                if g.get(k):
                                    arr[k] = np.frombuffer(base64.b64decode(g[k]), dt_)
                            np.savez(os.path.join(out, "geoms", f"g{g['gid']:05d}.npz"), **arr)
                    log(f"형상 {len(ng_)} 개 저장 ({time.time() - tg:.1f} s)")
                for mid, st in r.pop("newMats"):
                    mats[mid] = st
                nodes.extend(r["add"])
                ov = r.pop("ov")
                if ov:
                    name = f"ov/{i:06d}.png"
                    with open(os.path.join(out, name), "wb") as f:
                        f.write(base64.b64decode(ov.split(",", 1)[1]))
                    r["ov"] = name
                rf = r.pop("ref", None)
                if rf:
                    os.makedirs(os.path.join(out, "ref"), exist_ok=True)
                    with open(os.path.join(out, "ref", f"{i:06d}.jpg"), "wb") as f:
                        f.write(base64.b64decode(rf.split(",", 1)[1]))
                r["i"] = i
                fj.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
                if i == 0 or (i + 1) % 30 == 0 or i == n - 1:
                    el = time.time() - tl
                    per = el / (i + 1)
                    log(f"프레임 {i + 1}/{n} · t={ft:.2f} s · {per:.2f} s/프레임 · 남은 약 {per * (n - i - 1) / 60:.1f} 분")
            fj.close()
            with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
                json.dump({"fps": a.fps, "W": 1920, "H": 1080, "stills": bool(a.at), "times": times, "total": total, "scenes": scenes,
                           "nodes": nodes, "mats": mats, "env": pg.evaluate("() => REC.ENV"), "three": info.get("three"),
                           "made": time.strftime("%Y-%m-%d %H:%M:%S")}, f, ensure_ascii=False)
            if errs:
                log("앱 경고 (참고): " + " / ".join(errs[-3:]))
            br.close()
    finally:
        stop_server(srv)
    ng = len(os.listdir(os.path.join(out, "geoms")))
    log(f"완료: {out} · 프레임 {n} · 형상 {ng} 개 · {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
