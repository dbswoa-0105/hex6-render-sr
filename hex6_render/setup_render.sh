#!/usr/bin/env bash
# HEX6 영상 렌더 환경 설치 (엘리스 주피터, 처음 1회) — 다시 실행해도 안전 (이미 있는 것은 건너뜀)
# 실행: bash ~/setup_render.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
LOG=~/setup_render.log
exec > >(tee -a "$LOG") 2>&1
step(){ echo; echo "▶ $1"; }
ok(){ echo "  ✅ $1"; }
ng(){ echo "  ❌ $1"; }
echo "===== HEX6 렌더 환경 설치 시작: $(date '+%F %T') ====="

step "1/4 시스템 패키지 (ffmpeg · 한글 폰트 · Blender 실행 라이브러리)"
sudo apt-get update -qq >/dev/null 2>&1
if sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg fonts-noto-cjk xz-utils \
     libxrender1 libxi6 libxkbcommon0 libsm6 libgl1 libxxf86vm1 libxfixes3 libegl1 >/dev/null 2>&1; then
  ok "설치 완료 (ffmpeg $(ffmpeg -version 2>/dev/null | head -1 | awk '{print $3}'))"
else
  ng "패키지 설치 실패 — 기록: $LOG"
fi

step "2/4 Blender 5.2 LTS"
if [ -x ~/blender ] && ~/blender -b --version >/dev/null 2>&1; then
  ok "이미 있음: $(~/blender -b --version 2>/dev/null | head -1)"
else
  VER=$(curl -s https://download.blender.org/release/Blender5.2/ | grep -o 'blender-5\.2\.[0-9]*-linux-x64\.tar\.xz' | sort -V | tail -1)
  if [ -z "$VER" ]; then ng "Blender 다운로드 목록을 읽지 못함 (인터넷 확인)"; exit 1; fi
  echo "  받는 파일: $VER (수백 MB, 잠시 기다리세요)"
  if ! curl -L --fail -s -o ~/"$VER" "https://download.blender.org/release/Blender5.2/$VER"; then ng "다운로드 실패"; exit 1; fi
  mkdir -p ~/apps && tar -xf ~/"$VER" -C ~/apps && rm -f ~/"$VER"
  ln -sf ~/apps/"${VER%.tar.xz}"/blender ~/blender
  if ~/blender -b --version >/dev/null 2>&1; then ok "설치: $(~/blender -b --version 2>/dev/null | head -1)"; else ng "Blender 실행 실패 — 기록: $LOG"; exit 1; fi
fi

step "3/4 파이썬 패키지 (playwright · trimesh) + 화면 없는 크롬"
if pip install -q playwright trimesh numpy openpyxl >/dev/null 2>&1 && python3 -m playwright install --with-deps chromium >/dev/null 2>&1; then
  ok "설치 완료"
else
  ng "설치 실패 — 기록: $LOG"
fi

step "4/4 GPU 렌더 테스트 (1920x1080, 256 샘플) — 1~2분"
if [ -f "$HERE/gpu_test.py" ]; then
  ~/blender -b --factory-startup --python "$HERE/gpu_test.py" 2>&1 | grep '\[테스트\]' || ng "테스트 결과 없음 — 기록: $LOG"
else
  ng "gpu_test.py 가 같은 폴더에 없음 (함께 Upload 하세요)"
fi
echo
echo "===== 끝: $(date '+%F %T') — 전체 기록: $LOG ====="
