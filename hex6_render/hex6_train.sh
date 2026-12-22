#!/usr/bin/env bash
# HEX6 장면 전용 AI 모델 학습 REV 06 — 엘리스 주피터 터미널에서 실행
#
#   MODEL=edsr  bash ~/hex6_render/hex6_train.sh     1 회차: 학습 데이터 만들기 + EDSR형 학습 · 결과
#   MODEL=espcn bash ~/hex6_render/hex6_train.sh     2 회차: (데이터는 그대로 씀) ESPCN 학습 · 결과
#   → 두 모델이 같은 데이터로 따로 학습되고, 결과는 모델별 폴더에 따로 남음 (model_edsr · model_espcn)
#
#   1) 학습 데이터 녹화   : 영상 전체에서 고르게 N 장 (기본 48)
#   2) 고화질 렌더 (정답) : 1920×1080 · 64샘플
#   3) 빠른 렌더 (입력)   : 960×540 · 8샘플
#   4) GPU 학습 + 평가    : 빠른 렌더 → 고화질 신경망 · 검증 PSNR/SSIM · 학습_리포트.html
#   5) 하이라이트 클립     : 빠른 렌더 → 학습 모델 변환 → 자막 합성 mp4 + 나란히 비교 영상
#
# 바꿀 수 있는 값 (앞에 붙임): MODEL=edsr|espcn  N=48  MINUTES=15  CLIP_FROM=185  CLIP_SEC=10  CLIP_FPS=30  HQ_SAMPLES=64  LQ_SAMPLES=8
# 끊기면 같은 명령을 다시 실행 → 끝난 단계 · 프레임은 건너뜀.  다시 학습만: RETRAIN=1 · 멈추기: bash ~/hex6_render/stop.sh
set -u
KIT="$(cd "$(dirname "$0")" && pwd)"
OUTROOT="${OUTROOT:-$HOME/hex6_out}"
OUT="$OUTROOT/train"
MODEL="${MODEL:-edsr}"; N="${N:-48}"; MINUTES="${MINUTES:-15}"
case "$MODEL" in edsr) MNAME="EDSR형" ;; espcn) MNAME="ESPCN" ;; *) echo "[HEX6 학습] ❌ MODEL 은 edsr 또는 espcn"; exit 1 ;; esac
CLIP_FROM="${CLIP_FROM:-185}"; CLIP_SEC="${CLIP_SEC:-10}"; CLIP_FPS="${CLIP_FPS:-30}"
HQ_SAMPLES="${HQ_SAMPLES:-64}"; LQ_SAMPLES="${LQ_SAMPLES:-8}"
BLENDER="${BLENDER:-$HOME/blender}"
say(){ echo "[HEX6 학습] $*"; }
die(){ echo "[HEX6 학습] ❌ $*"; exit 1; }
T0=$(date +%s)
el(){ echo "$(( ($(date +%s) - T0) / 60 )) 분"; }

APP="${APP:-$HOME/hex6/HEX6_Studio}"
[ -f "$APP/EFEM_HEX6/studio/server.py" ] || die "HEX6_Studio 를 찾지 못함 ($APP) — APP=폴더 를 앞에 붙이세요"
[ -x "$BLENDER" ] || die "Blender 가 없음 — bash ~/hex6_render/setup_render.sh"
mkdir -p "$OUT"
render(){ "$BLENDER" -b --python "$KIT/render_hex6.py" -- --rec "$1" --out "$2" --samples "$3" --scale "$4" --app "$APP" 2>&1 | grep --line-buffered -E '^\[렌더\]|Error|error:' || true; }

say "모델: $MNAME (MODEL=$MODEL) · 결과 폴더: $OUT/model_$MODEL"

# ---- 0) PyTorch (GPU) ----
say "0/5 PyTorch · GPU 확인"
if ! python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  say "PyTorch (GPU) 가 없어 설치합니다 — 처음 한 번, 몇 분"
  pip install -q torch pillow numpy || die "PyTorch 설치 실패"
fi
python3 -c "import torch; print('[HEX6 학습] PyTorch', torch.__version__, '·', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU 없음')"

# ---- 1) 학습 데이터 녹화 ----
if [ -f "$OUT/rec/meta.json" ]; then say "1/5 학습 데이터 녹화: 이미 있음 → 건너뜀"
else
  AT=$(python3 -c "import numpy as np; print(','.join(f'{t:.2f}' for t in np.linspace(6, 308, $N)))")
  say "1/5 학습 데이터 녹화 — 영상 전체에서 고르게 $N 장"
  python3 "$KIT/rec_hex6.py" --app "$APP" --out "$OUT/rec" --at "$AT" --no-overlay || die "녹화 실패"
fi

# ---- 2) 고화질 렌더 (정답) · 3) 빠른 렌더 (입력) ----
say "2/5 고화질 렌더 (정답) — 1920×1080 · ${HQ_SAMPLES}샘플 · $N 장  [$(el)]"
render "$OUT/rec" "$OUT/render_hq" "$HQ_SAMPLES" 100
say "3/5 빠른 렌더 (입력) — 960×540 · ${LQ_SAMPLES}샘플 · $N 장  [$(el)]"
render "$OUT/rec" "$OUT/render_lq" "$LQ_SAMPLES" 50
NH=$(ls "$OUT/render_hq"/r_*.png 2>/dev/null | wc -l); NL=$(ls "$OUT/render_lq"/r_*.png 2>/dev/null | wc -l)
[ "$NH" -ge "$N" ] && [ "$NL" -ge "$N" ] || die "렌더가 덜 끝남 (고화질 $NH · 빠른 $NL / $N) — 같은 명령을 다시 실행하면 이어서 함"

# ---- 4) GPU 학습 + 평가 ----
MD="$OUT/model_$MODEL"
if [ -f "$MD/model.pt" ] && [ -z "${RETRAIN:-}" ]; then say "4/5 학습 ($MNAME): 이미 있음 → 건너뜀 (다시 하려면 RETRAIN=1)"
else
  say "4/5 GPU 학습 ($MNAME) — ${MINUTES} 분  [$(el)]"
  ( cd "$KIT" && python3 train_sr.py --model "$MODEL" --lq "$OUT/render_lq" --hq "$OUT/render_hq" --out "$MD" --minutes "$MINUTES" \
      --times "$OUT/render_lq,$OUT/render_hq" ) || die "학습 실패"
fi

# ---- 5) 하이라이트 클립 ----
CLIP_TO=$(python3 -c "print($CLIP_FROM + $CLIP_SEC)")
say "5/5 하이라이트 클립 ($MNAME) — ${CLIP_FROM}~${CLIP_TO} s · ${CLIP_FPS} fps  [$(el)]"
if [ ! -f "$OUT/clip_rec/meta.json" ]; then
  python3 "$KIT/rec_hex6.py" --app "$APP" --out "$OUT/clip_rec" --fps "$CLIP_FPS" --from "$CLIP_FROM" --to "$CLIP_TO" || die "클립 녹화 실패"
fi
render "$OUT/clip_rec" "$OUT/clip_lq" "$LQ_SAMPLES" 50          # 빠른 렌더는 두 모델이 같이 씀 (두 번째부터는 건너뜀)
( cd "$KIT" && python3 apply_sr.py --model "$MD/model.pt" --in "$OUT/clip_lq" --out "$OUT/clip_sr_$MODEL" ) || die "변환 실패"
python3 "$KIT/compose_hex6.py" --rec "$OUT/clip_rec" --render "$OUT/clip_sr_$MODEL" --mp4 "$OUTROOT/HEX6_클립_${MNAME}.mp4" --speed || die "합성 실패"
[ -f "$OUTROOT/HEX6_클립_단순확대.mp4" ] || python3 "$KIT/compose_hex6.py" --rec "$OUT/clip_rec" --render "$OUT/clip_lq" --mp4 "$OUTROOT/HEX6_클립_단순확대.mp4" --speed
if [ -f "$OUTROOT/HEX6_클립_EDSR형.mp4" ] && [ -f "$OUTROOT/HEX6_클립_ESPCN.mp4" ]; then
  ffmpeg -y -loglevel error -i "$OUTROOT/HEX6_클립_단순확대.mp4" -i "$OUTROOT/HEX6_클립_ESPCN.mp4" -i "$OUTROOT/HEX6_클립_EDSR형.mp4" \
    -filter_complex "[0:v]scale=640:360[a];[1:v]scale=640:360[b];[2:v]scale=640:360[c];[a][b][c]hstack=inputs=3" \
    -c:v libx264 -crf 18 -pix_fmt yuv420p "$OUTROOT/HEX6_클립_비교_확대_ESPCN_EDSR형.mp4" && say "3 개 비교 영상: $OUTROOT/HEX6_클립_비교_확대_ESPCN_EDSR형.mp4"
fi

say "✅ 끝 ($(el))"
say "리포트 : $MD/학습_리포트.html   (주피터 파일 목록에서 클릭)"
say "영상   : $OUTROOT/HEX6_클립_${MNAME}.mp4"
[ "$MODEL" = edsr ] && [ ! -f "$OUT/model_espcn/model.pt" ] && say "다음: MODEL=espcn 으로 한 번 더 돌리면 두 번째 모델 (ESPCN) 이 같은 데이터로 학습됨"
