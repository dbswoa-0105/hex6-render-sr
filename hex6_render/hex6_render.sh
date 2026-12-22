#!/usr/bin/env bash
# HEX6 영상 렌더 키트 REV 06 — 엘리스 주피터 터미널에서 실행
#
#   bash ~/hex6_render/hex6_render.sh stills          정지 화면 11 장 (장면마다) + 앱 화면 비교 → 재질 · 조명 확인용
#   bash ~/hex6_render/hex6_render.sh scene 7         장면 하나 영상 (1 ~ 10)
#   bash ~/hex6_render/hex6_render.sh full            전체 영상 (약 5 분 14 초)
#
# 바꿀 수 있는 값 (앞에 붙여서 실행): SAMPLES=64 FPS=30 SCALE=100 SPEED="2"
#   예) SAMPLES=32 bash ~/hex6_render/hex6_render.sh scene 7
# 오래 걸리는 작업 (full) 은 창을 닫아도 계속 돌게:
#   nohup bash ~/hex6_render/hex6_render.sh full > ~/hex6_out/full.log 2>&1 &
#   tail -f ~/hex6_out/full.log          (보기 · Ctrl+C 로 보기만 끝냄)
# 중간에 끊기면 같은 명령을 다시 실행 → 이미 렌더한 프레임은 건너뜀 (녹화는 처음부터 다시 하지 않음)
set -u
KIT="$(cd "$(dirname "$0")" && pwd)"
OUTROOT="${OUTROOT:-$HOME/hex6_out}"
SAMPLES="${SAMPLES:-64}"
FPS="${FPS:-30}"
SCALE="${SCALE:-100}"
SPEED="${SPEED:-2}"
BLENDER="${BLENDER:-$HOME/blender}"
STILLS="10,35,70,100,113,130,160,200,240,280,305"

say(){ echo "[HEX6] $*"; }
die(){ echo "[HEX6] ❌ $*"; exit 1; }

# ---- 앱 위치 찾기 (압축 푼 HEX6_Studio) ----
APP="${APP:-}"
if [ -z "$APP" ]; then
  for c in "$HOME/hex6/HEX6_Studio" "$HOME/HEX6_Studio" $(find "$HOME" -maxdepth 4 -path '*EFEM_HEX6/studio/server.py' 2>/dev/null | sed 's#/EFEM_HEX6/studio/server.py##' | head -1); do
    if [ -f "$c/EFEM_HEX6/studio/server.py" ]; then APP="$c"; break; fi
  done
fi
[ -n "$APP" ] || die "HEX6_Studio 폴더를 찾지 못함 — APP=폴더경로 를 앞에 붙여 실행하세요"
[ -x "$BLENDER" ] || die "Blender 가 없음 ($BLENDER) — 먼저 bash ~/setup_render.sh"
command -v ffmpeg >/dev/null || die "ffmpeg 이 없음 — 먼저 bash ~/setup_render.sh"
python3 -c "import playwright" 2>/dev/null || die "playwright 가 없음 — 먼저 bash ~/setup_render.sh"

MODE="${1:-}"
case "$MODE" in
  stills) NAME="stills"; REC_ARGS=(--at "$STILLS" --ref) ;;
  scene)  [ -n "${2:-}" ] || die "장면 번호를 주세요 (1 ~ 10)"; NAME="scene$2"; REC_ARGS=(--fps "$FPS" --scene "$2") ;;
  full)   NAME="full"; REC_ARGS=(--fps "$FPS") ;;
  *) sed -n '2,15p' "$0"; exit 1 ;;
esac

REC="$OUTROOT/rec_$NAME"
REN="$OUTROOT/render_$NAME"
mkdir -p "$OUTROOT"
say "앱: $APP"
say "작업: $NAME · 샘플 $SAMPLES · 해상도 ${SCALE}% · $( [ "$MODE" = stills ] && echo '정지 화면' || echo "${FPS} fps")"
T0=$(date +%s)

# ---- 1) 녹화 (이미 끝난 녹화가 있으면 그대로 씀) ----
if [ -f "$REC/meta.json" ] && [ -z "${REREC:-}" ]; then
  say "1/3 녹화: 이미 있음 → 건너뜀 ($REC) · 다시 녹화하려면 REREC=1 을 앞에 붙이세요"
else
  say "1/3 녹화 (앱 → 형상 · 위치 · 카메라 · 글자 화면)"
  python3 "$KIT/rec_hex6.py" --app "$APP" --out "$REC" "${REC_ARGS[@]}" || die "녹화 실패"
fi

# ---- 2) Blender 렌더 (GPU) ----
say "2/3 Blender 렌더 (Cycles GPU + AI 노이즈 제거)"
RULES=()
[ -f "$KIT/materials_rules.json" ] && RULES=(--rules "$KIT/materials_rules.json")
"$BLENDER" -b --python "$KIT/render_hex6.py" -- --rec "$REC" --out "$REN" --samples "$SAMPLES" --scale "$SCALE" --app "$APP" "${RULES[@]}" 2>&1 \
  | grep --line-buffered -E '^\[렌더\]|Error|error:' || true
N_REC=$(wc -l < "$REC/frames.jsonl")
N_REN=$(ls "$REN"/r_*.png 2>/dev/null | wc -l)
[ "$N_REN" -ge "$N_REC" ] || die "렌더가 덜 끝남 ($N_REN / $N_REC) — 같은 명령을 다시 실행하면 이어서 함"

# ---- 3) 합성 ----
say "3/3 합성 (3D + 자막 · 축 값)"
if [ "$MODE" = stills ]; then
  python3 "$KIT/compose_hex6.py" --rec "$REC" --render "$REN" --stills "$OUTROOT/정지화면" || die "합성 실패"
  RESULT="$OUTROOT/정지화면/정지화면_모음.jpg"
else
  DST="$OUTROOT/HEX6_EFEM_영상_${NAME}.mp4"
  python3 "$KIT/compose_hex6.py" --rec "$REC" --render "$REN" --mp4 "$DST" --speed $SPEED || die "합성 실패"
  RESULT="$DST"
fi
say "✅ 끝: $RESULT ($(( ($(date +%s) - T0) / 60 )) 분)"
say "주피터 파일 목록에서 hex6_out 폴더로 들어가 파일을 체크 → Download"
