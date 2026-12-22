#!/usr/bin/env bash
# HEX6 렌더 작업 전부 멈추기 (녹화 · 앱 서버 · 크롬 · Blender) — 새 터미널에서 실행
# 실행: bash ~/hex6_render/stop.sh
pkill -9 -f hex6_render.sh 2>/dev/null
pkill -9 -f rec_hex6.py 2>/dev/null
pkill -9 -f "server.py 876" 2>/dev/null
pkill -9 -f chrom 2>/dev/null
pkill -9 -f "blender -b" 2>/dev/null
sleep 1
LEFT=$(ps aux | grep -E "hex6_render.sh|rec_hex6|server.py 876|chrom|blender -b" | grep -v grep | wc -l)
if [ "$LEFT" -eq 0 ]; then echo "[HEX6] ✅ 모두 멈춤"; else echo "[HEX6] ⚠ 남은 프로그램 $LEFT 개:"; ps aux | grep -E "hex6_render.sh|rec_hex6|server.py 876|chrom|blender -b" | grep -v grep; fi
