#!/bin/sh
# Puts a finished video into docs/media/: a smaller mp4, its subtitles, and a silent moving preview for the README.
#   CRF=27 FPS=8 Q=42 sh demos/publish.sh avatar-3d       (smaller; the live page is fine without)
set -e
cd "$(dirname "$0")/.."
in="demos/$1/$1.mp4"; out="docs/media/$1"
ffmpeg -v error -y -i "$in" -c:v libx264 -preset slow -crf "${CRF:-24}" -pix_fmt yuv420p -c:a aac -b:a 96k -movflags +faststart "$out.mp4"
ffmpeg -v error -y -i "$in" -an -vf "fps=${FPS:-12},scale=960:-2:flags=lanczos" -c:v libwebp_anim -quality "${Q:-68}" -compression_level 6 -loop 0 "$out.webp"
cp "demos/$1/$1.srt" "$out.srt"
ls -la "$out".*
