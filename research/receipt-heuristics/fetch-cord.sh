#!/bin/sh
set -eu
d="${1:?output directory}"
mkdir -p "$d"
base=https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/7f0115a4b758a71d6473b8d085751692da2fef98/data
for f in train-00000-of-00004-b4aaeceff1d90ecb.parquet validation-00000-of-00001-cc3c5779fe22e8ca.parquet test-00000-of-00001-9c204eb3f4e11791.parquet; do
 curl -fL --max-time 180 --max-filesize 700000000 "$base/$f" -o "$d/$f"
done
(cd "$d"; sha256sum -c <<'EOF'
da3994eee1bf9bd3c57f0d53a72c3a6812c8696c5ba26245987949ddf73483cc  train-00000-of-00004-b4aaeceff1d90ecb.parquet
0d0f6dac11fdcc549de2746aa9f53136a3bc22a2a1aff2b0b847f7622ad60c15  validation-00000-of-00001-cc3c5779fe22e8ca.parquet
51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7  test-00000-of-00001-9c204eb3f4e11791.parquet
EOF
)
