#!/bin/sh
set -eu
out=${1:-sroie-data}
mkdir -p "$out"
ref=bffe40c26759f3376ec2b3ae9031dbba54cd587c
for split in train test; do
 curl -L --fail "https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/resolve/$ref/data/$split-00000-of-00001.parquet" -o "$out/$split.parquet"
done
(cd "$out" && sha256sum -c <<'EOF'
b18c16b4d8481e5e4537a1700e4616907fe4acd92d6362a7e430b0e866213887  train.parquet
04f8f31b45944cc6e6459a7a95c851a721fc93ffec0a5c29ece9ded734a684c2  test.parquet
EOF
)
