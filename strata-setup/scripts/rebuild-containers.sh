#!/bin/bash
# Rebuild the self-contained Strata container images from scratch.
# Survives a /tmp wipe; uses persistent repo state only.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== 1/3: base strata-sycl-dev image ==="
podman build -t localhost/strata-sycl-dev:latest -f Dockerfile .

WORK=/tmp/strata-build
rm -rf "$WORK"; mkdir -p "$WORK"
stage() {
  # $1 src dir, $2 stage name
  local src="$ROOT/$1" dst="$WORK/$2"
  rm -rf "$dst"; mkdir -p "$dst"
  rsync -a \
    --include='/build-sycl-aot/' --include='/build-sycl-aot/**' \
    --exclude='.git' --exclude='.venv' --exclude='__pycache__' --exclude='*.pyc' --exclude='*.log' \
    --exclude='build*/' --exclude='sycl/build*/' --exclude='test_build/' --exclude='pack/' --exclude='packs/' \
    --exclude='swift-iq3_xxs-pack/' --exclude='models/' --exclude='Strata-data/' --exclude='bench/results/' \
    --exclude='third_party/' \
    "$src/" "$dst/"
  rm -rf "$dst/build-sycl-aot"; mkdir -p "$dst/build-sycl-aot"
  cp "$src/build-sycl-aot/strata" "$dst/build-sycl-aot/strata"
  rm -f "$dst/.dockerignore" "$dst/bin/strata"
}

# One source tree (branch 2xb580 of competitiveNN/Strata) builds the single image.
echo "=== 2/3: stage strata-src ==="
stage strata-src pkg-old
mkdir -p "$WORK/pkg-old/sycl/serve"
cp "$ROOT/strata-src/sycl/serve/strata-sycl-direct.sh" "$WORK/pkg-old/sycl/serve/strata-sycl-direct.sh"
chmod +x "$WORK/pkg-old/sycl/serve/strata-sycl-direct.sh"

CF_OLD="$WORK/Containerfile.pkg-old"
cat > "$CF_OLD" << 'EOF'
FROM localhost/strata-sycl-dev:latest
COPY . /work/strata-src
WORKDIR /work/strata-src
RUN chmod +x /work/strata-src/build-sycl-aot/strata
ENV STRATA_CONFIG=/work/strata-src/strata-swift-iq3_xxs-2gpu-clean.json STRATA_PORT=8081
ENTRYPOINT ["/usr/bin/tini", "--", "/bin/bash"]
CMD ["-c", "cd /work/strata-src && exec python3 sycl/serve/server_intel.py --engine strata --config ${STRATA_CONFIG} --port ${STRATA_PORT}"]
EOF
echo "=== 3/3: build image ==="
cd "$WORK/pkg-old"  && podman build -t localhost/strata-old:latest  -f "$CF_OLD"  .

echo "DONE: image built"
podman images | grep -i strata
