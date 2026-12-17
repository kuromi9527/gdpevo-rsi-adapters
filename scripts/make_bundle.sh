#!/usr/bin/env bash
# Build an offline install bundle (Node.js + one harness CLI) for the GDPEVO task containers.
#   make_bundle.sh <claude-code|pi|dsh> <cli-version> [node-version]
# Output: /data/plugin-harness/rsi-exp/bundles/<harness>-<cli-version>-node-<node>-linux-x64.tar.gz
# The archive unpacks to /opt/rsi-harness/{node,cli}/... inside the container.
set -euo pipefail
HARNESS=${1:?harness}; CLI_VERSION=${2:?cli version}; NODE_VERSION=${3:-24.18.0}
case "$HARNESS" in
  claude-code) PKG=@anthropic-ai/claude-code; SCRIPTS=1 ;;
  pi)          PKG=@earendil-works/pi-coding-agent; SCRIPTS=0 ;;
  dsh)         PKG=@deepseek-ai/dsh; SCRIPTS=0 ;;
  codex)       PKG=@openai/codex; SCRIPTS=0 ;;
  penguin)     PKG=@prismshadow/penguin-cli; SCRIPTS=0 ;;
  *) echo "unknown harness $HARNESS" >&2; exit 2 ;;
esac
ROOT="${RSI_BUNDLES_DIR:-${RSI_EXP_DIR:-$(pwd)}/bundles}"
mkdir -p "$ROOT"
OUT="$ROOT/$HARNESS-$CLI_VERSION-node-$NODE_VERSION-linux-x64.tar.gz"
[ -s "$OUT" ] && { echo "exists: $OUT"; exit 0; }
WORK=$(mktemp -d "$ROOT/.build-$HARNESS-XXXX"); trap 'rm -rf "$WORK"' EXIT
STAGE="$WORK/opt/rsi-harness"; mkdir -p "$STAGE"
NODE_TGZ="$ROOT/node-v$NODE_VERSION-linux-x64.tar.xz"
if [ ! -s "$NODE_TGZ" ]; then
  curl -fsSL -o "$NODE_TGZ.part" "https://nodejs.org/dist/v$NODE_VERSION/node-v$NODE_VERSION-linux-x64.tar.xz"
  curl -fsSL "https://nodejs.org/dist/v$NODE_VERSION/SHASUMS256.txt" | grep " node-v$NODE_VERSION-linux-x64.tar.xz\$" | awk '{print $1"  '"$NODE_TGZ.part"'"}' | sha256sum -c -
  mv "$NODE_TGZ.part" "$NODE_TGZ"
fi
mkdir -p "$STAGE/node" && tar -xJf "$NODE_TGZ" -C "$STAGE/node" --strip-components=1
export PATH="$STAGE/node/bin:$PATH"
NPM_FLAGS=(--no-audit --no-fund --prefix "$STAGE/cli" -g)
[ "$SCRIPTS" = 0 ] && NPM_FLAGS+=(--ignore-scripts)
npm install "${NPM_FLAGS[@]}" "$PKG@$CLI_VERSION"
# Relocatable wrapper: run the CLI with the bundled node regardless of the image's PATH.
BIN_NAME=$(node -e "const p=require('$STAGE/cli/lib/node_modules/$PKG/package.json');const b=typeof p.bin==='string'?{[p.name.split('/').pop()]:p.bin}:p.bin;console.log(Object.keys(b)[0])")
mkdir -p "$STAGE/bin"
cat > "$STAGE/bin/$BIN_NAME" <<EOF
#!/bin/sh
export PATH="/opt/rsi-harness/node/bin:/opt/rsi-harness/cli/bin:\$PATH"
exec /opt/rsi-harness/cli/bin/$BIN_NAME "\$@"
EOF
chmod 755 "$STAGE/bin/$BIN_NAME"
"$STAGE/cli/bin/$BIN_NAME" --version > "$STAGE/VERSION" 2>&1 || true
printf '{"harness":"%s","package":"%s","cli_version":"%s","node_version":"%s","bin":"%s"}\n' \
  "$HARNESS" "$PKG" "$CLI_VERSION" "$NODE_VERSION" "$BIN_NAME" > "$STAGE/bundle.json"
tar -czf "$OUT.part" -C "$WORK" opt
mv "$OUT.part" "$OUT"
sha256sum "$OUT"; cat "$STAGE/VERSION"
