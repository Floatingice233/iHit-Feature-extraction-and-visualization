#!/usr/bin/env bash
set -euo pipefail

# 在 macOS 上构建 .app 与 .dmg。Windows 不能交叉生成 macOS 可执行文件，
# 因此该脚本既可在 Mac 本机运行，也由 GitHub Actions 的 macOS runner 调用。
DESKTOP="$(cd "$(dirname "$0")" && pwd)"
APP_ROOT="$(cd "$DESKTOP/.." && pwd)"
VERSION="1.1.0"
ARCH="$(uname -m)"
case "$ARCH" in
  arm64|arm64e) ARCH_LABEL="arm64" ;;
  x86_64)       ARCH_LABEL="x86_64" ;;
  *)            ARCH_LABEL="$ARCH" ;;
esac

cd "$APP_ROOT"
if [ "${IHIT_SKIP_PIP:-0}" != "1" ]; then
  MAC_REQ="$DESKTOP/requirements-macos-${ARCH_LABEL}.txt"
  if [ ! -f "$MAC_REQ" ]; then
    echo "Missing architecture-specific requirements: $MAC_REQ" >&2
    exit 1
  fi
  python -m pip install --disable-pip-version-check \
    -r "$DESKTOP/requirements-runtime.txt" \
    -r "$DESKTOP/requirements-build.txt" \
    -r "$MAC_REQ"
fi

# 由 icon.iconset 组装 .icns
if [ ! -f "$DESKTOP/icon.icns" ]; then
  iconutil -c icns "$DESKTOP/icon.iconset" -o "$DESKTOP/icon.icns"
fi

BUILD_DIR="$DESKTOP/.build"
DIST_DIR="$BUILD_DIR/dist-mac"
WORK_DIR="$BUILD_DIR/pyi-mac"
STAGE_DIR="$BUILD_DIR/dmg-stage"
RELEASE_DIR="$APP_ROOT/release/macos"
mkdir -p "$BUILD_DIR" "$RELEASE_DIR"

python -m PyInstaller --noconfirm --clean --log-level=INFO \
  --distpath "$DIST_DIR" --workpath "$WORK_DIR" "$DESKTOP/ihit.spec"

APP="$DIST_DIR/iHIT.app"
if [ ! -d "$APP" ]; then
  echo "Missing built app bundle: $APP" >&2
  exit 1
fi
if [ ! -f "$APP/Contents/MacOS/iHIT" ]; then
  echo "Missing main executable inside app bundle" >&2
  exit 1
fi

# 无 Apple Developer 证书时做 ad-hoc 签名；下载后首次仍需右键 → 打开。
xattr -cr "$APP" || true
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"
cp -R "$APP" "$STAGE_DIR/iHIT.app"
ln -s /Applications "$STAGE_DIR/Applications"

DMG="$RELEASE_DIR/iHIT-${VERSION}-macOS-${ARCH_LABEL}.dmg"
hdiutil create -volname "iHIT" -srcfolder "$STAGE_DIR" -ov -format UDZO "$DMG"

# 同时保留 zip 版本，便于不挂载 dmg 直接解压。
ZIP="$RELEASE_DIR/iHIT-${VERSION}-macOS-${ARCH_LABEL}.zip"
ditto -c -k --keepParent "$APP" "$ZIP"

echo "Built app: $APP"
echo "Built dmg: $DMG"
echo "Built zip: $ZIP"
echo "Main executable architecture:"
file "$APP/Contents/MacOS/iHIT"
