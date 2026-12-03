#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd -P)"
UPSTREAM="$ROOT/research/apple-coreai-models"
PACKAGE="$ROOT/research/sam3-lite-runner"
REV=44ea72f789f3845ecc2b032bbe15e9b631e2c6ac
if [[ ! -d "$UPSTREAM/.git" ]]; then
  mkdir -p "$UPSTREAM"
  git -C "$UPSTREAM" init
  git -C "$UPSTREAM" fetch --depth=1 https://github.com/apple/coreai-models.git "$REV"
  git -C "$UPSTREAM" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$UPSTREAM" rev-parse HEAD)" = "$REV" ]] || {
  echo "Expected Apple coreai-models revision $REV; refusing to build against a different API."
  exit 1
}
mkdir -p "$PACKAGE/Sources/Runner"
for name in CoreAIShared CoreAIImageSegmenter; do
  if [[ ! -d "$PACKAGE/Sources/$name" ]]; then
    cp -R "$UPSTREAM/swift/Sources/$name" "$PACKAGE/Sources/"
  fi
done
cp "$ROOT/AppleSAM3Runner.swift" "$PACKAGE/Sources/Runner/main.swift"
cat > "$PACKAGE/Package.swift" <<'SWIFT'
// swift-tools-version: 6.0
import PackageDescription
let package = Package(name:"MaskMLXLiteExperiment", platforms:[.macOS("27.0")], products:[.executable(name:"sam3-lite-runner",targets:["Runner"])], targets:[
.target(name:"CoreAIShared",swiftSettings:[.enableUpcomingFeature("MemberImportVisibility")]),
.target(name:"CoreAIImageSegmenter",dependencies:["CoreAIShared"],swiftSettings:[.enableUpcomingFeature("MemberImportVisibility")]),
.executableTarget(name:"Runner",dependencies:["CoreAIShared","CoreAIImageSegmenter"])
])
SWIFT
(cd "$PACKAGE" && swift build -c release)
