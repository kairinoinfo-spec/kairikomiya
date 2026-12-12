#!/bin/bash
# 動画をドラッグ＆ドロップするだけで動くアイコン（アプリ）を作ります。
#   使い方:  bash make_apps.sh
# このツールのフォルダの1つ上（「動画自動編集ツール」フォルダ）に、次の3つができます。
#   ショート切り抜き.app   … 縦のショート動画を作る（短い動画はそのまま、長い喋りは Claude に選んでもらう）
#   ダンス見せ場.app       … ダンス・ライブの見せ場を探して書き出す
#   YouTube自動カット.app  … 無音・言い間違いをカットし、字幕を入れて書き出す
set -e
cd "$(dirname "$0")"
TOOL="$(pwd)"
DEST="$(cd .. && pwd)"

if ! command -v osacompile >/dev/null 2>&1; then
  echo "✖ この Mac ではアイコンを作れませんでした（osacompile が見つかりません）。"
  exit 1
fi

# AppleScript の文字列の中に入れられるように、\ と " をエスケープする
as_str() { printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g'; }

make_app() {
  local name="$1" script="$2" opts="$3"
  local app="$DEST/$name.app"
  local tool_path; tool_path="$(as_str "$TOOL/$script")"
  rm -rf "$app"
  osacompile -o "$app" \
    -e 'on open theFiles' \
    -e '  set cmd to "clear; "' \
    -e '  repeat with f in theFiles' \
    -e '    set p to POSIX path of f' \
    -e "    set cmd to cmd & \"python3 \" & quoted form of \"$tool_path\" & \" \" & quoted form of p & \" $opts; \"" \
    -e '  end repeat' \
    -e '  set cmd to cmd & "echo; echo \"終わりました。このウィンドウは閉じて大丈夫です。\""' \
    -e '  tell application "Terminal"' \
    -e '    activate' \
    -e '    do script cmd' \
    -e '  end tell' \
    -e 'end open' \
    -e 'on run' \
    -e "  display dialog \"動画ファイルを、このアイコンにドラッグ＆ドロップしてください。\" buttons {\"OK\"} default button 1 with title \"$name\"" \
    -e 'end run'
  echo "  ✔ $name"
}

echo "▶ ドラッグ＆ドロップ用のアイコンを作っています（場所: $DEST）"
make_app "ショート切り抜き" "clip.py" "--auto"
make_app "ダンス見せ場" "clip.py" "--dance --auto"
make_app "YouTube自動カット" "autocut.py" ""
echo "✔ できました。動画を、それぞれのアイコンにドラッグ＆ドロップしてください。"
echo "  （初めて使うとき「ターミナルを操作しようとしています」と出たら「OK」を押してください）"
