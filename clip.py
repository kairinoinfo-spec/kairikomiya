#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""clip — 長い動画から、ショート動画の切り抜き候補を探すツール（第1段階: 喋りの動画）

使い方:
    python3 clip.py 動画ファイル.mp4

流れ:  文字起こし（Whisper）→ AI（Claude）が候補を選ぶ → 候補の一覧（CSV）を作る

    python3 clip.py 動画ファイル.mp4 --export tate yoko    … 一覧で「はい」の候補を書き出す

AI の使い方は2通り:
  - 無料: Claude アプリに自分で貼り付ける（api_key.txt が無いときはこちら）
  - 自動: Claude API を使う（api_key.txt があるとき。少額の料金がかかる）
準備:  bash setup.sh
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import autocut
from autocut import AutocutError

HERE = Path(__file__).resolve().parent
# ツールを新しくダウンロードし直しても消えないように、大きなものはここに置く
from speech import APP_DIR, ensure_module  # noqa: E402,F401

# 料金の目安を表示するための単価（100万トークンあたりのドル: 入力, 出力）
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.1, 0.5),
    "claude-fable-5-2": (8.0, 40.0),
}
YEN_PER_DOLLAR = 150
# AI が安全上の理由で応答を止めたとき、別モデルで自動的にやり直す機能に対応しているモデル
FALLBACK_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2")

# この長さ（秒）までの動画は、候補を作らなくても、動画全体を1本として書き出せる
WHOLE_MAX = 90

CSV_COLUMNS = ["番号", "使う", "開始", "終了", "長さ(秒)", "形", "位置", "タイトル案", "冒頭のセリフ",
               "要約", "選んだ理由", "説明文", "ハッシュタグ"]

# 書き出す形: 名前 → (ファイル名に付ける言葉, 幅, 高さ)
SHAPES = {
    "tate": ("縦", 1080, 1920),      # 9:16  ショート / TikTok / リール
    "yoko": ("横", 1920, 1080),      # 16:9  YouTube
    "square": ("正方形", 1080, 1080),  # 1:1   Instagram フィード
    "feed": ("4x5", 1080, 1350),     # 4:5   Instagram フィード
}
SHAPE_ALIASES = {"縦": "tate", "9:16": "tate", "横": "yoko", "16:9": "yoko",
                 "正方形": "square", "1:1": "square", "4:5": "feed", "4x5": "feed"}

CLIP_SCHEMA = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start_id": {"type": "integer", "description": "切り抜きの最初の行の番号"},
                    "end_id": {"type": "integer", "description": "切り抜きの最後の行の番号（この行まで含む）"},
                    "title": {"type": "string", "description": "動画の冒頭に大きく出すタイトル。20文字以内"},
                    "summary": {"type": "string", "description": "内容の要約。1〜2文"},
                    "reason": {"type": "string", "description": "なぜここを選んだか。1〜2文"},
                    "description": {"type": "string", "description": "投稿に添える説明文。2〜3文"},
                    "hashtags": {"type": "array", "items": {"type": "string"},
                                 "description": "ハッシュタグ 3〜5個。# を付ける"},
                },
                "required": ["start_id", "end_id", "title", "summary", "reason", "description", "hashtags"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["clips"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """\
あなたは、長尺動画からショート動画（YouTubeショート・TikTok・Instagramリール）を切り出す編集者です。
渡された文字起こしを読み、ショート動画として単独で成立する部分を選んでください。

選ぶ基準:
- 元の動画を見ていない人が、その部分だけを見て話を理解できること。直前の話を知らないと意味が通じない始まり方（「それで」「さっきの」など）は避ける。
- 最初の一言で続きを見たくなること。問いかけ、意外な事実、強い主張、具体的な悩みなどから始まる部分が向いている。前置きや挨拶から始めない。
- 話が一区切りついたところ（結論、オチ、まとめの一言）で終わること。文の途中で切らない。
- 候補どうしは時間が重ならないこと。

返す順番は、おすすめ度が高い順にしてください。
基準を満たす部分が足りなければ、無理に数を合わせず、少なく返してかまいません。

文字起こしは自動で作られたもので、聞き間違いや誤字を含みます。
タイトル・要約・説明文では、文脈から明らかな誤りは正しい言葉に直してください。
タイトル・要約・理由・説明文・ハッシュタグはすべて日本語で書いてください。
"""


# ------------------------------------------------------------
# 準備の確認
# ------------------------------------------------------------
def load_api_key():
    """api_key.txt の中身を返す。無ければ None"""
    key_file = HERE / "api_key.txt"
    if key_file.exists():
        return key_file.read_text(encoding="utf-8").strip() or None
    return None


def has_api_credentials() -> bool:
    return bool(load_api_key() or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


# ------------------------------------------------------------
# 文字起こし（whisper.cpp）
# ------------------------------------------------------------
def transcribe(src: Path, meta: dict, cfg: dict) -> list:
    """[{id, start, end, text}, ...] を返す（時間は秒）"""
    import speech
    return speech.transcribe(src, meta, cfg, prompt=speech.hint_text(cfg))


# 音楽や無音のところで、Whisper が実際には言っていない言葉を出してしまうことがある
HALLUCINATIONS = ("大きな音楽", "おやすみなさい", "ご視聴ありがとうございました", "音楽", "拍手", "笑")


def little_speech(segments: list, duration: float) -> bool:
    """喋りがほとんどないか（1分あたり60文字未満）"""
    real = [s for s in segments if s["text"].strip(" 。、.!?！？()（）[]「」") not in HALLUCINATIONS]
    return sum(len(s["text"]) for s in real) / max(duration / 60, 0.5) < 60


def warn_if_little_speech(segments: list, duration: float) -> None:
    """喋りがほとんど聞き取れなかったときに知らせる"""
    real = [s for s in segments if s["text"].strip(" 。、.!?！？()（）[]「」") not in HALLUCINATIONS]
    chars = sum(len(s["text"]) for s in real)
    per_minute = chars / max(duration / 60, 0.5)
    if per_minute < 60:
        print("  ⚠ この動画からは、喋っている言葉がほとんど聞き取れませんでした（1分あたり約{:.0f}文字）。".format(per_minute))
        print("    音楽やダンスが中心の動画は、コマンドの最後に  --dance  を足すと、音と動きから見せ場を探せます。")
    if duration < 60:
        print("  ⚠ 動画が短いため（{:.0f}秒）、切り抜き候補はほとんど出ません。5分以上の動画がおすすめです。".format(duration))


def fmt_clock(t: float) -> str:
    """12:34.5 または 1:02:34.5 の形にする"""
    t = round(t, 1)
    h, rest = divmod(t, 3600)
    m, s = divmod(rest, 60)
    if h:
        return "{}:{:02d}:{:04.1f}".format(int(h), int(m), s)
    return "{:02d}:{:04.1f}".format(int(m), s)


# ------------------------------------------------------------
# AI（Claude）に候補を選んでもらう
# ------------------------------------------------------------
def build_user_prompt(segments: list, duration: float, cfg: dict) -> str:
    lines = ["[{}] {}〜{} {}".format(s["id"], fmt_clock(s["start"]), fmt_clock(s["end"]), s["text"])
             for s in segments]
    parts = []
    if str(cfg.get("channel_info", "")).strip():
        parts.append("<チャンネルについて>\n{}\n</チャンネルについて>".format(str(cfg["channel_info"]).strip()))
    parts.append(
        "動画の長さは {} です。下の文字起こしから、切り抜き候補を {}〜{} 本選んでください。\n"
        "1本の長さは {}〜{} 秒にしてください。短すぎても長すぎても投稿できないので、この範囲は守ってください。\n"
        "各行は「[行の番号] 開始〜終了 話した内容」です。切り抜く範囲は、最初の行と最後の行の番号で答えてください。".format(
            fmt_clock(duration), cfg["count_min"], cfg["count_max"], cfg["length_min"], cfg["length_max"]))
    parts.append("<文字起こし>\n{}\n</文字起こし>".format("\n".join(lines)))
    return "\n\n".join(parts)


def find_clips(segments: list, duration: float, cfg: dict) -> list:
    import anthropic

    model = str(cfg["model"])
    key = load_api_key()
    params = dict(
        model=model,
        max_tokens=32000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_user_prompt(segments, duration, cfg)}],
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": CLIP_SCHEMA}},
    )
    try:
        client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        print("▶ AI（{}）が切り抜き候補を選んでいます（1〜3分かかります）".format(model))
        if model in FALLBACK_MODELS:
            stream_cm = client.beta.messages.stream(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
        else:
            stream_cm = client.messages.stream(**params)
        received = 0
        with stream_cm as stream:
            for text in stream.text_stream:
                received += len(text)
                print("\r  受け取り中… {}文字".format(received), end="", flush=True)
            message = stream.get_final_message()
        print()
    except anthropic.AuthenticationError:
        raise AutocutError("APIキーが正しくないようです。api_key.txt の中身を確認してください（README の「APIキーを用意する」）。")
    except anthropic.PermissionDeniedError as e:
        raise AutocutError("このAPIキーでは実行できませんでした: " + str(e.message))
    except anthropic.NotFoundError:
        raise AutocutError("AIのモデル名「{}」が見つかりません。config.toml の [clips] model を確認してください。".format(model))
    except anthropic.RateLimitError:
        raise AutocutError("AIの利用が混み合っています。数分待ってからもう一度実行してください。")
    except anthropic.APIStatusError as e:
        if "credit" in str(e.message).lower():
            raise AutocutError("APIの残高（クレジット）が足りません。Claude Console の Billing で追加してください。")
        raise AutocutError("AIの呼び出しでエラーになりました（{}）: {}".format(e.status_code, e.message))
    except anthropic.APIConnectionError:
        raise AutocutError("AIに接続できませんでした。ネット接続を確認してください。")

    if message.stop_reason == "refusal":
        raise AutocutError("AIがこの文字起こしの処理を断りました。別の動画で試すか、内容を教えてください。")
    if message.stop_reason == "max_tokens":
        raise AutocutError("AIの返事が長すぎて途中で切れました。config.toml の count_max を減らしてもう一度試してください。")
    text = next((b.text for b in message.content if b.type == "text"), "")
    try:
        raw = json.loads(text)["clips"]
    except (ValueError, KeyError, TypeError):
        raise AutocutError("AIの返事を読み取れませんでした。もう一度実行してください。")

    usage = message.usage
    line = "  使った量: 入力 {:,} / 出力 {:,} トークン".format(usage.input_tokens, usage.output_tokens)
    if model in PRICES and message.model == model:
        dollars = (usage.input_tokens * PRICES[model][0] + usage.output_tokens * PRICES[model][1]) / 1e6
        line += "（料金の目安: 約{:.0f}円 = ${:.2f}）".format(dollars * YEN_PER_DOLLAR, dollars)
    print(line)
    return clips_from_answer(raw, segments, duration)


def clips_from_answer(raw, segments: list, duration: float) -> list:
    """AI の返事（行の番号で書かれた範囲）を、時間つきの候補に直す"""
    if not isinstance(raw, list):
        raise AutocutError("AIの返事の形が正しくありません。もう一度試してください。")
    by_id = {s["id"]: s for s in segments}
    clips = []
    for c in raw:
        try:
            first, last = by_id.get(int(c["start_id"])), by_id.get(int(c["end_id"]))
        except (KeyError, TypeError, ValueError):
            continue
        if first is None or last is None or first["id"] > last["id"]:
            continue  # 存在しない行番号は使えないので捨てる
        tags = c.get("hashtags") or []
        if isinstance(tags, str):
            tags = tags.split()
        clips.append({
            # 話し始めと話し終わりが切れないよう、少しだけ余白を足す
            "start": max(0.0, first["start"] - 0.15),
            "end": min(duration, last["end"] + 0.3),
            "title": str(c.get("title", "")).strip(),
            "hook": first["text"],
            "summary": str(c.get("summary", "")).strip(),
            "reason": str(c.get("reason", "")).strip(),
            "description": str(c.get("description", "")).strip(),
            "hashtags": " ".join(t if t.startswith("#") else "#" + t for t in tags),
        })
    if len(clips) < len(raw):
        print("  （AIの返事のうち {} 本は範囲が正しくなかったので除きました）".format(len(raw) - len(clips)))
    return clips


# ------------------------------------------------------------
# 無料の方法: Claude アプリに自分で貼り付ける
# ------------------------------------------------------------
ANSWER_FORMAT = """\
答えは、下の形のJSONだけを、コードブロックに入れて返してください。前置きや説明の文章は不要です。

```json
{"clips": [
  {"start_id": 最初の行の番号, "end_id": 最後の行の番号（この行まで含む）,
   "title": "動画の冒頭に大きく出すタイトル。20文字以内",
   "summary": "内容の要約。1〜2文",
   "reason": "なぜここを選んだか。1〜2文",
   "description": "投稿に添える説明文。2〜3文",
   "hashtags": ["#ハッシュタグ", "3〜5個"]}
]}
```
"""


def clipboard(text=None):
    """text を渡すとコピー、渡さないと貼り付け（Mac の pbcopy / pbpaste）。使えなければ None"""
    exe = shutil.which("pbcopy" if text is not None else "pbpaste")
    if not exe:
        return None
    r = subprocess.run([exe], input=text.encode("utf-8") if text is not None else None,
                       stdout=subprocess.PIPE)
    return r.stdout.decode("utf-8", errors="replace") if r.returncode == 0 else None


def write_prompt(path: Path, segments: list, duration: float, cfg: dict) -> bool:
    """Claude アプリに貼る依頼文を作る。クリップボードにコピーできたら True"""
    text = "\n\n".join([SYSTEM_PROMPT.strip(), ANSWER_FORMAT.strip(),
                         build_user_prompt(segments, duration, cfg)]) + "\n"
    path.write_text(text, encoding="utf-8")
    return clipboard(text) is not None


def parse_answer(text: str):
    """Claude の返事から {"clips": [...]} を取り出す。読めなければ None"""
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return None
    clips = data.get("clips") if isinstance(data, dict) else None
    return clips if isinstance(clips, list) else None


def read_answer_from_terminal(parse=None, first_line="コピーされている内容が、Claude の返事ではありませんでした。"):
    """ターミナルに直接貼り付けてもらって読む（コピーがうまくいかなかったとき用）"""
    parse = parse or parse_answer
    if not sys.stdin.isatty():
        return None
    print("\n  " + first_line)
    print("  代わりに、ここに直接貼り付けられます:")
    print("    1. Claude の返事のコードブロック右上の「コピー」を押す")
    print("    2. このターミナルに ⌘V で貼り付ける（貼り付けると、自動で読み込みます）")
    print("  やめるときは control + C\n")
    buf = []
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        buf.append(line)
        text = "".join(buf)
        found = parse(text)
        if found is not None:
            print("  ✔ 読み込みました")
            return found
        if len(buf) > 2000:
            break
    return parse("".join(buf))


def read_pasted_answer() -> list:
    found = parse_answer(clipboard() or "")
    if found is None:
        found = read_answer_from_terminal()
    if found is None:
        raise AutocutError(
            "Claude の返事（JSON）を読み取れませんでした。\n"
            "Claude の返事のコードブロック右上にある「コピー」を押してから、もう一度実行してください。")
    return found


# ------------------------------------------------------------
# 一覧の書き出し
# ------------------------------------------------------------
def write_candidates_csv(path: Path, clips: list) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for i, c in enumerate(clips, 1):
            w.writerow([i, autocut.YES, fmt_clock(c["start"]), fmt_clock(c["end"]),
                        "{:.1f}".format(c["end"] - c["start"]), "", "", c["title"], c["hook"],
                        c["summary"], c["reason"], c["description"], c["hashtags"]])


# ------------------------------------------------------------
# 書き出し（一覧で「はい」の候補を、選んだ形で書き出す）
# ------------------------------------------------------------
def parse_shapes(text: str) -> list:
    shapes = []
    for word in re.split(r"[,、・/\s　]+", str(text).strip()):
        if not word:
            continue
        name = SHAPE_ALIASES.get(word, word.lower())
        if name not in SHAPES:
            raise AutocutError("形の名前「{}」が分かりません。使えるのは tate（縦）/ yoko（横）/ square（正方形）/ feed（4:5）です。".format(word))
        if name not in shapes:
            shapes.append(name)
    return shapes


def parse_clock(text: str) -> float:
    """「12:34.5」「1:02:34.5」「83.4」「1分23秒」「1m 23.4s」などを秒に直す"""
    t = str(text).strip().replace("：", ":")
    units = re.findall(r"([\d.]+)\s*(時間|h|分|m|秒|s)", t)
    if units:
        scale = {"時間": 3600, "h": 3600, "分": 60, "m": 60, "秒": 1, "s": 1}
        return sum(float(v) * scale[u] for v, u in units)
    total = 0.0
    for part in t.split(":"):
        total = total * 60 + float(part)
    return total


def read_candidates_csv(path: Path, duration: float, default_shapes: list) -> list:
    if not path.exists():
        raise AutocutError("候補の一覧が見つかりません: {}\n先に候補を作ってください（README の「切り抜き」）。".format(path))
    clips = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for n, row in enumerate(csv.DictReader(f), 1):
            flag = (row.get("使う") or "").strip().lower()
            if flag in (autocut.NO, "no", "n", "0", "false", "×", "x", ""):
                continue
            where = "候補の一覧の {} 行目（番号 {}）".format(n + 1, row.get("番号", "?"))
            try:
                start, end = parse_clock(row["開始"]), parse_clock(row["終了"])
            except (KeyError, TypeError, ValueError):
                raise AutocutError(where + "の「開始」「終了」が読めません。12:34.5 のように書いてください。")
            end = min(end, duration)
            if not 0 <= start < end:
                raise AutocutError(where + "の時間が正しくありません（開始 {} / 終了 {} / 動画の長さ {}）。".format(
                    row["開始"], row["終了"], fmt_clock(duration)))
            pos = (row.get("位置") or "").strip().rstrip("%％")
            try:
                pos = min(100.0, max(0.0, float(pos))) if pos else None
            except ValueError:
                raise AutocutError(where + "の「位置」は 0〜100 の数字で書いてください（空なら自動）。")
            try:
                number = int(float(row.get("番号") or n))
            except ValueError:
                number = n
            clips.append({"no": number, "start": start, "end": end,
                          "title": (row.get("タイトル案") or "").strip(),
                          "description": (row.get("説明文") or "").strip(),
                          "hashtags": (row.get("ハッシュタグ") or "").strip(),
                          "shapes": parse_shapes(row.get("形") or "") or default_shapes, "pos": pos})
    return clips


def find_subject(src: Path, meta: dict, start: float, length: float):
    """クリップの中の人物の位置を探す。
    {"x", "y"（0〜1 の中央値）, "kind"（説明）, "track"（[(秒, 横位置), ...]）} を返す。見つからなければ None"""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    rate = 1.5
    scale = 640.0 / max(meta["width"], meta["height"])
    w, h = int(meta["width"] * scale) // 2 * 2, int(meta["height"] * scale) // 2 * 2
    # 1秒に1.5コマだけ、小さい白黒画像で取り出して調べる
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", "{:.3f}".format(start), "-t", "{:.3f}".format(length),
         "-i", str(src), "-map", "0:{}".format(meta["video_index"]),
         "-vf", "fps={},scale={}:{}".format(rate, w, h), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    count = len(r.stdout) // (w * h)
    if r.returncode != 0 or count == 0:
        return None
    frames = np.frombuffer(r.stdout[:count * w * h], dtype=np.uint8).reshape(count, h, w)
    enough = max(2, count // 5)  # 全体の2割以上のコマで見つかったら採用

    def result(points, kind):
        xs = [p[0] for p in points if p is not None]
        ys = [p[1] for p in points if p is not None]
        track = [(i / rate, p[0]) for i, p in enumerate(points) if p is not None]
        return {"x": float(np.median(xs)), "y": float(np.median(ys)), "kind": kind, "track": track}

    face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    small = max(24, min(w, h) // 12)
    points = []
    for frame in frames:
        boxes = face.detectMultiScale(frame, scaleFactor=1.1, minNeighbors=6, minSize=(small, small))
        if len(boxes):
            x, y, bw, bh = max(boxes, key=lambda b: b[2] * b[3])  # いちばん大きい顔
            points.append(((x + bw / 2) / w, (y + bh / 2) / h))
        else:
            points.append(None)
    if sum(p is not None for p in points) >= enough:
        return result(points, "顔")
    # 顔が小さい・写っていないときは、全身を探す
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    points = []
    for frame in frames:
        boxes, weights = hog.detectMultiScale(frame, winStride=(8, 8), scale=1.05)
        if len(boxes) and float(max(weights)) > 0.5:
            x, y, bw, bh = boxes[int(np.argmax(weights))]
            points.append(((x + bw / 2) / w, (y + bh * 0.3) / h))  # 上半身あたりを中心に
        else:
            points.append(None)
    if sum(p is not None for p in points) >= enough:
        return result(points, "全身")
    # 人が見つからないときは、映像の中でいちばん動いている場所を中心にする（ダンス向け）
    if count >= 3:
        diff = np.abs(frames[1:].astype(np.int16) - frames[:-1].astype(np.int16)).astype(np.float32)
        points = [None]
        for d in diff:
            cols, rows = d.sum(axis=0), d.sum(axis=1)
            if cols.sum() > d.size * 2:  # ほとんど動きがないコマは使わない
                points.append((float((cols * np.arange(w)).sum() / cols.sum()) / max(1, w - 1),
                               float((rows * np.arange(h)).sum() / rows.sum()) / max(1, h - 1)))
            else:
                points.append(None)
        if sum(p is not None for p in points) >= enough:
            return result(points, "動いている場所")
    return None


def two_people(track: list, width_frac: float):
    """人の位置が左右2か所に分かれているか（対談など）。分かれていれば、
    多く写っている方の横位置と「左」「右」を返す。そうでなければ None"""
    xs = sorted(p[1] for p in track)
    if len(xs) < 6:
        return None
    gaps = [(xs[i + 1] - xs[i], i) for i in range(len(xs) - 1)]
    gap, i = max(gaps)
    left, right = xs[:i + 1], xs[i + 1:]
    if gap < width_frac * 0.5 or min(len(left), len(right)) < len(xs) * 0.2:
        return None
    side = left if len(left) >= len(right) else right
    x = side[len(side) // 2]
    return x, ("左" if side is left else "右")


def scene_cuts(src: Path, meta: dict, start: float, length: float) -> list:
    """カメラの切り替え（画面全体が一気に変わる瞬間）の時間を、start からの秒で返す。
    明るさが同じでも色が違えば見つけられるよう、色も含めて比べる"""
    try:
        import numpy as np
    except ImportError:
        return []
    w = 64
    h = max(2, int(round(meta["height"] * w / meta["width"] / 2)) * 2)
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", "{:.3f}".format(start), "-t", "{:.3f}".format(length),
                        "-i", str(src), "-map", "0:{}".format(meta["video_index"]),
                        "-vf", "fps=10,scale={}:{}".format(w, h), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = w * h * 3
    count = len(r.stdout) // size
    if r.returncode != 0 or count < 3:
        return []
    f = np.frombuffer(r.stdout[:count * size], dtype=np.uint8).reshape(count, h, w, 3).astype(np.int16)
    diff = np.abs(f[1:] - f[:-1]).mean(axis=(1, 2, 3))
    level = max(20.0, float(np.median(diff)) * 6)
    return [(i + 1) * 0.1 for i in np.nonzero(diff > level)[0]]


def place_subject(subject, width_frac: float, follow_on: bool, length: float, quiet: bool = False,
                  src=None, meta=None, start: float = 0.0):
    """人物の位置から、切り出し方を決める。(subject, follow) を返す"""
    if not subject:
        return None, None
    track = subject["track"]
    pair = two_people(track, width_frac)
    if pair:
        xs = sorted(p[1] for p in track)
        gap_i = max(range(len(xs) - 1), key=lambda i: xs[i + 1] - xs[i])
        split = (xs[gap_i] + xs[gap_i + 1]) / 2
        left = [x for x in xs if x < split]
        right = [x for x in xs if x >= split]
        centers = {"L": left[len(left) // 2], "R": right[len(right) // 2]}
        labels = ["L" if p[1] < split else "R" for p in track]
        runs, n = [], 1
        for a, b in zip(labels, labels[1:]):
            if a == b:
                n += 1
            else:
                runs.append(n)
                n = 1
        runs.append(n)
        if follow_on and sum(runs) / len(runs) >= 3:
            # カメラが話している人に切り替わる編集 → 切り替えに合わせて、切り出す位置も切り替える
            switches = []  # (時間, 切り替わった先)
            for (t0, _), (t1, _), l0, l1 in zip(track, track[1:], labels, labels[1:]):
                if l0 != l1:
                    switches.append(((t0 + t1) / 2, l1, t0, t1))
            cuts = scene_cuts(src, meta, start, length) if src is not None else []
            timed = []
            for t, lab, t0, t1 in switches:
                near = [c for c in cuts if t0 - 0.2 <= c <= t1 + 0.2]
                timed.append((min(near, key=lambda c: abs(c - t)) if near else t, lab))
            path, cur, k = [], labels[0], 0
            t = 0.0
            while t <= length + 0.05:
                while k < len(timed) and timed[k][0] <= t:
                    cur = timed[k][1]
                    k += 1
                path.append((round(t, 2), centers[cur]))
                t += 0.1
            if not quiet:
                print("  2人が交互に映るので、カメラの切り替えに合わせて切り出す位置も切り替えます")
            return dict(subject, x=centers[labels[0]]), path
        if not quiet:
            print("  2人写っているので、多く写っている{}の人に合わせて切り出します（位置は変えられます）".format(pair[1]))
        return dict(subject, x=pair[0]), None
    follow = follow_path(track, length, width_frac) if follow_on else None
    if follow and not quiet:
        print("  人物が左右に動くので、カメラを追いかけるように切り出します")
    return subject, follow


def follow_path(track: list, length: float, width_frac: float):
    """人物の横位置の動きを、なめらかなカメラの動き [(秒, 横位置), ...] にする。
    ほとんど動かないときは None（固定で切り出す）"""
    import numpy as np
    if len(track) < 3:
        return None
    t = np.array([p[0] for p in track], dtype=np.float32)
    x = np.array([p[1] for p in track], dtype=np.float32)
    if np.percentile(x, 90) - np.percentile(x, 10) < width_frac * 0.35:
        return None  # 切り出す幅に十分収まっている
    grid = np.arange(0, length + 0.1, 0.1, dtype=np.float32)
    xs = np.interp(grid, t, x)
    k = 25  # 2.5秒でならして、カメラがゆっくり動くようにする
    pad = np.concatenate([np.full(k, xs[0]), xs, np.full(k, xs[-1])])
    xs = np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode="same")[k:-k]
    return list(zip(grid.tolist(), xs.tolist()))


def crop_box(meta: dict, tw: int, th: int, subject, pos):
    """元の映像から切り出す範囲 (幅, 高さ, 左, 上) を決める。画面いっぱいに映るように切る"""
    W, H = meta["width"], meta["height"]
    if W * th > H * tw:   # 元のほうが横長 → 左右を切る
        cw, ch = min(W, int(H * tw / th) // 2 * 2), H
    else:                 # 元のほうが縦長 → 上下を切る
        cw, ch = W, min(H, int(W * th / tw) // 2 * 2)
    if pos is not None:   # 一覧の「位置」で手動指定（0=左/上, 50=中央, 100=右/下）
        x, y = (W - cw) * pos / 100, (H - ch) * pos / 100
    elif subject:
        x = subject["x"] * W - cw / 2
        y = subject["y"] * H - ch * 0.4   # 上下を切るときは、人物を少し上寄りに置く
    else:
        x, y = (W - cw) / 2, (H - ch) / 2
    return cw, ch, int(min(max(x, 0), W - cw)), int(min(max(y, 0), H - ch))


def safe_name(title: str) -> str:
    name = re.sub(r'[\\/:*?"<>|\r\n\t]', "", title).strip(" .")
    return name[:30] or "見せ場"


def clip_subtitles(clip: dict, segments, sub_dir: Path, src: Path, cfg: dict):
    """クリップの字幕を用意する。手で直した .srt があればそれを使う"""
    import telop
    if not segments or not cfg["subtitle"]["enabled"]:
        return []
    sub_dir.mkdir(exist_ok=True)
    srt = sub_dir / "{}_{:02d}.srt".format(autocut.base_stem(src, "_clips"), clip["no"])
    info = srt.with_suffix(".json")
    span = {"start": round(clip["start"], 2), "end": round(clip["end"], 2)}
    if srt.exists() and info.exists():
        try:
            same = json.loads(info.read_text(encoding="utf-8")) == span
        except ValueError:
            same = False
        if same:
            subs = telop.read_srt(srt)
            print("  字幕: {} を使います（{}個）".format(srt.name, len(subs)))
            return subs
        old = backup(srt)
        print("  字幕: 開始・終了が変わったので作り直します（前の字幕は {} に残しました）".format(old.name))
    subs = telop.subtitles_for_clip(segments, clip["start"], clip["end"], int(cfg["subtitle"]["max_chars"]),
                                    replace=cfg["subtitle"].get("replace", []))
    telop.write_srt(srt, subs)
    info.write_text(json.dumps(span), encoding="utf-8")
    print("  字幕: {}個 作りました（{}）".format(len(subs), srt.name))
    return subs


def write_post_text(path: Path, src: Path, clips: list, made: dict) -> None:
    """投稿するときにコピーして使う、タイトル・説明文・ハッシュタグのまとめ"""
    lines = ["{} の切り抜き 投稿用テキスト".format(src.name), ""]
    for clip in clips:
        lines.append("=" * 40)
        lines.append("{:02d}  {}".format(clip["no"], clip["title"]))
        for f in made.get(clip["no"], []):
            lines.append("    動画: " + f.name)
        lines += ["", "【タイトル】", clip["title"], "", "【説明文】", clip["description"] or "（なし）", "",
                  "【ハッシュタグ】", clip["hashtags"] or "（なし）", "",
                  "【説明文＋ハッシュタグ（そのまま貼る用）】",
                  "\n\n".join(x for x in (clip["description"], clip["hashtags"]) if x), ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_follow_cmds(work_dir: Path, shape: str, follow: list, W: int, cw: int) -> str:
    """切り出し位置を少しずつ動かすための ffmpeg 用の指示ファイルを作る"""
    path = work_dir / "follow_{}.txt".format(shape)
    lines = []
    for t, cx in follow:
        x = int(min(max(cx * W - cw / 2, 0), W - cw))
        lines.append("{:.2f} crop@follow x {};".format(t, x))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path).replace("\\", "/").replace("'", "")


def clip_effects(clip: dict, src: Path, meta: dict, cfg: dict, subs: list, fx_dir: Path) -> list:
    """クリップにかけるエフェクトを決める。手で直した一覧があればそれを使う"""
    import effects
    fx_dir.mkdir(exist_ok=True)
    path = fx_dir / "{}_{:02d}_エフェクト.csv".format(autocut.base_stem(src, "_clips"), clip["no"])
    span = {"start": round(clip["start"], 2), "end": round(clip["end"], 2)}
    entries = effects.read_csv(path, span)
    if entries is not None:
        print("  エフェクト: {} を使います".format(path.name))
    else:
        length = clip["end"] - clip["start"]
        kind = "talk" if subs else "music"
        cuts = scene_cuts(src, meta, clip["start"], length)
        beats = effects.onsets(src, meta, clip["start"], length)
        entries = effects.plan(length, kind, cfg["effects"], cuts, beats, subs)
        effects.write_csv(path, entries, span)
    print("  エフェクト: " + effects.describe(entries))
    return entries


def export_clips(src: Path, meta: dict, clips: list, out_dir: Path, cfg: dict, segments=None,
                 use_effects: bool = False) -> list:
    import tempfile
    import telop
    out_dir.mkdir(exist_ok=True)
    fps = meta["fps"]
    hdr, color_args = autocut.hdr_filters(meta)
    made = {}
    for clip in clips:
        length = clip["end"] - clip["start"]
        print("▶ {:02d} {}（{}〜{}、{:.0f}秒）".format(
            clip["no"], clip["title"], fmt_clock(clip["start"]), fmt_clock(clip["end"]), length))
        subs = clip_subtitles(clip, segments, out_dir.parent / "字幕", src, cfg)
        fx = clip_effects(clip, src, meta, cfg, subs, out_dir.parent / "エフェクト") if use_effects else []
        targets = [(name,) + SHAPES[name] for name in clip["shapes"]]
        # 元の映像と形が違うときだけ、どこを切り出すか決める必要がある
        needs_crop = any(tw * meta["height"] != th * meta["width"] for _, _, tw, th in targets)
        subject = None
        if needs_crop and clip["pos"] is None:
            subject = find_subject(src, meta, clip["start"], length)
            if subject:
                print("  人物の位置: {}を見つけました（左から {:.0f}%）".format(subject["kind"], subject["x"] * 100))
            else:
                print("  人物の位置: 見つからなかったので、中央で切り出します")
        work_root = tempfile.TemporaryDirectory()
        work_dir = Path(work_root.name)
        for shape, label, tw, th in targets:
            cw, ch, x, y = crop_box(meta, tw, th, subject, clip["pos"])
            follow = None
            if subject and cw < meta["width"] and clip["pos"] is None:
                subject, follow = place_subject(subject, cw / meta["width"], cfg["crop"]["follow"], length,
                                                src=src, meta=meta, start=clip["start"])
                cw, ch, x, y = crop_box(meta, tw, th, subject, clip["pos"])
            crop_filters = ["crop={}:{}:{}:{}".format(cw, ch, x, y)]
            if follow:
                crop_filters = ["sendcmd=f='{}'".format(write_follow_cmds(work_dir, shape, follow, meta["width"], cw)),
                                "crop@follow={}:{}:{}:{}".format(cw, ch, x, y)]
            vf = (["fps={}/{}".format(fps.numerator, fps.denominator)] + hdr
                  + crop_filters + ["scale={}:{}".format(tw, th), "setsar=1"])
            if fx:
                import effects
                vf += effects.filters(fx, tw, th)  # 字幕やタイトルは、エフェクトのあとに重ねる（文字は揺らさない）
            dst = out_dir / "{}_{:02d}_{}_{}.mp4".format(autocut.base_stem(src, "_clips"), clip["no"], safe_name(clip["title"]), label)
            print("  {}（{}x{}）".format(label, tw, th))
            inputs = ["-ss", "{:.3f}".format(clip["start"]), "-t", "{:.3f}".format(length), "-i", str(src)]
            title_secs = float(cfg["title"]["seconds"]) if cfg["title"]["enabled"] else 0
            with tempfile.TemporaryDirectory() as work:
                if (clip["title"] and title_secs > 0) or subs:
                    t_style, s_style = telop.styles(cfg, tw, th, shape)
                    lst = telop.build_overlay(Path(work), tw, th, length, clip["title"], title_secs,
                                              subs, t_style, s_style)
                    inputs += ["-f", "concat", "-safe", "0", "-i", str(lst)]
                    graph = ("[0:{}]{}[base];[1:v]format=rgba[txt];"
                             "[base][txt]overlay=0:0:eof_action=repeat,format=yuv420p[v];"
                             "[0:{}]aresample=48000[a]").format(meta["video_index"], ",".join(vf), meta["audio_index"])
                else:
                    graph = "[0:{}]{},format=yuv420p[v];[0:{}]aresample=48000[a]".format(
                        meta["video_index"], ",".join(vf), meta["audio_index"])
                autocut.run_encode(inputs, graph, dst, length, cfg["encode"], color_args)
            made.setdefault(clip["no"], []).append(dst)
        work_root.cleanup()
    write_post_text(out_dir / "{}_投稿用テキスト.txt".format(autocut.base_stem(src, "_clips")), src, clips, made)
    return [f for files in made.values() for f in files]


def backup(path: Path) -> Path:
    n = 1
    while True:
        old = path.with_name("{}_old{}{}".format(path.stem, n, path.suffix))
        if not old.exists():
            path.rename(old)
            return old
        n += 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="長い動画から、ショート動画の切り抜き候補を探して一覧にします。")
    p.add_argument("video", type=Path, help="元の動画ファイル（mp4 / mov）")
    p.add_argument("--config", type=Path, help="設定ファイル（省略すると clip.py と同じ場所の config.toml）")
    p.add_argument("--paste", action="store_true", help="Claude アプリからコピーした返事を読み込んで、一覧を作る")
    p.add_argument("--dance", action="store_true",
                   help="ダンス・ライブなど喋りのない動画で、音と動きから見せ場を探して一覧を作る（AI を使わないので無料）")
    p.add_argument("--export", nargs="*", metavar="形",
                   help="一覧で「はい」の候補を書き出す。形は tate（縦 9:16）/ yoko（横 16:9）/ square（1:1）/ feed（4:5）。"
                        "複数並べると全部作る。省略すると config.toml の shape")
    p.add_argument("--no-subs", action="store_true", help="（--export のとき）字幕を入れない")
    p.add_argument("--effects", action="store_true",
                   help="（--export のとき）エフェクト・ルールにしたがって、エフェクトを自動でかける")
    p.add_argument("--list", type=Path, help="（--export のとき）別の場所に保存した候補の一覧（CSV）を使う")
    p.add_argument("--auto", action="store_true",
                   help="次にやることを自分で判断して、書き出しまで進める（ドラッグ＆ドロップのアプリ用）")
    p.add_argument("--auto-step", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--redo", action="store_true", help="（API を使う場合）候補の一覧がすでにあっても、AIに選び直してもらう")
    args = p.parse_args(argv)

    src = args.video.expanduser()
    if not src.is_file():
        raise AutocutError("動画ファイルが見つかりません: {}".format(src))
    cfg = autocut.load_config(args.config)
    if src.parent.name == "書き出し" or (src.stem.endswith("_youtube") and src.parent.name.endswith("_autocut")):
        raise AutocutError("これは、このツールで書き出したあとの動画です。元の動画を読み込ませてください。")
    args.auto = args.auto and not args.auto_step
    if args.auto_step:
        args.auto = True  # auto_run の途中の1段階（案内の文だけ変える）
        args.auto_step_only = True
    if args.auto and args.export is None and not getattr(args, "auto_step_only", False):
        return auto_run(src, cfg, args)
    if args.export is not None:
        ensure_module("PIL")  # 文字を描く部品
        ensure_module("cv2", required=False)  # 人物の位置を探す部品。無ければ中央で切り出す
        shapes = parse_shapes(" ".join(args.export)) or parse_shapes(cfg["clips"]["shape"]) or ["tate"]
        out_dir = src.parent / (autocut.base_stem(src, "_clips") + "_clips")
        csv_path = args.list.expanduser() if args.list else out_dir / (autocut.base_stem(src, "_clips") + "_candidates.csv")
        print("▶ 動画を調べています: " + src.name)
        meta = autocut.probe(src)
        transcript_json = out_dir / (autocut.base_stem(src, "_clips") + "_transcript.json")
        if not csv_path.exists() and not args.list:
            if meta["duration"] > WHOLE_MAX:
                raise AutocutError(
                    "候補の一覧がまだありません: {}\n"
                    "長い動画は、先に切り抜き候補を作ってください。\n"
                    "  喋りの動画: いまのコマンドから  --export {} {} を消して実行（文字起こし→Claude に選んでもらう）\n"
                    "  ダンス・ライブ: いまのコマンドから  --export {} {} を消して、代わりに  --dance  を足して実行".format(
                        csv_path, " ".join(args.export), "--effects" if args.effects else "",
                        " ".join(args.export), "--effects" if args.effects else ""))
            # 短い動画は、動画全体を1本のリールとして書き出す
            print("  短い動画（{}）なので、動画全体を1本として書き出します".format(fmt_clock(meta["duration"])))
            out_dir.mkdir(exist_ok=True)
            import speech
            if not transcript_json.exists() and not args.no_subs and speech.whisper_exe():
                try:
                    segs = speech.transcribe(src, meta, cfg["transcribe"], prompt=speech.hint_text(cfg["transcribe"]))
                except AutocutError as e:
                    if "聞き取れません" not in str(e):
                        raise
                    segs = []  # 喋りのない動画（ダンスなど）
                real = sum(len(x["text"]) for x in segs if not speech.is_hallucination(x["text"]))
                if real / max(meta["duration"] / 60, 0.25) < 60:
                    print("  喋りがほとんど聞き取れなかったので、字幕は付けません")
                    segs = []
                transcript_json.write_text(json.dumps(segs, ensure_ascii=False, indent=1), encoding="utf-8")
            write_candidates_csv(csv_path, [{"start": 0.0, "end": meta["duration"], "title": "", "hook": "",
                                             "summary": "", "reason": "動画全体", "description": "", "hashtags": ""}])
        clips = read_candidates_csv(csv_path, meta["duration"], shapes)
        if not clips:
            raise AutocutError("一覧に「使う」が「はい」の候補がありません: {}".format(csv_path))
        print("  {} 本を書き出します（一覧: {}）".format(len(clips), csv_path.name))
        out_dir.mkdir(exist_ok=True)
        segments = None
        if transcript_json.exists() and not args.no_subs:
            segments = json.loads(transcript_json.read_text(encoding="utf-8"))
        use_fx = args.effects or bool(cfg["effects"].get("auto", False))
        if use_fx:
            import effects
            ensure_module("numpy")
            print("  エフェクトを自動でかけます（" + effects.NOTE_18 + "）")
        made = export_clips(src, meta, clips, out_dir / "書き出し", cfg, segments, use_effects=use_fx)
        print("✔ {} 本の動画ができました: {}".format(len(made), out_dir / "書き出し"))
        print("  投稿用テキスト: {}_投稿用テキスト.txt（同じフォルダ）".format(autocut.base_stem(src, "_clips")))
        if segments:
            print("  字幕ファイル  : {}".format(out_dir / "字幕"))
        return 0

    if args.dance:
        return find_dance_clips(src, cfg)

    use_api = has_api_credentials() and not args.paste
    if use_api:
        ensure_module("anthropic")

    out_dir = src.parent / (autocut.base_stem(src, "_clips") + "_clips")
    out_dir.mkdir(exist_ok=True)
    transcript_json = out_dir / (autocut.base_stem(src, "_clips") + "_transcript.json")
    transcript_txt = out_dir / (autocut.base_stem(src, "_clips") + "_transcript.txt")
    csv_path = out_dir / (autocut.base_stem(src, "_clips") + "_candidates.csv")
    prompt_path = out_dir / (autocut.base_stem(src, "_clips") + "_prompt.txt")

    if use_api and csv_path.exists() and not args.redo:
        raise AutocutError(
            "候補の一覧がすでにあります: {}\n"
            "選び直したいときは、コマンドの最後に  --redo  を足してください"
            "（今の一覧は別の名前で残します。AIの料金はもう一度かかります）。".format(csv_path))

    print("▶ 動画を調べています: " + src.name)
    meta = autocut.probe(src)
    print("  長さ {}".format(fmt_clock(meta["duration"])))

    if transcript_json.exists():
        segments = json.loads(transcript_json.read_text(encoding="utf-8"))
        print("▶ 前回の文字起こしを使います: " + transcript_json.name)
    else:
        segments = transcribe(src, meta, cfg["transcribe"])
        transcript_json.write_text(json.dumps(segments, ensure_ascii=False, indent=1), encoding="utf-8")
        transcript_txt.write_text(
            "\n".join("[{}] {}".format(fmt_clock(s["start"]), s["text"]) for s in segments) + "\n",
            encoding="utf-8")
    if getattr(args, "auto_step_only", False) and little_speech(segments, meta["duration"]):
        return 0  # アプリから: 喋りがないので、このあとダンスとして見せ場を探す
    warn_if_little_speech(segments, meta["duration"])

    if args.paste:
        clips = clips_from_answer(read_pasted_answer(), segments, meta["duration"])
    elif use_api:
        clips = find_clips(segments, meta["duration"], cfg["clips"])
    else:
        copied = write_prompt(prompt_path, segments, meta["duration"], cfg["clips"])
        print("✔ Claude への依頼文を作りました: " + str(prompt_path))
        print("  次の手順で、候補を選んでもらってください。")
        if copied:
            print("  1. Claude アプリで新しいチャットを開き、貼り付けて（⌘V）送信する（依頼文はコピー済みです）")
        else:
            print("  1. Claude アプリで新しいチャットを開き、上のファイルをドラッグ＆ドロップして送信する")
        print("  2. 返事のコードブロック右上の「コピー」を押す")
        if not getattr(args, "auto", False):
            print("  3. さっきのコマンドの最後に  --paste  を足して、もう一度実行する")
        return 0
    if not clips:
        raise AutocutError("切り抜きに向いた部分が見つかりませんでした。")
    if csv_path.exists():
        print("  前の一覧は {} として残しました".format(backup(csv_path).name))
    write_candidates_csv(csv_path, clips)

    lo, hi = cfg["clips"]["length_min"], cfg["clips"]["length_max"]
    print("✔ 切り抜き候補を {} 本見つけました".format(len(clips)))
    for i, c in enumerate(clips, 1):
        length = c["end"] - c["start"]
        note = "" if lo - 3 <= length <= hi + 3 else "  ※長さが範囲外"
        print("  {:2d}. {}〜{}（{:.0f}秒） {}{}".format(
            i, fmt_clock(c["start"]), fmt_clock(c["end"]), length, c["title"], note))
    print("  一覧      : " + str(csv_path))
    print("  文字起こし: " + str(transcript_txt))
    return 0


def wait_enter(message: str) -> None:
    print("\n" + message)
    print("（やめるときは control + C）")
    try:
        input()
    except EOFError:
        pass


def auto_run(src: Path, cfg: dict, args) -> int:
    """ドラッグ＆ドロップのアプリ用: 今の状態を見て、次にやることを順に進める"""
    # 追加の部品が入った Python に、最初に切り替えておく（途中で切り替えると最初からやり直しになるため）
    ensure_module("PIL")
    ensure_module("numpy")
    ensure_module("cv2", required=False)
    base = autocut.base_stem(src, "_clips")
    out_dir = src.parent / (base + "_clips")
    csv_path = out_dir / (base + "_candidates.csv")
    extra = ["--config", str(args.config)] if args.config else []

    def export() -> int:
        shapes = str(cfg["clips"].get("shape", "tate")).split()
        return main([str(src), "--export"] + shapes + (["--effects"] if args.effects else []) + extra)

    def confirm_and_export() -> int:
        wait_enter("候補の一覧ができました: {}\n"
                   "Numbers で開いて、使わない候補を「いいえ」にしたり、タイトルを直したりできます\n"
                   "（直したら CSV で同じ名前に上書き保存）。\n"
                   "このまま書き出すときは Enter を押してください。".format(csv_path))
        return export()

    if args.dance:
        if csv_path.exists():
            print("▶ 前に作った見せ場の一覧があります: " + csv_path.name)
            print("  探し直すときは r と入力して Enter、そのまま書き出すときは Enter だけ押してください。")
            try:
                again = input().strip().lower() == "r"
            except EOFError:
                again = False
            if not again:
                return export()
        find_dance_clips(src, cfg)
        return confirm_and_export()

    if csv_path.exists():
        print("▶ 候補の一覧があるので、書き出します（一覧: {}）".format(csv_path.name))
        return export()
    meta = autocut.probe(src)
    if meta["duration"] <= WHOLE_MAX:
        return export()  # 短い動画は、動画全体を1本として書き出す

    # 長い喋りの動画: 文字起こし → Claude に選んでもらう → 書き出す
    main([str(src), "--auto-step"] + extra)
    if not csv_path.exists():
        transcript = out_dir / (base + "_transcript.json")
        segs = json.loads(transcript.read_text(encoding="utf-8")) if transcript.exists() else []
        if little_speech(segs, meta["duration"]):
            print("\n▶ 喋りがほとんどないので、ダンス・ライブとして、音と動きから見せ場を探します")
            find_dance_clips(src, cfg)
            return confirm_and_export()
        wait_enter("Claude アプリで返事が出たら、コードブロック右上の「コピー」を押して、\n"
                   "このウィンドウに戻って Enter を押してください。")
        found = parse_answer(clipboard() or "")
        if found is None:
            found = read_answer_from_terminal(first_line="コピーされている内容が、まだ Claude の返事ではありませんでした。")
        if found is None:
            raise AutocutError("Claude の返事を読み取れませんでした。もう一度、動画をアイコンにドラッグ＆ドロップしてください。")
        segments = json.loads((out_dir / (base + "_transcript.json")).read_text(encoding="utf-8"))
        clips = clips_from_answer(found, segments, meta["duration"])
        if not clips:
            raise AutocutError("切り抜きに向いた部分が見つかりませんでした。")
        write_candidates_csv(csv_path, clips)
        print("✔ 切り抜き候補を {} 本見つけました".format(len(clips)))
        for i, c in enumerate(clips, 1):
            print("  {:2d}. {}〜{}（{:.0f}秒） {}".format(
                i, fmt_clock(c["start"]), fmt_clock(c["end"]), c["end"] - c["start"], c["title"]))
    return confirm_and_export()


def find_dance_clips(src: Path, cfg: dict) -> int:
    import dance
    import telop
    ensure_module("numpy")
    ensure_module("PIL")
    out_dir = src.parent / (autocut.base_stem(src, "_clips") + "_clips")
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / (autocut.base_stem(src, "_clips") + "_candidates.csv")
    graph_path = out_dir / (autocut.base_stem(src, "_clips") + "_見せ場グラフ.png")
    print("▶ 動画を調べています: " + src.name)
    meta = autocut.probe(src)
    print("  長さ {}".format(fmt_clock(meta["duration"])))
    dc = cfg["dance"]
    an = dance.analyze(src, meta, dc)
    if an["scene_cuts"]:
        print("  カメラの切り替えを {} か所見つけました（動きには数えません）".format(len(an["scene_cuts"])))
    # 短い動画で本数を出しすぎないように、動画の長さの半分までに収める
    room = max(1, int(meta["duration"] * 0.5 / float(dc["length_min"])))
    count_max = min(int(dc["count_max"]), room)
    count_min = min(int(dc["count_min"]), count_max)
    if count_max < int(dc["count_min"]):
        print("  動画が短いので、見せ場は {} 本までにします".format(count_max))
    found = dance.pick(an, meta["duration"], dc, count_min, count_max,
                       float(dc["length_min"]), float(dc["length_max"]))
    if not found:
        raise AutocutError("見せ場が見つかりませんでした。")
    found.sort(key=lambda c: -c["score"])
    clips = [{"start": c["start"], "end": c["end"], "title": "", "hook": "",
              "summary": "", "reason": dance.describe(c["parts"]), "description": "", "hashtags": ""}
             for c in found]
    if csv_path.exists():
        print("  前の一覧は {} として残しました".format(backup(csv_path).name))
    write_candidates_csv(csv_path, clips)
    try:
        font = telop.find_font("", telop.MAC_FONTS_MEDIUM)
    except AutocutError:
        font = None
    dance.draw_graph(graph_path, an, found, meta["duration"], font)
    print("✔ 見せ場を {} 本見つけました（盛り上がっている順）".format(len(clips)))
    for i, c in enumerate(clips, 1):
        print("  {:2d}. {}〜{}（{:.0f}秒） {}".format(
            i, fmt_clock(c["start"]), fmt_clock(c["end"]), c["end"] - c["start"], c["reason"]))
    print("  一覧  : " + str(csv_path))
    print("  グラフ: " + str(graph_path))
    print("  タイトルを入れたいときは、一覧の「タイトル案」に書いてください（空ならタイトルなし）。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AutocutError as e:
        print("\n✖ " + str(e), file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n中断しました。", file=sys.stderr)
        sys.exit(130)
