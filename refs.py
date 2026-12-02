#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""refs — 参考動画を解析して「編集ルール」を作るツール

使い方:
    python3 refs.py 参考動画のフォルダ            … 解析して、Claude への依頼文を作る
    python3 refs.py 参考動画のフォルダ --paste    … Claude の返事を読み込んで、編集ルールを保存する

流れ:
  1. 数字で測れること（カットの長さ・ビートとの合い方・明るさ・色・音量）をツールが測る
  2. 見た目のこと（テロップの色・大きさ・位置など）は、動画から取り出した静止画を Claude アプリに見てもらう
  3. Claude の返事を読み込むと、編集ルール（editing_rules.md）と設定（rules.toml）ができる
     → 以後、autocut.py と clip.py は自動でこのルールを使う
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

import autocut
from autocut import AutocutError, RULES_DIR

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}

# Claude に決めてもらう見た目の項目（rules.toml に書く）
LOOK_SCHEMA = """{
  "rules_markdown": "編集ルール（Markdown）。下の観点ごとに、次に別の動画を編集するときそのまま使える具体的な書き方で",
  "title":    {"size": 数字, "color": "#RRGGBB", "outline": "#RRGGBB", "outline_width": 数字,
               "band": "#RRGGBBAA か 空文字", "position_tate": 数字, "position_yoko": 数字, "seconds": 数字},
  "subtitle": {"size": 数字, "color": "#RRGGBB", "outline": "#RRGGBB", "outline_width": 数字,
               "band": "#RRGGBBAA か 空文字", "position_tate": 数字, "position_yoko": 数字, "max_chars": 数字},
  "effects":  {"allowed": [下の一覧の番号], "strength": "弱 か 中 か 強", "style": 38 か 0}
}"""

PROMPT_HEAD = """\
あなたは、ショート動画（リール・TikTok・YouTubeショート）の編集者です。
私が「こういう編集にしたい」と思って集めた参考動画を、ツールで解析しました。
数字で測った結果を下に書きます。また、各動画から取り出した静止画を1枚ずつ添付しています
（左上から順に、0秒・0.5秒・1秒…3秒の冒頭のコマと、そのあと動画全体から等間隔のコマ。各コマの左上に秒数）。

これらをもとに、私の「編集ルール」を作ってください。

観点:
- カットのテンポ（平均ショット長・ビートとの合い方）
- テロップ（タイトル）: 文字の雰囲気、大きさ、色、縁取り・影・帯、表示位置、出るタイミング
- 字幕: 1行の文字数、改行の仕方、強調される言葉の扱い
- 色味: 明るさ、彩度、暖色／寒色
- ズーム・パン・トランジションの種類と頻度（静止画から分かる範囲で）
- 構成: 最初の3秒で何を見せているか、終わり方
- 音: 音量感
- エフェクト: 次の一覧のうち、参考動画で使われている（または雰囲気に合う）ものを選ぶ。
  17 パンチズーム / 21 スムーズプッシュイン / 22 ワイドプルアウト / 23 ダイナミックチルト /
  28 フラッシュカット / 30 スピントランジション / 32 ズームスルー / 40 デジタルグリッチ /
  38 フィルムロール（様式。フィルム風の動画のときだけ style に 38、それ以外は 0）
  使われている強さの印象を strength に（弱・中・強）

ルールは、次に別の動画を編集するときにそのまま当てはめられるよう、具体的な数値（秒・px・色コード）で書いてください。
動画によって違うところは、多い方の傾向を採用し、その旨を書いてください。
静止画から判断できないことは、推測だと分かるように書いてください。フォントの名前は分からなければ雰囲気で書いてください。

数値の決まり:
- 文字の大きさ（size）は、画面の短い辺を 1080px としたときのピクセル数（例: 字幕 64、タイトル 96）
- 位置（position_tate / position_yoko）は、文字の中心が画面の上から何％にあるか（縦の動画 / 横の動画）
- 縁取りの太さ（outline_width）も 1080px 基準のピクセル数。縁取りがなければ 0
- band は文字の後ろの帯の色。帯がなければ ""（空文字）。半透明なら後ろ2桁に透明度（例 "#000000AA"）
- タイトルの seconds は、最初に出しておく秒数（ずっと出ているなら 999）
- 字幕の max_chars は、1つの字幕に入れる最大の文字数（2行まで）

答えは、下の形のJSONだけを、コードブロックに入れて返してください。前置きや説明の文章は不要です。
"""


# ------------------------------------------------------------
# 測る
# ------------------------------------------------------------
def probe(path: Path) -> dict:
    r = autocut.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)])
    if r.returncode != 0:
        raise AutocutError("動画を読めませんでした: {}".format(path.name))
    info = json.loads(r.stdout)
    video = next((s for s in info["streams"] if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    audio = next((s for s in info["streams"] if s.get("codec_type") == "audio"), None)
    if video is None:
        raise AutocutError("映像が入っていません: {}".format(path.name))
    w, h = video.get("width"), video.get("height")
    rot = 0
    for side in video.get("side_data_list", []):
        rot = side.get("rotation", rot)
    if abs(int(float(video.get("tags", {}).get("rotate", rot)))) % 180 == 90:
        w, h = h, w
    return {"duration": float(info["format"]["duration"]), "width": w, "height": h,
            "video_index": video["index"], "audio_index": audio["index"] if audio else None,
            "fps": autocut.probe(path)["fps"] if audio else autocut.snap_fps(30.0)}


def onsets(src: Path, meta: dict) -> list:
    """音が強く鳴った瞬間（ビート）の時間"""
    if meta["audio_index"] is None:
        return []
    import dance
    import numpy as np
    _, _, (flux, step) = dance.measure_audio(src, meta, int(meta["duration"] / dance.STEP))
    if len(flux) < 5:
        return []
    level = np.percentile(flux, 85)
    peaks = [i for i in range(1, len(flux) - 1)
             if flux[i] >= level and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]]
    return [i * step for i in peaks]


def color_stats(src: Path, meta: dict) -> dict:
    import numpy as np
    w = 160
    h = max(2, int(round(meta["height"] * w / meta["width"] / 2)) * 2)
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-map", "0:{}".format(meta["video_index"]),
                        "-vf", "fps=1,scale={}:{}".format(w, h), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = len(r.stdout) // (w * h * 3)
    if n == 0:
        return {}
    px = np.frombuffer(r.stdout[:n * w * h * 3], dtype=np.uint8).reshape(-1, 3).astype(np.float32)
    rr, gg, bb = px[:, 0], px[:, 1], px[:, 2]
    mx, mn = px.max(axis=1), px.min(axis=1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    luma = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb
    return {"brightness": float(luma.mean()), "saturation": float(sat.mean() * 100),
            "warmth": float(rr.mean() - bb.mean()), "contrast": float(luma.std())}


def loudness(src: Path, meta: dict):
    if meta["audio_index"] is None:
        return None
    r = autocut.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(src), "-map", "0:{}".format(meta["audio_index"]),
                     "-af", "ebur128", "-f", "null", "-"])
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr)
    return float(m[-1]) if m else None


def contact_sheet(src: Path, meta: dict, dst: Path) -> None:
    """冒頭3秒のコマと、全体から等間隔のコマを1枚の画像に並べる（Claude に見てもらう用）"""
    from PIL import Image, ImageDraw, ImageFont
    import telop
    d = meta["duration"]
    times = [t for t in (0, 0.5, 1, 1.5, 2, 2.5, 3) if t < d]
    rest = [3 + (d - 3) * (k + 0.5) / 8 for k in range(8)] if d > 4 else []
    times += rest
    tw = 270 if meta["height"] >= meta["width"] else 360
    th = int(round(tw * meta["height"] / meta["width"]))
    cols = 5
    rows = -(-len(times) // cols)
    sheet = Image.new("RGB", (cols * tw, rows * th), (20, 20, 20))
    try:
        font = telop.load_font(telop.find_font("", telop.MAC_FONTS_MEDIUM), 22)
    except Exception:
        font = ImageFont.load_default()
    for k, t in enumerate(times):
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", "{:.2f}".format(t), "-i", str(src),
                            "-map", "0:{}".format(meta["video_index"]), "-frames:v", "1",
                            "-vf", "scale={}:{}".format(tw, th), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if len(r.stdout) < tw * th * 3:
            continue
        img = Image.frombytes("RGB", (tw, th), r.stdout[:tw * th * 3])
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 70, 30], fill=(0, 0, 0))
        draw.text((6, 3), "{:.1f}秒".format(t), fill=(255, 220, 0), font=font)
        sheet.paste(img, ((k % cols) * tw, (k // cols) * th))
    sheet.save(dst, quality=88)


def analyze(src: Path, out_dir: Path, index: int) -> dict:
    import clip as cliptool
    meta = probe(src)
    d = meta["duration"]
    cuts = cliptool.scene_cuts(src, meta, 0.0, d)
    bounds = [0.0] + cuts + [d]
    shots = [b - a for a, b in zip(bounds, bounds[1:]) if b - a > 0.05]
    beats = onsets(src, meta)
    on_beat = None
    if cuts and beats:
        hits = sum(1 for c in cuts if any(abs(c - b) <= 0.08 for b in beats))
        # 偶然でも合ってしまう割合と比べる
        chance = min(1.0, len(beats) * 0.16 / max(d, 1e-6))
        on_beat = {"ratio": hits / len(cuts), "chance": chance}
    sheet = out_dir / "参考{:02d}_コマ.jpg".format(index)
    contact_sheet(src, meta, sheet)
    return {"name": src.name, "duration": d, "size": "{}x{}".format(meta["width"], meta["height"]),
            "vertical": meta["height"] > meta["width"], "cuts": len(cuts),
            "shot_mean": statistics.mean(shots) if shots else d,
            "shot_median": statistics.median(shots) if shots else d,
            "first_cut": cuts[0] if cuts else None, "on_beat": on_beat,
            "color": color_stats(src, meta), "lufs": loudness(src, meta), "sheet": sheet.name}


# ------------------------------------------------------------
# まとめる
# ------------------------------------------------------------
def med(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def measured_markdown(results: list) -> str:
    lines = ["## 測った結果（ツールが計測）", "",
             "| 動画 | 長さ | 形 | カット数 | 平均ショット | ビートに合ったカット | 明るさ | 彩度 | 暖かさ | 音量 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        ob = r["on_beat"]
        beat = "{:.0f}%（偶然なら{:.0f}%）".format(ob["ratio"] * 100, ob["chance"] * 100) if ob else "—"
        c = r["color"]
        lines.append("| {} | {:.1f}秒 | {}{} | {} | {:.2f}秒 | {} | {:.0f} | {:.0f}% | {:+.0f} | {} |".format(
            r["name"], r["duration"], r["size"], "（縦）" if r["vertical"] else "", r["cuts"], r["shot_mean"], beat,
            c.get("brightness", 0), c.get("saturation", 0), c.get("warmth", 0),
            "{:.1f} LUFS".format(r["lufs"]) if r["lufs"] is not None else "—"))
    shot = med([r["shot_median"] for r in results])
    lines += ["", "- 明るさは 0〜255（128 がふつう）、彩度は 0〜100%、暖かさは 赤−青（＋なら暖色、−なら寒色）",
              "- 音量は LUFS（SNS は -14 前後が一般的。数字が大きいほど大きい）",
              "- 全体の傾向: ショットの長さ（中央値）約 {:.1f} 秒".format(shot) if shot else ""]
    return "\n".join(lines)


def tempo_settings(results: list) -> dict:
    """カットのテンポから、無音カットの強さを決める"""
    shot = med([r["shot_median"] for r in results]) or 3.0
    if shot < 1.5:      # とても速い
        return {"min_silence": 0.3, "pad_before": 0.06, "pad_after": 0.1}
    if shot < 3.0:      # 速い
        return {"min_silence": 0.4, "pad_before": 0.1, "pad_after": 0.15}
    if shot < 6.0:      # ふつう
        return {"min_silence": 0.6, "pad_before": 0.15, "pad_after": 0.25}
    return {"min_silence": 0.9, "pad_before": 0.2, "pad_after": 0.35}  # ゆったり


def toml_value(v) -> str:
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(int(v)) if float(v).is_integer() else "{:g}".format(v)
    return json.dumps(str(v), ensure_ascii=False)


def write_rules_toml(path: Path, sections: dict) -> None:
    lines = ["# 参考動画から作った編集ルール（refs.py が作成）。",
             "# config.toml より優先されます。使わないときは、このファイルを別の場所に移してください。",
             "# 数字を書きかえて調整しても大丈夫です。", ""]
    for name, values in sections.items():
        if not values:
            continue
        lines.append("[{}]".format(name))
        lines += ["{} = {}".format(k, toml_value(v)) for k, v in values.items()]
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


LOOK_KEYS = {
    "title": {"size": int, "color": str, "outline": str, "outline_width": int, "band": str,
              "position_tate": float, "position_yoko": float, "seconds": float},
    "subtitle": {"size": int, "color": str, "outline": str, "outline_width": int, "band": str,
                 "position_tate": float, "position_yoko": float, "max_chars": int},
}


def clean_effects(raw: dict) -> dict:
    import effects
    fx = raw.get("effects") or {}
    out = {}
    try:
        allowed = [int(x) for x in fx.get("allowed", []) if int(x) in effects.AUTO and int(x) != 38]
    except (TypeError, ValueError):
        allowed = []
    if allowed:
        out["allowed"] = allowed
    if str(fx.get("strength", "")).strip() in effects.STRENGTH:
        out["strength"] = str(fx["strength"]).strip()
    try:
        out["style"] = 38 if int(fx.get("style", 0) or 0) == 38 else 0
    except (TypeError, ValueError):
        pass
    return out


def clean_look(raw: dict) -> dict:
    """Claude の返事から、使える値だけを取り出す（形がおかしいものは捨てる）"""
    import telop
    out = {}
    for sec, keys in LOOK_KEYS.items():
        got = {}
        for k, typ in keys.items():
            v = (raw.get(sec) or {}).get(k)
            if v is None:
                continue
            try:
                if typ is str:
                    v = str(v).strip()
                    if v:
                        telop.parse_color(v)  # 色の書き方を確かめる
                else:
                    v = typ(float(v))
            except (ValueError, TypeError, AutocutError):
                continue
            got[k] = v
        if sec == "subtitle" and "max_chars" in got:
            got["max_chars"] = max(8, min(40, got["max_chars"]))
        for k in ("position_tate", "position_yoko"):
            if k in got:
                got[k] = max(3.0, min(97.0, got[k]))
        out[sec] = got
    return out


# ------------------------------------------------------------
# メイン
# ------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="参考動画を解析して、編集ルールを作ります。")
    p.add_argument("folder", type=Path, help="参考動画を入れたフォルダ（3〜5本）")
    p.add_argument("--paste", action="store_true", help="Claude アプリからコピーした返事を読み込んで、編集ルールを保存する")
    args = p.parse_args(argv)

    import speech
    speech.ensure_module("PIL")
    speech.ensure_module("numpy")
    folder = args.folder.expanduser()
    if not folder.is_dir():
        raise AutocutError("フォルダが見つかりません: {}（動画ではなく、動画を入れたフォルダを指定してください）".format(folder))
    RULES_DIR.mkdir(exist_ok=True)
    work = RULES_DIR / "解析"
    work.mkdir(exist_ok=True)
    data_path = work / "measured.json"
    prompt_path = work / "Claudeへの依頼文.txt"

    if args.paste:
        import clip as cliptool
        if not data_path.exists():
            raise AutocutError("先に、--paste を付けずに実行して解析してください。")
        results = json.loads(data_path.read_text(encoding="utf-8"))
        def parse_rules(text):
            try:
                data = json.loads(text[text.find("{"):text.rfind("}") + 1])
            except ValueError:
                return None
            return data if isinstance(data, dict) and ("title" in data or "subtitle" in data) else None

        raw = parse_rules(cliptool.clipboard() or "")
        if raw is None:
            raw = cliptool.read_answer_from_terminal(parse_rules)
        if raw is None:
            raise AutocutError("Claude の返事（JSON）を読み取れませんでした。\n"
                               "返事のコードブロック右上の「コピー」を押してから、もう一度実行してください。")
        look = clean_look(raw)
        sections = {"silence": tempo_settings(results), "title": look["title"], "subtitle": look["subtitle"],
                    "effects": clean_effects(raw)}
        rules_toml = RULES_DIR / "rules.toml"
        if rules_toml.exists():
            rules_toml.replace(RULES_DIR / "rules_old.toml")
        write_rules_toml(rules_toml, sections)
        md = ["# 編集ルール", "", "参考動画: " + "、".join(r["name"] for r in results), "",
              str(raw.get("rules_markdown", "")).strip(), "", measured_markdown(results), "",
              "## ツールに反映した設定（rules.toml）", "", "```toml", rules_toml.read_text(encoding="utf-8"), "```", ""]
        (RULES_DIR / "editing_rules.md").write_text("\n".join(md), encoding="utf-8")
        print("✔ 編集ルールを保存しました")
        print("  ルール: " + str(RULES_DIR / "editing_rules.md"))
        print("  設定  : " + str(rules_toml))
        for sec, vals in sections.items():
            print("  [{}] ".format(sec) + "、".join("{}={}".format(k, toml_value(v)) for k, v in vals.items()))
        print("  これから autocut.py / clip.py で書き出すと、このルールが使われます。")
        return 0

    videos = sorted(f for f in folder.iterdir() if f.suffix.lower() in VIDEO_EXT and not f.name.startswith("."))
    if not videos:
        raise AutocutError("フォルダに動画が入っていません: {}".format(folder))
    if len(videos) > 8:
        print("  動画が多いので、最初の8本だけ解析します")
        videos = videos[:8]
    results = []
    for i, v in enumerate(videos, 1):
        print("▶ {}/{} 解析しています: {}".format(i, len(videos), v.name))
        try:
            r = analyze(v, work, i)
        except AutocutError as e:
            print("  ※ とばしました: " + str(e))
            continue
        ob = r["on_beat"]
        print("  長さ {:.1f}秒 / カット {}回 / 平均ショット {:.2f}秒{}".format(
            r["duration"], r["cuts"], r["shot_mean"],
            " / ビートに合ったカット {:.0f}%".format(ob["ratio"] * 100) if ob else ""))
        results.append(r)
    if not results:
        raise AutocutError("解析できた動画がありませんでした。")
    data_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    prompt = "\n\n".join([PROMPT_HEAD.strip(), "```json\n" + LOOK_SCHEMA + "\n```", measured_markdown(results)]) + "\n"
    prompt_path.write_text(prompt, encoding="utf-8")
    import clip as cliptool
    copied = cliptool.clipboard(prompt) is not None
    print("✔ 解析しました（{}本）".format(len(results)))
    print("  静止画: " + str(work) + "（参考01_コマ.jpg …）")
    print("  次の手順で、見た目のルールを Claude に決めてもらってください。")
    print("  1. Claude アプリで新しいチャットを開き、上のフォルダの「参考○○_コマ.jpg」を全部ドラッグ＆ドロップする")
    if copied:
        print("  2. 入力欄で貼り付けて（⌘V）送信する（依頼文はコピー済みです）")
    else:
        print("  2. 「Claudeへの依頼文.txt」の中身を貼り付けて送信する")
    print("  3. 返事のコードブロック右上の「コピー」を押す")
    print("  4. さっきのコマンドの最後に  --paste  を足して、もう一度実行する")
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
