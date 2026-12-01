# -*- coding: utf-8 -*-
"""effects — エフェクト・ルール集（Effect_rules）のエフェクトを、切り抜き動画に自動でかける部品

・40件のカタログを持ち、そのうち「どの素材にも自動でかけられるもの」を実装しています。
・全体ルール（2〜4種類まで、トランジションは3回まで、冒頭3秒はフック…）と
  選択ガイド（冒頭・場面転換・中盤・まとめ）にしたがって、自動で選びます。
・選んだ結果は一覧（CSV）に書き出し、「使う」を「いいえ」にしたり、強さを変えたりできます。
"""
from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

# ------------------------------------------------------------
# カタログ（id, 名前, カテゴリ, 種類, 自動でかけられるか）
#   種類: hook=冒頭のフック / transition=切り替え / motion=動き / end=締め / style=様式 / layout / cutout
# ------------------------------------------------------------
CATALOG = {
    1: ("枠から飛び出す", 1, "cutout", False), 2: ("テキストの前後移動", 1, "cutout", False),
    3: ("3Dポップアップ", 1, "layout", False), 4: ("切り抜きジャンプ", 1, "cutout", False),
    5: ("奥行きパララックス", 1, "layout", False), 6: ("画面破り", 1, "transition", False),
    7: ("クローン増殖", 1, "cutout", False), 8: ("写真から飛び出す", 1, "cutout", False),
    9: ("フローティング動画", 2, "layout", False), 10: ("スマホ画面イン", 2, "layout", False),
    11: ("2画面スプリット", 2, "layout", False), 12: ("3連続フレーム", 2, "layout", False),
    13: ("カードシャッフル", 2, "layout", False), 14: ("スクロールギャラリー", 2, "layout", False),
    15: ("Before / After", 2, "layout", False), 16: ("無限フレーム", 2, "layout", False),
    17: ("パンチズーム", 3, "hook", True), 18: ("自動追従カメラ", 3, "motion", False),
    19: ("めまいズーム", 3, "cutout", False), 20: ("3D回り込み", 3, "layout", False),
    21: ("スムーズプッシュイン", 3, "motion", True), 22: ("ワイドプルアウト", 3, "end", True),
    23: ("ダイナミックチルト", 3, "motion", True), 24: ("フォーカスシフト", 3, "cutout", False),
    25: ("マッチカット", 4, "transition", False), 26: ("手のひらトランジション", 4, "transition", False),
    27: ("オブジェクトワイプ", 4, "transition", False), 28: ("フラッシュカット", 4, "transition", True),
    29: ("スピードランプ", 4, "motion", False), 30: ("スピントランジション", 4, "transition", True),
    31: ("ページめくり", 4, "transition", False), 32: ("ズームスルー", 4, "transition", True),
    33: ("雑誌の表紙風", 5, "style", False), 34: ("コミックフリーズ", 5, "style", False),
    35: ("ポラロイドアニメ", 5, "layout", False), 36: ("スクラップブック", 5, "layout", False),
    37: ("手描きトレース", 5, "cutout", False), 38: ("フィルムロール", 5, "style", True),
    39: ("カラーポップ", 5, "cutout", False), 40: ("デジタルグリッチ", 5, "hook", True),
}
AUTO = [i for i, v in CATALOG.items() if v[3]]
TRANSITIONS = [i for i, v in CATALOG.items() if 25 <= i <= 32]
# 18 は縦に切り出すときに、すでに自動で使っている（[crop] follow）
NOTE_18 = "18 自動追従カメラは、縦・正方形に切り出すときに自動で使われます（config.toml の [crop] follow）"

STRENGTH = {"弱": 0.6, "中": 1.0, "強": 1.5}
CSV_COLUMNS = ["使う", "ID", "名前", "開始", "終了", "強さ", "メモ"]


def name(i: int) -> str:
    return CATALOG[i][0]


# ------------------------------------------------------------
# 選ぶ
# ------------------------------------------------------------
def onsets(src: Path, meta: dict, start: float, length: float) -> list:
    """クリップ内で、音が強く鳴った瞬間（ビート）を、強い順に [(時間, 強さ), ...] で返す"""
    try:
        import numpy as np
    except ImportError:
        return []
    rate, hop = 11025, 220  # 0.02秒ごと
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", "{:.3f}".format(start), "-t", "{:.3f}".format(length),
                        "-i", str(src), "-map", "0:{}".format(meta["audio_index"]), "-ac", "1",
                        "-ar", str(rate), "-f", "s16le", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    x = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    n = len(x) // hop
    if n < 10:
        return []
    db = 20 * np.log10(np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-6)
    rise = np.maximum(np.diff(db, prepend=db[0]), 0)
    level = np.percentile(rise, 92)
    peaks = [(i * hop / rate, float(rise[i])) for i in range(1, n - 1)
             if rise[i] >= level and rise[i] >= rise[i - 1] and rise[i] >= rise[i + 1] and rise[i] > 3]
    return sorted(peaks, key=lambda p: -p[1])


def plan(length: float, kind: str, cfg: dict, scene_cuts: list, beats: list, subs: list) -> list:
    """全体ルールと選択ガイドにしたがって、エフェクトを選ぶ。
    kind: "talk"（喋り）または "music"（ダンス・ライブ）
    返り値: [{"id", "start", "end", "strength", "memo"}, ...]（時間はクリップの頭からの秒）"""
    allowed = [int(i) for i in cfg.get("allowed", AUTO) if int(i) in AUTO]
    strength = str(cfg.get("strength", "中"))
    max_types = max(1, min(4, int(cfg.get("max_types", 3))))
    max_trans = max(0, min(3, int(cfg.get("max_transitions", 3))))
    style = int(cfg.get("style", 0) or 0)
    out, types = [], []

    def can_use(i):
        return i in allowed and (i in types or len(types) < max_types)

    def busy(a, b):
        # 様式（動画全体にかかるもの）とは重ねてよい
        return any(not (b <= e["start"] or a >= e["end"]) for e in out if CATALOG[e["id"]][2] != "style")

    def add(i, a, b, memo):
        a, b = max(0.0, a), min(length, b)
        if b - a < 0.05 or busy(a, b):
            return False
        out.append({"id": i, "start": round(a, 2), "end": round(b, 2), "strength": strength, "memo": memo})
        if i not in types:
            types.append(i)
        return True

    # 様式（1本に1つだけ）
    if style in AUTO and CATALOG[style][2] == "style":
        out.append({"id": style, "start": 0.0, "end": round(length, 2), "strength": strength, "memo": "様式（全体）"})
        types.append(style)

    # 1) 冒頭3秒はフック優先
    first_word = next((s[0] for s in subs if s[0] < 3.0), None)
    first_beat = next((t for t, _ in sorted(beats) if t < 3.0), None)
    hook_order = [17, 28, 40] if kind == "talk" else [40, 17, 28]
    for i in hook_order:
        if not can_use(i):
            continue
        t = first_word if kind == "talk" and first_word is not None else (first_beat if first_beat is not None else 0.3)
        t = min(max(t, 0.15), 2.5)
        if i == 17 and add(i, t, t + 0.45, "冒頭のフック"):
            break
        if i == 28 and add(i, max(0.0, t - 0.1), t + 0.15, "冒頭のフック"):
            break
        if i == 40 and add(i, t, t + 0.25, "冒頭のフック"):
            break

    # 2) 場面転換（トランジションは最大3回）: カメラの切り替え、なければ話の区切り
    points = [c for c in scene_cuts if 2.0 < c < length - 1.0]
    if not points and kind == "talk":
        gaps = [(subs[k + 1][0] - subs[k][1], subs[k + 1][0]) for k in range(len(subs) - 1)]
        points = [t for g, t in sorted(gaps, reverse=True) if g >= 0.5 and 3.0 < t < length - 2.0]
    if not points and kind == "music":
        points = [t for t, _ in beats if 4.0 < t < length - 2.0][:2]
    chosen = []
    for t in sorted(points):
        if all(abs(t - c) >= 4.0 for c in chosen):
            chosen.append(t)
    trans_order = [i for i in (32, 28, 30) if i in allowed]
    count = 0
    for k, t in enumerate(chosen):
        if count >= max_trans:
            break
        for i in trans_order[k % max(1, len(trans_order)):] + trans_order[:k % max(1, len(trans_order))]:
            if not can_use(i):
                continue
            win = {32: (0.3, 0.3), 30: (0.3, 0.3), 28: (0.1, 0.15)}[i]
            if add(i, t - win[0], t + win[1], "場面転換"):
                count += 1
                break

    # 3) 中盤で動きをつける
    if kind == "talk" and can_use(21):
        # 区切りの間で、いちばん長いところでゆっくり寄る
        marks = sorted([0.0, length] + [e["start"] for e in out] + [e["end"] for e in out])
        spans = sorted(((b - a, a, b) for a, b in zip(marks, marks[1:]) if b - a >= 3.0), reverse=True)
        for _, a, b in spans[:2]:
            # 最後まで続くときは、動画の終わりまで寄ったままにする（途中で急に戻らないように）
            add(21, a + 0.2, length if b >= length - 0.01 else b - 0.1, "中盤（ゆっくり寄る）")
    if kind == "music":
        if can_use(17):
            n = 0
            used = []
            for t, _ in beats:
                if any(abs(t - u) < 2.0 for u in used):
                    continue  # 続けざまに寄りすぎないよう、2秒は空ける
                if 3.0 < t < length - 1.0 and add(17, t, t + 0.45, "ビートに合わせて"):
                    used.append(t)
                    n += 1
                if n >= max(2, int(length / 8)):
                    break
        if can_use(23):
            for t, _ in beats:
                if 3.0 < t < length - 1.0 and add(23, t, t + 0.6, "中盤（勢い）"):
                    break

    # 4) まとめ・余韻
    if length >= 8 and can_use(22):
        add(22, length - 2.0, length, "まとめ（引いて締める）")
    return sorted(out, key=lambda e: e["start"])


# ------------------------------------------------------------
# 一覧（CSV）
# ------------------------------------------------------------
def write_csv(path: Path, entries: list, span: dict) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for e in entries:
            w.writerow(["はい", e["id"], name(e["id"]), "{:.2f}".format(e["start"]), "{:.2f}".format(e["end"]),
                        e["strength"], e.get("memo", "")])
    path.with_suffix(".json").write_text(json.dumps(span), encoding="utf-8")


def read_csv(path: Path, span: dict):
    """手で直した一覧があれば読む。クリップの開始・終了が変わっていたら None（作り直す）"""
    info = path.with_suffix(".json")
    if not path.exists() or not info.exists():
        return None
    try:
        if json.loads(info.read_text(encoding="utf-8")) != span:
            return None
    except ValueError:
        return None
    entries = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("使う") or "").strip() in ("いいえ", "no", "×", "x", "0", ""):
                continue
            try:
                i = int(float(row["ID"]))
                a, b = float(row["開始"]), float(row["終了"])
            except (KeyError, TypeError, ValueError):
                continue
            if i in AUTO and b > a:
                entries.append({"id": i, "start": a, "end": b, "strength": (row.get("強さ") or "中").strip(),
                                "memo": row.get("メモ", "")})
    return entries


# ------------------------------------------------------------
# ffmpeg のフィルタにする
# ------------------------------------------------------------
def _s(x: str) -> str:
    """0〜1 をなめらかに（イーズイン・アウト）"""
    return "(({0})*({0})*(3-2*({0})))".format(x)


def _u(a: float, b: float) -> str:
    """t が a→b のとき 0→1"""
    return "clip((t-{:.4f})/{:.4f},0,1)".format(a, max(1e-3, b - a))


def cover(theta: str, w: int, h: int) -> str:
    """角度 theta だけ回しても画面の角に黒が出ないために、追加で寄る量"""
    ratio = max(w, h) / min(w, h)
    return "(abs(cos({t}))+{r:.4f}*abs(sin({t}))-1)".format(t=theta, r=ratio)


def filters(entries: list, w: int, h: int) -> list:
    """エフェクトを、書き出しサイズ（w×h）の映像にかける ffmpeg のフィルタの並び"""
    zoom, rot, bright = [], [], []
    extra = []
    for e in entries:
        k = STRENGTH.get(str(e["strength"]), 1.0)
        a, b, i = float(e["start"]), float(e["end"]), int(e["id"])
        if i == 17:   # パンチズーム: 一瞬でグッと寄って、すぐ戻る
            r = 0.07
            zoom.append("{amp}*if(lt(t,{a}),0,if(lt(t,{p}),(t-{a})/{r},if(lt(t,{b}),1-{s},0)))".format(
                amp=0.16 * k, a=a, p=a + r, b=b, r=r, s=_s(_u(a + r, b))))
        elif i == 21:  # スムーズプッシュイン: ゆっくり寄って、そのまま
            zoom.append("{amp}*between(t,{a},{b})*{s}".format(amp=0.12 * k, a=a, b=b, s=_s(_u(a, b))))
        elif i == 22:  # ワイドプルアウト: 寄った状態から引いて全景へ
            zoom.append("{amp}*between(t,{a},{b})*(1-{s})".format(amp=0.25 * k, a=a, b=b, s=_s(_u(a, b))))
        elif i == 23:  # ダイナミックチルト: 傾きながら勢いをつける（角が見えないよう少し寄る）
            theta = "({ang}*between(t,{a},{b})*sin(PI*{u}))".format(ang=0.07 * k, a=a, b=b, u=_u(a, b))
            rot.append(theta)
            zoom.append(cover(theta, w, h))
        elif i == 28:  # フラッシュカット: 白く飛ばして切り替える
            c = (a + b) / 2
            bright.append("{amp}*between(t,{a},{b})*(1-abs(t-{c})/{hw})".format(
                amp=0.9 * min(k, 1.1), a=a, b=b, c=c, hw=max(0.02, (b - a) / 2)))
        elif i == 30:  # スピントランジション: 回転しながら切り替える
            c = (a + b) / 2
            theta = "(between(t,{a},{b})*2*PI*{s})".format(a=a, b=b, s=_s(_u(a, b)))
            rot.append(theta)
            zoom.append(cover(theta, w, h))
            extra.append("gblur=sigma={:.1f}:enable='between(t,{:.3f},{:.3f})'".format(6 * k, c - 0.12, c + 0.12))
        elif i == 32:  # ズームスルー: 突っ込むように寄って、次の場面で抜ける
            c = (a + b) / 2
            zoom.append("{amp}*(between(t,{a},{c})*{s1}+between(t,{c},{b})*(1-{s2}))".format(
                amp=1.2 * min(k, 1.3), a=a, b=b, c=c, s1=_s(_u(a, c)), s2=_s(_u(c, b))))
            extra.append("gblur=sigma={:.1f}:enable='between(t,{:.3f},{:.3f})'".format(8 * k, c - 0.1, c + 0.1))
        elif i == 40:  # デジタルグリッチ: RGBずれとノイズ（0.3秒以内）
            b = min(b, a + 0.3)
            px = max(2, int(14 * k * w / 1080))
            en = "enable='between(t,{:.3f},{:.3f})'".format(a, b)
            extra += ["rgbashift=rh={}:bh={}:gv={}:{}".format(px, -px, px // 2, en),
                      "noise=alls={}:allf=t:{}".format(int(40 * k), en)]
        elif i == 38:  # フィルムロール: 色味・粒子・周辺減光と、両端のフィルムの穴
            extra += ["curves=preset=vintage", "noise=alls={}:allf=t+u".format(int(10 * k)),
                      "vignette=PI/5"] + film_holes(w, h)
    out = []
    # 順番: 大きくする → 回す → 画面サイズに切り取る（回したときに角が欠けないように）
    if zoom:
        z = "(1+{})".format("+".join(zoom))
        out.append("scale=w='trunc({w}*{z}/2)*2':h='trunc({h}*{z}/2)*2':eval=frame".format(w=w, h=h, z=z))
    if rot:
        out.append("rotate=a='{}':fillcolor=black".format("+".join(rot)))
    if zoom:
        out.append("crop={}:{}:(iw-{})/2:(ih-{})/2".format(w, h, w, h))
    if bright:
        out.append("eq=brightness='{}':eval=frame".format("+".join(bright)))
    return out + extra


def film_holes(w: int, h: int) -> list:
    band = max(24, int(w * 0.055))
    hole_w, hole_h = int(band * 0.55), int(band * 0.38)
    step = int(band * 0.9)
    f = ["drawbox=x=0:y=0:w={}:h={}:color=black@0.92:t=fill".format(band, h),
         "drawbox=x={}:y=0:w={}:h={}:color=black@0.92:t=fill".format(w - band, band, h)]
    y = step // 2
    while y < h - hole_h:
        for x in ((band - hole_w) // 2, w - band + (band - hole_w) // 2):
            f.append("drawbox=x={}:y={}:w={}:h={}:color=0xEEEEEE@0.9:t=fill".format(x, y, hole_w, hole_h))
        y += step
    return f


def describe(entries: list) -> str:
    if not entries:
        return "なし"
    return "、".join("{} {}（{:.1f}〜{:.1f}秒）".format(e["id"], name(e["id"]), e["start"], e["end"]) for e in entries)


def unused_note() -> str:
    return "自動でかけられないもの（素材や撮影の工夫が必要）: " + "、".join(
        "{} {}".format(i, v[0]) for i, v in CATALOG.items() if not v[3] and i != 18)

