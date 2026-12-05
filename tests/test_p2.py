import numpy as np
import pytest

from koelrc import evaluate, vad


def test_hysteresis_basic_and_pad():
    p = np.array([0] * 10 + [0.9] * 20 + [0.4] * 3 + [0.9] * 10 + [0] * 30, dtype=float)
    # 0.4 ≥ neg(0.35)：短暂回落不断段；尾部静音 ≥ min_silence 才结束
    segs = vad.hysteresis(p, threshold=0.5, neg_offset=0.15, min_speech_ms=100, min_silence_ms=200, pad_ms=40)
    assert len(segs) == 1
    assert segs[0][0] == pytest.approx(8 * 0.02) and segs[0][1] == pytest.approx(45 * 0.02)


def test_hysteresis_split_and_min_speech():
    p = np.array([0.9] * 20 + [0] * 20 + [0.9] * 2 + [0] * 20 + [0.9] * 20, dtype=float)
    segs = vad.hysteresis(p, 0.5, 0.15, min_speech_ms=100, min_silence_ms=200, pad_ms=0)
    assert [(round(a, 2), round(b, 2)) for a, b in segs] == [(0.0, 0.4), (1.24, 1.64)]


def test_chunks_merge_gap_and_cap():
    segs = [(0.0, 5.0), (6.0, 10.0), (20.0, 22.0), (23.0, 70.0)]
    c = vad.chunks(segs, total=80.0, max_len=25.0, pad=0.3, max_gap=2.0)
    assert c[0] == (0.0, 10.3)                      # 0–5 与 6–10 间隔 1 s，合并
    assert c[1] == pytest.approx((19.7, 22.3))      # 下一段 >25 s 要硬切，不与它合并
    assert c[2] == pytest.approx((22.7, 48.3))      # 23–48 硬切出的第一块
    assert all(b - a <= 25.6 for a, b in c)
    assert c[-1][1] == pytest.approx(70.3)


def test_split_segments_by_words():
    from koelrc.clean import split_segments
    words = [[0.0, 0.5, "こんにちは。"], [0.6, 1.0, "今日は"], [1.0, 1.5, "いい天気"], [3.0, 3.4, "ですね。"],
             [3.5, 4.0, "あ"]]
    s = {"start": 0.0, "end": 4.0, "text": "x" * 50, "words": words, "avg_logprob": -0.2}
    out = split_segments([s])
    assert [o["text"] for o in out] == ["こんにちは。", "今日はいい天気", "ですね。あ"]
    assert out[1]["start"] == 0.6 and out[1]["end"] == 1.5 and out[1]["avg_logprob"] == -0.2
    short = {"start": 0, "end": 1, "text": "短い", "words": words}
    assert split_segments([short]) == [short]


def test_split_backtracks_to_particle_not_mid_word():
    from koelrc.clean import split_segments
    toks = ["設定が", "まず", "面白いなと", "思ってね", "あの", "一般的な", "電", "話ではなく", "冒険向け"]
    words = [[i * 0.5, i * 0.5 + 0.45, t] for i, t in enumerate(toks)]
    s = {"start": 0, "end": 5, "text": "".join(toks), "words": words}
    out = [o["text"] for o in split_segments([s], max_chars=20)]
    assert out[0] == "設定がまず面白いなと思ってね"      # 回溯到「ね」，不在「電／話」中间切
    assert "電話" in "".join(out[1:]) and not any(o.endswith("電") for o in out)


def test_track_key():
    assert evaluate.track_key("01 序章") == "1"
    assert evaluate.track_key("07-2 番外篇：其二") == "7-2"
    assert evaluate.track_key("１３ 自由") == "13"
    assert evaluate.track_key("序章") is None


def test_cer_breakdown():
    r = evaluate.cer("abcdef", "abXdefg")  # 1 替换 + 1 插入
    assert r["sub"] == pytest.approx(1 / 6) and r["ins"] == pytest.approx(1 / 6) and r["del"] == 0
    rows = [{"k": evaluate.cer("aaaa", "aa")}, {"k": evaluate.cer("bb", "bb")}]
    assert evaluate.pooled(rows, "k")["cer"] == pytest.approx(2 / 6)


def test_reading_cer_ignores_kanji_vs_kana():
    pytest.importorskip("pykakasi")
    s = evaluate.score("気持ちいい", "きもちいい")
    assert s["reading"]["cer"] == 0 and s["surface"]["cer"] > 0


def test_script_text_strips_stage_directions(tmp_path):
    f = tmp_path / "1.txt"
    f.write_text("0\t0.1\t1.0\t美咲\tこんにちは（笑）\n1\t1\t2\t美咲\t【SE】ふふ\nbad line\n", encoding="utf-8")
    assert evaluate.script_text(str(f)) == "こんにちはふふ"


def test_split_segments_keeps_word_probability():
    from koelrc import clean
    toks = ["あいうえおかきくけこ"] * 6
    words = [[i * 0.5, i * 0.5 + 0.45, t, 0.5] for i, t in enumerate(toks)]
    out = clean.split_segments([{"start": 0, "end": 3, "text": "".join(toks), "words": words}])
    assert len(out) > 1 and all(len(w) == 4 for s in out for w in s["words"])


def test_asr_word_has_probability():
    from types import SimpleNamespace as NS
    from koelrc import asr
    s = NS(start=1.0, end=2.0, text=" x ", avg_logprob=-0.1, no_speech_prob=0.0, compression_ratio=1.0,
           temperature=0.0, words=[NS(start=1.0, end=1.5, word="x", probability=0.4567)])
    assert asr._seg(s, 10.0)["words"] == [[11.0, 11.5, "x", 0.457]]
