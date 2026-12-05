import pytest

from koelrc import lrc, match, subs
from koelrc.subs import Cue

VTT = "WEBVTT\n\n1\n00:00:12.683 --> 00:00:15.433\n【天音】我回来了……\n\n2\n01:02:03.005 --> 01:02:04.100\n<i>第二</i>\n行&hellip;\n\n"
SRT = "1\r\n00:00:00,080 --> 00:00:10,020\r\n来 喝吧\r\n\r\n2\r\n00:00:10,600 --> 00:00:18,480\r\n听说你\r\n"


def test_parse_vtt_tags_entities_hours():
    c = subs.parse_cues_block(VTT)
    assert [x.text for x in c] == ["【天音】我回来了……", "第二 行…"]
    assert c[0].start == pytest.approx(12.683) and c[0].end == pytest.approx(15.433)
    assert c[1].start == pytest.approx(3723.005)


def test_parse_srt_crlf():
    c = subs.parse_cues_block(SRT)
    assert len(c) == 2 and c[1].start == pytest.approx(10.6)


def test_parse_lrc_multi_ts():
    c = subs.parse_lrc("[00:02.10]a\r\n[00:01.00][00:03.5]b\n[ti:x]\n[00:04.00]\n")
    assert [(round(x.start, 2), x.text) for x in c] == [(1.0, "b"), (2.1, "a"), (3.5, "b")]


@pytest.mark.parametrize("cs,s", [(0, "[00:00.00]"), (1268, "[00:12.68]"), (372300, "[62:03.00]"), (5999, "[00:59.99]")])
def test_fmt_ts(cs, s):
    assert lrc.fmt_ts(cs) == s


def test_rounding_carries():
    assert lrc.to_lrc([Cue(59.996, None, "x")], blank_gap=None) == "[01:00.00]x\r\n"


def test_lrc_format_crlf_blank_monotonic():
    cues = [Cue(1.0, 2.0, "a"), Cue(1.0, 3.0, "b"), Cue(20.0, 21.0, "c")]
    out = lrc.to_lrc(cues, blank_gap=lrc.GAP_BLANK)
    assert out == "[00:01.00]a\r\n[00:01.01]b\r\n[00:03.00]\r\n[00:20.00]c\r\n[00:21.00]\r\n"
    assert "\ufeff" not in out


def test_default_no_blank_lines():  # 部分本地播放器忽略空行，默认不写
    out = lrc.to_lrc([Cue(1.0, 2.0, "a"), Cue(20.0, 21.0, "c")])
    assert out == "[00:01.00]a\r\n[00:20.00]c\r\n"


def test_split_long_interpolates():
    t = "这是一句非常非常长的台词，" * 3
    out = lrc.to_lrc([Cue(0.0, 9.0, t)], blank_gap=None).split("\r\n")[:-1]
    assert len(out) >= 2 and out[0].startswith("[00:00.00]") and not out[1].startswith("[00:00.00]")
    assert all(len(l) - 10 <= lrc.MAX_CHARS for l in out)


def test_split_no_punct_kept():
    assert lrc.split_long("啊" * 40) == ["啊" * 40]


def test_audio_stem_and_track():
    assert match.audio_stem("01 序章.mp3.vtt") == "01 序章"
    assert match.audio_stem("a.b.vtt") == "a.b"
    assert match.track_no("トラック１_第1章") == (1,)
    assert match.track_no("0-1.序章.星光学院_NoSE") == (0, 1)
    assert match.track_no("07-2 番外篇") == (7, 2)
    assert match.track_no("#3.正午") == (3,)
    assert match.track_no("序章") is None


def test_plan_exact_track_skip_unmatched():
    files = [
        "W/01 序章.mp3", "W/01 序章.wav", "W/01 序章.mp3.vtt", "W/01 序章.wav.vtt",
        "W/02 二.mp3", "W/02 二.lrc", "W/02 二.vtt",
        "J/01 中文名.wav", "J/トラック１_日文.vtt", "J/トラック１_日文.srt", "J/トラック１_日文.lrc",
        "J/04 四.wav", "J/トラック４_x (2).vtt", "J/トラック４_x.vtt",
        "J/05 五.wav",
        "N/only.mp3",
    ]
    p = match.plan(files)
    todo = {(i.dir, i.audio): (i.source, i.how, i.lrc_name) for i in p.todo}
    assert todo[("W", "01 序章.mp3")] == ("01 序章.mp3.vtt", "exact", "01 序章.lrc")
    assert ("W", "01 序章.wav") not in todo                      # 共用一个 lrc
    assert todo[("J", "01 中文名.wav")] == ("トラック１_日文.lrc", "track", "01 中文名.lrc")
    assert todo[("J", "04 四.wav")][0] == "トラック４_x.vtt"     # (2) 副本靠后
    assert [i.audio for i in p.has_lrc] == ["02 二.mp3"]
    un = {i.audio: i.note for i in p.unmatched}
    assert un["05 五.wav"] and un["only.mp3"] == ""


def test_plan_track_ambiguous_not_guessed():
    p = match.plan(["D/01 a.mp3", "D/01 b.mp3", "D/1 x.vtt"])
    assert not p.todo and len(p.unmatched) == 2


def test_read_text_cp932_gb18030_even_bytes_and_utf16_bom(tmp_path):
    ja_line = "お帰りなさい、先輩！今日もいい天気ですね。"
    ja_srt = f"1\r\n00:00:01,000 --> 00:00:03,000\r\n{ja_line}\r\n"
    raw_ja = ja_srt.encode("cp932")
    if len(raw_ja) % 2:
        raw_ja += b" "
    assert len(raw_ja) % 2 == 0
    p_ja = tmp_path / "ja.srt"
    p_ja.write_bytes(raw_ja)
    cues_ja = subs.load(str(p_ja))
    assert len(cues_ja) == 1 and cues_ja[0].text == ja_line

    zh_line = "欢迎回来，今天天气真不错啊！"
    zh_srt = f"1\r\n00:00:01,000 --> 00:00:03,000\r\n{zh_line}\r\n"
    raw_zh = zh_srt.encode("gb18030")
    if len(raw_zh) % 2:
        raw_zh += b" "
    assert len(raw_zh) % 2 == 0
    p_zh = tmp_path / "zh.srt"
    p_zh.write_bytes(raw_zh)
    cues_zh = subs.load(str(p_zh))
    assert len(cues_zh) == 1 and cues_zh[0].text == zh_line

    vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n你好，星空\n"
    p_le = tmp_path / "le.vtt"
    p_le.write_bytes(vtt.encode("utf-16"))
    p_be = tmp_path / "be.vtt"
    p_be.write_bytes(b"\xfe\xff" + vtt.encode("utf-16-be"))
    assert [c.text for c in subs.load(str(p_le))] == ["你好，星空"]
    assert [c.text for c in subs.load(str(p_be))] == ["你好，星空"]
