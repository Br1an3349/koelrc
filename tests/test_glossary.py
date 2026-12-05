import os

from koelrc import fixes, glossary
from koelrc.glossary import Entry


def test_layer_order_user_wins_and_work_over_series(tmp_path, monkeypatch):
    g = tmp_path / "global.tsv"
    g.write_text("魔導契約\t魔导契约\t\tgeneric\tuser\n", encoding="utf-8")
    sdir = tmp_path / "series"
    sdir.mkdir()
    (sdir / "S.tsv").write_text("美咲\t美咲\t\tname\tofficial\tミサキ\n魔導契約\t魔法契约\t\tgeneric\tofficial\n",
                                encoding="utf-8")
    w = tmp_path / "work.tsv"
    w.write_text("美咲\t美咲X\t作品覆盖\tname\twork\n", encoding="utf-8")
    monkeypatch.setattr(glossary, "global_tsv", lambda: str(g))
    monkeypatch.setattr(glossary, "series_dir", lambda: str(sdir))
    gl = glossary.load(str(w), series="S", community=False)
    assert gl["魔導契約"].zh == "魔导契约"          # 用户偏好压过官方
    assert gl["美咲"].zh == "美咲X"                 # 作品表压过系列表
    assert gl["美咲"].readings == ()                # 作品表这一行没写 readings


def test_user_pref_keeps_lower_layer_readings(tmp_path, monkeypatch):
    g = tmp_path / "global.tsv"
    g.write_text("学園祭\t学园祭\t\tgeneric\tuser\n", encoding="utf-8")
    sdir = tmp_path / "series"
    sdir.mkdir()
    (sdir / "S.tsv").write_text("学園祭\t校园祭\t\tterm\tofficial\tがくえんさい\n", encoding="utf-8")
    monkeypatch.setattr(glossary, "global_tsv", lambda: str(g))
    monkeypatch.setattr(glossary, "series_dir", lambda: str(sdir))
    e = glossary.load(None, series="S", community=False)["学園祭"]
    assert e.zh == "学园祭" and e.kind == "term" and e.readings == ("がくえんさい",) and "校园祭" in e.note
    assert glossary.asr_prompt({"学園祭": e}) == "学園祭"


def test_check_ignores_kept_original_names():
    from koelrc import translate
    assert translate.check(["佐藤さくらです。"], ["我是佐藤さくら。"]).startswith("untranslated")
    assert translate.check(["佐藤さくらです。"], ["我是佐藤さくら。"], keep=("佐藤さくら",)) is None


def test_galtransl_reader(tmp_path):
    p = tmp_path / "d.txt"
    p.write_text("// c\n魔導書|魔导书/魔法书\n学園\t学院\t注释\n\n", encoding="utf-8")
    d = glossary.read_galtransl(str(p))
    assert d["魔導書"].zh == "魔导书/魔法书" and d["学園"] == Entry("学院", "注释", "generic", "community")


def test_readings_and_kana_boundary():
    gl = {"マリィ": Entry("玛丽", readings=("マリー",)), "マリィ学園": Entry("玛丽学院", readings=("マリー学園",)),
          "美咲": Entry("美咲", readings=("ミサキ", "見咲"))}
    rm = glossary.readings_map(gl)
    t, hits = fixes.apply_readings("マリー学園のマリー、見咲とミサキ。マリーナです", rm)
    assert t == "マリィ学園のマリィ、美咲と美咲。マリーナです"
    assert "マリー→マリィ" in hits


def test_prefix_keeps_raw_and_flags(tmp_path, monkeypatch):
    p = tmp_path / "pre.txt"
    p.write_text("すーぱー\tスーパー\nひょ\tと\n", encoding="utf-8")
    monkeypatch.setattr(fixes, "H_CORRECTION", str(p))
    monkeypatch.setattr(fixes, "_h", None)
    lines = [{"ja": "すーぱー、ミサキ", "flags": [], "drop": None}, {"ja": "x", "flags": [], "drop": {"r": 1}}]
    st = fixes.prefix(lines, {"ミサキ": "美咲"})
    assert lines[0]["ja"] == "スーパー、美咲" and lines[0]["ja_raw"] == "すーぱー、ミサキ"
    assert st == {"R10": 1, "R11": 1} and "ja_raw" not in lines[1]


def test_h_correction_skips_two_char_keys(tmp_path, monkeypatch):
    p = tmp_path / "pre.txt"
    p.write_text("すーぱー\tスーパー\nひょ\tと\n", encoding="utf-8")
    monkeypatch.setattr(fixes, "H_CORRECTION", str(p))
    monkeypatch.setattr(fixes, "_h", None)
    h = fixes.h_correction()
    assert "すーぱー" in h and "ひょ" not in h and all(len(k) >= 3 for k in h)


def test_banned_regex_avoids_false_positive(tmp_path, monkeypatch):
    p = tmp_path / "banned.txt"
    p.write_text("超尴尬词|请润色\nre:(?<![方])式(?![子])\n", encoding="utf-8")
    monkeypatch.setattr(fixes, "banned_path", lambda: str(p))
    monkeypatch.setattr(fixes, "_banned", None)
    assert fixes.banned_hits("这里有个超尴尬词")
    assert not fixes.banned_hits("方式") and not fixes.banned_hits("式子") and fixes.banned_hits("仪式")


def test_read_tsv_skips_plain_header(tmp_path):
    p = tmp_path / "g.tsv"
    p.write_text("原文\t译文\t备注\tkind\tsource\treadings\nリコ\t莉子\t\tname\twork\t理子\n", encoding="utf-8")
    assert list(glossary.read_tsv(str(p))) == ["リコ"]


def test_bundled_galtransl_dicts_load():
    from koelrc import fixes
    gpt = glossary.read_galtransl(os.path.join(glossary.COMMUNITY, glossary.COMMUNITY_GPT[0]))
    assert len(gpt) > 20 and all(e.source == "community" for e in gpt.values())
    assert len(fixes._read_pairs(fixes.H_CORRECTION)) > 20
    assert os.path.isfile(os.path.join(glossary.COMMUNITY, "SOURCES.md"))
