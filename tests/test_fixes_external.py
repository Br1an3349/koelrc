import re

from koelrc import fixes


def _reset(monkeypatch, h, banned):
    monkeypatch.setattr(fixes, "H_CORRECTION", str(h))
    monkeypatch.setattr(fixes, "banned_path", lambda: str(banned))
    monkeypatch.setattr(fixes, "_h", None)
    monkeypatch.setattr(fixes, "_banned", None)


def test_missing_external_files_are_skipped(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path / "nope1.txt", tmp_path / "nope2.txt")
    assert fixes.h_correction() == {}
    assert fixes.banned_patterns() == []
    assert fixes.banned_hits("任意文本") == []
    lines = [{"ja": "あいうえお", "flags": []}]
    stats = fixes.prefix(lines, {})
    assert stats == {"R10": 0, "R11": 0}
    assert lines[0]["ja"] == "あいうえお" and lines[0]["flags"] == []


def test_present_external_files_are_used(monkeypatch, tmp_path):
    h = tmp_path / "h.txt"
    b = tmp_path / "b.txt"
    h.write_text("// 注释\n甲乙丙\t丁戊己\n短短\t不用\n", encoding="utf-8")
    b.write_text("// 注释\n坏词|提示\nre:foo[0-9]+\n", encoding="utf-8")
    _reset(monkeypatch, h, b)
    assert fixes.h_correction() == {"甲乙丙": "丁戊己"}  # 两字条目被忽略
    assert fixes.banned_hits("这里有坏词") == ["提示"]
    assert fixes.banned_hits("foo12") == ["re:foo[0-9]+"]
    assert fixes.banned_hits("干净") == []
