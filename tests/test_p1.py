from koelrc import clean, glossary, translate


def seg(t, s=0.0, lp=-0.3, ns=0.1):
    return {"start": s, "end": s + 1, "text": t, "avg_logprob": lp, "no_speech_prob": ns}


def test_clean_rules():
    segs = [seg("ご視聴ありがとうございました", 0), seg("あの…", 1, lp=-1.5, ns=0.9),
            seg("hello world music", 2), seg("好き", 3), seg("好き！", 4), seg("好き", 5),
            seg("おやすみなさい", 6), seg("한국어", 7)]
    ls = clean.clean(segs, "t1", blacklist=clean.load_blacklist())
    rules = [l["drop"]["rule"] if l["drop"] else None for l in ls]
    assert rules == ["R1_blacklist", "R5_low_conf", "R6_non_japanese", None,
                     "R3_adjacent_dup", "R3_adjacent_dup", None, "R6_non_japanese"]
    assert ls[3]["end"] == 6 and ls[3]["merged_from"] == ["t1-0004", "t1-0005"]
    rev = clean.review_md("x", ls)
    assert "ご視聴ありがとうございました" in rev and "おやすみなさい" not in rev


def test_two_dups_not_merged():
    ls = clean.clean([seg("好き", 0), seg("好き", 1), seg("嫌い", 2)], "t", blacklist=[])
    assert all(l["drop"] is None for l in ls)


def test_glossary_for_text_and_prompt():
    E = glossary.Entry
    gl = {"スターライト": E("星光", "", "term", "work"), "スターライト学園": E("星光学院", "校名", "place", "work"),
          "美咲": E("美咲", "", "name", "work"), "魔導杖": E("魔导杖", "", "generic", "community")}
    # 「スターライト」只出现在更长的条目里时不重复给；单独出现时才给
    assert glossary.for_text(gl, "スターライト学園へ") == ["スターライト学園->星光学院 #校名"]
    assert glossary.for_text(gl, "スターライト学園のスターライト") == ["スターライト学園->星光学院 #校名", "スターライト->星光"]
    assert glossary.for_text(gl, "こんにちは") == []
    assert glossary.asr_prompt(gl, limit=8) == "スターライト"      # 社区/通用词不进 ASR 提示


def test_build_user_native_format():
    assert translate.build_user(["a", "b"], []) == "将下面的日文文本翻译成中文：a\nb"
    u = translate.build_user(["a"], ["x->y"])
    assert u.startswith("根据以下术语表（可以为空）：\nx->y\n将下面的日文文本根据对应关系和备注翻译成中文：a")


def test_check():
    assert translate.check(["あ", "い"], ["啊"]).startswith("line_count")
    assert translate.check(["ありがとう"], ["谢谢谢谢谢谢谢谢谢谢谢"]).startswith("degenerate")
    assert translate.check(["好き好き好き好き好き"], ["喜欢喜欢喜欢喜欢喜欢"]) is None
    assert translate.check(["お姉さんですよ"], ["お姉さんですよ"]).startswith("untranslated")
    assert translate.check(["今日はとても良い天気ですね"], ["好"]).startswith("length_ratio")
    assert translate.check(["今日は良い天気"], ["今天天气很好"]) is None


def L(i, s, text="あいう"):
    return {"id": f"t-{i}", "start": s, "end": s + 1, "ja": text}


def test_batches_limits_and_gap():
    lines = [L(i, i * 2) for i in range(16)]
    assert [len(b) for b in translate.batches(lines)] == [7, 7, 2]
    lines = [L(0, 0), L(1, 2), L(2, 60), L(3, 62)]
    assert translate.batches(lines) == [[0, 1], [2, 3]]
    long = [L(i, i, "あ" * 120) for i in range(4)]
    assert [len(b) for b in translate.batches(long)] == [2, 2]


def test_translate_overlap_and_retry_ladder():
    lines = [L(i, i * 2, f"第{i}行") for i in range(10)]
    calls = []

    def fake(src, terms, *, frequency_penalty=0.0, model=None):
        calls.append((list(src), frequency_penalty))
        if len(src) == 6 and frequency_penalty == 0.0:  # 第二批首次（3 前缀 + 3 行）：故意少一行
            return "\n".join(f"译{s}" for s in src[:-1])
        return "\n".join(f"译{s}" for s in src)

    res, meta = translate.translate_lines(lines, {}, caller=fake)
    assert [r["zh"] for r in res] == [f"译第{i}行" for i in range(10)]
    assert calls[1][0][:3] == ["第4行", "第5行", "第6行"]     # 重叠前缀
    assert meta["stats"] == {"batches": 2, "first_try_ok": 1, "retries": 1, "untranslated": 0}
    assert [a["how"] for a in meta["attempts"]] == ["batch", "batch", "fp0.15"]


def test_translate_falls_back_to_untranslated():
    res, meta = translate.translate_lines([L(0, 0, "あいうえおか")], {}, caller=lambda *a, **k: "")
    assert res[0]["zh"] is None and "untranslated" in res[0]["flags"]


def test_clean_tolerates_missing_confidence():
    ls = clean.clean([{"start": 0, "end": 1, "text": "はい", "avg_logprob": None, "no_speech_prob": None}], "t", blacklist=[])
    assert ls[0]["drop"] is None


def test_is_onomatope_ported_rules():
    from koelrc.clean import is_onomatope
    assert is_onomatope("あっ♡あっ♡") and is_onomatope("んぅぅ…っ") and is_onomatope("はぁ、はぁ")
    assert is_onomatope("くちゅくちゅ") and is_onomatope("れろれろ…")
    assert not is_onomatope("いつもこうやって")      # 正常短句不能判成拟声
    assert not is_onomatope("気持ちいい") and not is_onomatope("すごい")


def test_countdown_kept():
    ls = clean.clean([seg("10……9……", 0), seg("4、3、2、1", 1), seg("12345678", 2), seg("hello world music", 3)],
                     "t", blacklist=[])
    assert [l["drop"] for l in ls[:3]] == [None, None, None] and "countdown" in ls[0]["flags"]
    assert ls[3]["drop"]["rule"] == "R6_non_japanese"
