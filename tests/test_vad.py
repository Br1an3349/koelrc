import numpy as np

from koelrc.vad import chunks, hysteresis

# 默认参数下 20 ms 一帧：min_speech 250ms=12 帧，min_silence 300ms=15 帧，pad 200ms=10 帧
KW = dict(threshold=0.5, neg_offset=0.15, min_speech_ms=250, min_silence_ms=300, pad_ms=200)


def seq(*parts):
    """parts: (概率, 帧数) 序列"""
    return np.concatenate([np.full(n, p, dtype=float) for p, n in parts])


def hy(probs, **kw):
    return hysteresis(probs, **{**KW, **kw})


def test_empty():
    assert hy(np.array([])) == []


def test_all_silence():
    assert hy(seq((0.0, 200))) == []


def test_enter_and_exit_with_hysteresis():
    # 中间一段 0.4：低于高阈值但高于低阈值(0.35)，应保持语音状态不断开
    p = seq((0.0, 50), (0.9, 30), (0.4, 20), (0.9, 30), (0.0, 50))
    r = hy(p, pad_ms=0)
    assert r == [(50 * 0.02, 130 * 0.02)]


def test_exit_below_low_threshold():
    p = seq((0.0, 50), (0.9, 30), (0.2, 40), (0.0, 50))
    assert hy(p, pad_ms=0, min_silence_ms=0) == [(50 * 0.02, 80 * 0.02)]


def test_enter_needs_high_threshold():
    # 0.4 从静音态进不去
    assert hy(seq((0.0, 20), (0.4, 50), (0.0, 20))) == []


def test_short_silence_merged():
    p = seq((0.9, 30), (0.0, 10), (0.9, 30), (0.0, 50))  # 间隔 10 帧 < 15
    r = hy(p, pad_ms=0)
    assert r == [(0.0, 70 * 0.02)]


def test_long_silence_not_merged():
    p = seq((0.9, 30), (0.0, 20), (0.9, 30), (0.0, 50))
    assert len(hy(p, pad_ms=0)) == 2


def test_short_speech_dropped():
    p = seq((0.0, 50), (0.9, 8), (0.0, 50))  # 8 帧 < 12
    assert hy(p) == []


def test_speech_until_end():
    p = seq((0.0, 20), (0.9, 40))
    r = hy(p, pad_ms=0)
    assert r == [(20 * 0.02, 60 * 0.02)]


def test_pad_clipped_to_array_bounds():
    p = seq((0.9, 30), (0.0, 100), (0.9, 30))
    r = hy(p)
    assert r[0][0] == 0.0
    assert r[-1][1] == 160 * 0.02


def test_pad_no_overlap_between_neighbours():
    # 两段间隔 20 帧，两侧各补 10 帧正好相接，更大的 pad 也不能重叠
    p = seq((0.0, 40), (0.9, 30), (0.0, 20), (0.9, 30), (0.0, 40))
    for pad in (200, 400, 2000):
        r = hy(p, pad_ms=pad)
        assert len(r) == 2
        assert r[0][1] <= r[1][0]
        assert r[0][0] >= 0 and r[-1][1] <= len(p) * 0.02 + 1e-9


def test_output_sorted_and_disjoint_random():
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = np.clip(np.cumsum(rng.normal(0, 0.15, 800)) % 1.0, 0, 1)
        r = hy(p)
        for (a, b), (c, d) in zip(r, r[1:]):
            assert a < b <= c < d
        assert all(0 <= a < b <= 800 * 0.02 + 1e-9 for a, b in r)


def test_chunks_merge_close_segments():
    r = chunks([(1.0, 3.0), (4.0, 6.0)], total=20.0, pad=0.0)
    assert r == [(1.0, 6.0)]


def test_chunks_split_on_large_gap_and_pad_clamped():
    r = chunks([(0.1, 2.0), (10.0, 12.0)], total=12.2, pad=0.3)
    assert r == [(0.0, 2.3), (9.7, 12.2)]


def test_chunks_hard_cut_long_segment():
    r = chunks([(0.0, 60.0)], total=60.0, max_len=25.0, pad=0.0)
    assert r[0] == (0.0, 25.0) and r[1][0] == 25.0
    assert all(b - a <= 25.0 + 1e-9 for a, b in r)


def test_gap_in_middle_band_does_not_split():
    # 退出后只有 12 帧低于 lo，随后一直停在 lo 和 hi 之间再回到 hi 以上：没有「距退出点 ≥ min_silence 的低帧」，算同一段
    p = np.array([0.9] * 30 + [0.2] * 12 + [0.4] * 20 + [0.9] * 30)
    kw = dict(threshold=0.5, neg_offset=0.15, min_speech_ms=100, min_silence_ms=300, pad_ms=0)
    assert hysteresis(p, **kw) == [(0.0, 92 * 0.02)]
    # 同样长度的间隔，但低帧一直持续到 15 帧以上：断开
    p = np.array([0.9] * 30 + [0.2] * 32 + [0.9] * 30)
    assert len(hysteresis(p, **kw)) == 2


def test_trailing_unclosed_silence_extends_to_end():
    kw = dict(threshold=0.5, neg_offset=0.15, min_speech_ms=100, min_silence_ms=300, pad_ms=0)
    assert hysteresis(np.array([0.9] * 30 + [0.2] * 5), **kw) == [(0.0, 35 * 0.02)]
    assert hysteresis(np.array([0.9] * 30 + [0.2] * 20), **kw) == [(0.0, 30 * 0.02)]
