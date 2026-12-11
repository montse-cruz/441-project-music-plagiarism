"""Find the most similar melodic passages in two songs.
Convert each non-drum track (excluding channel 10) to a skyline melody, then
apply Smith-Waterman local alignment to successive pitch intervals in semitones.
The comparison is transposition-invariant and rewards similar inter-onset time ratios."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from midi_util import load, mono

def seqs(d, min_notes=24):
    out = {}
    for (ti, ch), p in d['parts'].items():
        if ch == 9: continue
        ns = mono(p['notes'])
        # Keep repeated notes separate and exclude tracks with too few notes.
        if len(ns) < min_notes: continue
        out[(ti, ch)] = ns
    return out

def sw(a, b, max_len=64):
    """a, b: note lists. Return (score, i0, i1, j0, j1) with inclusive note indices."""
    ia = np.diff([n[2] for n in a]); ib = np.diff([n[2] for n in b])
    ra = np.diff([n[0] for n in a]); rb = np.diff([n[0] for n in b])
    ra = np.maximum(ra, 0.03); rb = np.maximum(rb, 0.03)
    la = np.log2(ra[1:] / ra[:-1]); lb = np.log2(rb[1:] / rb[:-1])
    la = np.concatenate([[0], la]); lb = np.concatenate([[0], lb])
    n, m = len(ia), len(ib)
    H = np.zeros((n + 1, m + 1), dtype=np.float32)
    idx = np.arange(m, dtype=np.float32) * 2.5
    best = (0, 0, 0)
    for i in range(1, n + 1):
        eq = (ib == ia[i - 1])
        rh = np.abs(lb - la[i - 1]) < 0.5
        # Downweight matches between repeated pitches (zero intervals), which carry less information.
        s = np.where(eq, np.where(ia[i - 1] == 0, 0.5, 2.0) + rh * 1.0, -2.0)
        row = np.maximum(0, np.maximum(H[i - 1, :-1] + s, H[i - 1, 1:] - 2.5))
        # Compute leftward skips with a linear gap penalty of 2.5 in one pass.
        row = np.maximum(row, np.maximum.accumulate(row + idx) - idx)
        H[i, 1:] = row
        j = int(row.argmax()) + 1
        if row[j - 1] > best[0]: best = (float(row[j - 1]), i, j)
    # traceback
    sc, i, j = best
    if sc <= 0: return (0, 0, 0, 0, 0)
    i1, j1 = i, j
    path = []
    while i > 0 and j > 0 and H[i, j] > 0:
        d = H[i - 1, j - 1]; u = H[i - 1, j]; l = H[i, j - 1]
        cur = H[i, j]
        if abs(cur - (l - 2.5)) < 1e-4: path.append((i, j, -2.5, 0)); j -= 1
        elif abs(cur - (u - 2.5)) < 1e-4: path.append((i, j, -2.5, 0)); i -= 1
        else: path.append((i, j, float(cur - d), int(ia[i - 1] == ib[j - 1]))); i -= 1; j -= 1
    path.reverse()
    return (sc, i, i1, j, j1, path)   # path: (note index i, note index j, score increment, match indicator)

def best_window(a, b, path, max_sec=22.0, min_steps=8):
    """Find the highest-scoring contiguous alignment window lasting at most max_sec in both songs."""
    best = None; lo = 0; cum = [0.0]
    for p in path: cum.append(cum[-1] + p[2])
    for hi in range(len(path)):
        while lo < hi and (a[path[hi][0]][1] - a[path[lo][0] - 1][0] > max_sec or b[path[hi][1]][1] - b[path[lo][1] - 1][0] > max_sec):
            lo += 1
        # Start the window at a step with a positive score.
        l2 = lo
        while l2 < hi and path[l2][2] <= 0: l2 += 1
        if hi - l2 + 1 < min_steps: continue
        sc = cum[hi + 1] - cum[l2]
        if best is None or sc > best[0]: best = (sc, l2, hi)
    if not best: return None
    sc, l, h = best
    steps = path[l:h + 1]
    return dict(score=round(sc, 1), steps=len(steps), match=round(sum(p[3] for p in steps) / len(steps), 2),
                a0=a[steps[0][0] - 1][0], a1=a[steps[-1][0]][1], b0=b[steps[0][1] - 1][0], b1=b[steps[-1][1]][1])

def best_segments(fa, fb, hint_a=None, hint_b=None, top=3, max_sec=22.0):
    da, db = load(fa), load(fb)
    sa, sb = seqs(da), seqs(db)
    res = []
    for ka, a in sa.items():
        if hint_a and ka not in hint_a: continue
        for kb, b in sb.items():
            if hint_b and kb not in hint_b: continue
            out = sw(a, b)
            if out[0] <= 0: continue
            w = best_window(a, b, out[5], max_sec)
            if not w: continue
            w.update(ka=ka, kb=kb, full_score=round(out[0], 1)); res.append(w)
    res.sort(key=lambda r: -r['score'])
    return da, db, res[:top]

def lyr(d, t0, t1):
    """Count lyric events in the window without printing or saving lyric content."""
    return sum(1 for x in d['lyrics'] if t0 - 0.3 <= x[0] <= t1 + 0.3)

if __name__ == '__main__':
    fa, fb = sys.argv[1], sys.argv[2]
    da, db, res = best_segments(fa, fb)
    for r in res:
        print(r, 'lyric events A/B:', lyr(da, r['a0'], r['a1']), lyr(db, r['b0'], r['b1']))
