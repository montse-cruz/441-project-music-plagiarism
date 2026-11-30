"""두 곡에서 서로 가장 닮은 선율 구간을 찾는다.
방법: 드럼(ch 10)을 뺀 모든 트랙을 한 줄 선율(skyline)로 만들고,
      음정 간격(앞 음과의 반음 차이) 열에 대해 지역 정렬(Smith-Waterman)을 한다.
      조옮김에 영향받지 않는다. 리듬(음 사이 시간 비율)이 비슷하면 가산점."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from midi_util import load, mono

def seqs(d, min_notes=24):
    out = {}
    for (ti, ch), p in d['parts'].items():
        if ch == 9: continue
        ns = mono(p['notes'])
        # 반복음 병합 없이 그대로, 너무 짧은 트랙 제외
        if len(ns) < min_notes: continue
        out[(ti, ch)] = ns
    return out

def sw(a, b, max_len=64):
    """a, b: note lists. returns (score, i0, i1, j0, j1) 음표 인덱스(포함)."""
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
        # 같은 음 반복(간격 0)끼리의 일치는 정보가 적으므로 점수를 낮춘다
        s = np.where(eq, np.where(ia[i - 1] == 0, 0.5, 2.0) + rh * 1.0, -2.0)
        row = np.maximum(0, np.maximum(H[i - 1, :-1] + s, H[i - 1, 1:] - 2.5))
        # 왼쪽 건너뜀(선형 벌점 2.5)을 한 번에 계산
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
    return (sc, i, i1, j, j1, path)   # path: (음표 인덱스 i, j, 점수 증가분, 일치 여부)

def best_window(a, b, path, max_sec=22.0, min_steps=8):
    """정렬 경로 안에서, 두 곡 모두 max_sec 이하인 연속 구간 중 점수 합이 가장 큰 곳."""
    best = None; lo = 0; cum = [0.0]
    for p in path: cum.append(cum[-1] + p[2])
    for hi in range(len(path)):
        while lo < hi and (a[path[hi][0]][1] - a[path[lo][0] - 1][0] > max_sec or b[path[hi][1]][1] - b[path[lo][1] - 1][0] > max_sec):
            lo += 1
        # 구간 시작은 점수가 양수인 걸음에서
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
    """구간 안의 가사 이벤트 수만 센다 (가사 내용은 출력·저장하지 않는다)."""
    return sum(1 for x in d['lyrics'] if t0 - 0.3 <= x[0] <= t1 + 0.3)

if __name__ == '__main__':
    fa, fb = sys.argv[1], sys.argv[2]
    da, db, res = best_segments(fa, fb)
    for r in res:
        print(r, 'lyric events A/B:', lyr(da, r['a0'], r['a1']), lyr(db, r['b0'], r['b1']))
