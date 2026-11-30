"""Re-check low-tier pairs with a pair-specific chance level.
For pair (A,B): best local alignment over all non-drum track pairs (bass included, flagged).
Chance level: same search for A vs 12 unrelated new songs and 12 unrelated originals vs B.
p = (1 + #chance scores >= observed) / (1 + #chance)."""
import sys, os, json, random, csv
W = sys.argv[1]  # work dir
sys.path.insert(0, os.path.join(W, 'scripts'))
from align import seqs, sw, best_window
from midi_util import load
BASS = set(range(32, 40))
CACHE = {}
def S(f):
    if f not in CACHE:
        d = load(f); CACHE[f] = (d, {k: v[:1500] for k, v in seqs(d).items()})
    return CACHE[f]
import numpy as np
def window(a, b, path, max_sec=22.0, min_steps=8):
    # like align.best_window, but also counts DISTINCT matched interval 3-grams (pitch+rough rhythm),
    # so that a short pattern repeated many times does not pile up score.
    ia = np.diff([n[2] for n in a])
    best = None; lo = 0
    for hi in range(len(path)):
        while lo < hi and (a[path[hi][0]][1] - a[path[lo][0] - 1][0] > max_sec or b[path[hi][1]][1] - b[path[lo][1] - 1][0] > max_sec):
            lo += 1
        if hi - lo + 1 < min_steps: continue
        st = path[lo:hi + 1]
        grams = set()
        for k in range(2, len(st)):
            x, y, z = st[k-2], st[k-1], st[k]
            if x[3] and y[3] and z[3] and y[0] == x[0] + 1 and z[0] == y[0] + 1 and y[1] == x[1] + 1 and z[1] == y[1] + 1:
                g = (int(ia[x[0]-1]), int(ia[y[0]-1]), int(ia[z[0]-1]))
                if g != (0, 0, 0): grams.add(g)
        sc = sum(p[2] for p in st)
        key = (len(grams), sc)
        if best is None or key > best[0]: best = (key, lo, hi, st)
    if not best: return None
    (dn, sc), l, h, st = best
    return dict(distinct=dn, score=round(sc, 1), steps=len(st), match=round(sum(p[3] for p in st) / len(st), 2),
                a0=a[st[0][0] - 1][0], a1=a[st[-1][0]][1], b0=b[st[0][1] - 1][0], b1=b[st[-1][1]][1])
def best(fa, fb, max_sec=22.0):
    da, sa = S(fa); db, sb = S(fb); out = None
    for ka, a in sa.items():
        for kb, b in sb.items():
            r = sw(a, b)
            if r[0] <= 0: continue
            w = window(a, b, r[5], max_sec)
            if not w: continue
            w.update(ka=list(ka), kb=list(kb), prog_a=da['parts'][ka]['prog'], prog_b=db['parts'][kb]['prog'],
                     name_a=da['parts'][ka]['name'][:20], name_b=db['parts'][kb]['name'][:20])
            w['bass'] = bool(w['prog_a'] in BASS or w['prog_b'] in BASS)
            if out is None or (w['distinct'], w['score']) > (out['distinct'], out['score']): out = w
    return out
pairs = list(csv.DictReader(open(sys.argv[2], encoding='utf-8-sig')))
meta = {x['pair_id']: x for x in pairs if x['label'] == '1'}
todo = sys.argv[4].split(',')
files = {}
for pid in meta:
    o, n = f'{W}/raw_midi2/{pid}_o.mid', f'{W}/raw_midi2/{pid}_n.mid'
    if os.path.exists(o) and os.path.exists(n): files[pid] = (o, n)
from find_segments import CFG
for k,v in CFG.items():
    if k in meta: files[k] = (f'{W}/raw_midi/{v[0]}', f'{W}/raw_midi/{v[2]}')
outp = sys.argv[3]
res = json.load(open(outp)) if os.path.exists(outp) else {}
for pid in todo:
    if pid in res: continue
    fa, fb = files[pid]; m = meta[pid]
    obs = best(fa, fb)
    rng = random.Random(441 + int(pid[1:]))
    others = [q for q in files if q != pid and int(q[1:]) >= 20 and meta[q]['original_title'] != m['original_title'] and meta[q]['new_title'] != m['new_title']]
    na = rng.sample(others, 12); nb = rng.sample(others, 12)
    null = []
    for q in na:
        r = best(fa, files[q][1]); null.append(r['distinct'] if r else 0)
    for q in nb:
        r = best(files[q][0], fb); null.append(r['distinct'] if r else 0)
    p = (1 + sum(s >= obs['distinct'] for s in null)) / (1 + len(null)) if obs else 1.0
    res[pid] = dict(obs=obs, null=sorted(null), p=round(p, 3))
    json.dump(res, open(outp, 'w'), indent=1)
    print(pid, m['new_title'][:20], 'obs', obs and (obs['distinct'], obs['score'], obs['steps'], obs['match'], obs['bass'], round(obs['a0']), round(obs['b0'])), 'nullmax', max(null), 'p', round(p, 3), flush=True)
