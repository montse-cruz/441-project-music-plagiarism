"""Re-cut every final clip to a fixed 15 s window centred on the matched section (same track, same source MIDI)."""
import sys, csv, json, os
sys.argv = ['x']
exec(open('recut/build_merged.py').read().split('res = json.load')[0])
import mido
O = '/mnt/project-files/final_project/merged_testset/'
LEN = float(__import__("os").environ.get("CLIPLEN", "15"))
L = {x['tid']: x for x in json.load(open('recut/final_files.json'))}
pos = list(csv.DictReader(open(O + 'pairs_final_positive.csv', encoding='utf-8-sig')))
neg = list(csv.DictReader(open(O + 'pairs_negative.csv', encoding='utf-8-sig')))
_cache = {}
def ld(f):
    if f not in _cache: _cache[f] = load(f)
    return _cache[f]
def clip_pitches(fn):
    return [m.note for t in mido.MidiFile(fn).tracks for m in t if m.type == 'note_on' and m.velocity > 0]
def find_key(src, t0, t1, clipfn):
    want = clip_pitches(clipfn); best = None
    for k, p in ld(src)['parts'].items():
        try: ns = [n[2] for n in mono(p['notes']) if n[0] >= t0 - 0.01 and n[0] < t1]
        except Exception: continue
        if ns == want: return k, 1.0
        if want and ns:
            same = sum(1 for a, b in zip(ns, want) if a == b) / max(len(ns), len(want))
            if not best or same > best[1]: best = (k, same)
    return best if best else (None, 0)
def window(src, key, t0, t1):
    ns = mono(ld(src)['parts'][tuple(key)]['notes'])
    lo, hi = ns[0][0], max(n[1] for n in ns)
    c = (t0 + t1) / 2; a = c - LEN / 2; b = a + LEN
    if b > hi: a, b = hi - LEN, hi
    if a < lo: a, b = lo, min(lo + LEN, hi) if hi - lo < LEN else lo + LEN
    return a, b
jobs = []
for r in pos:
    t = r['test_id']
    for side, f, c0, c1, clip in [('a', L[t]['fo'], 'cut_original_start_sec', 'cut_original_end_sec', 'clip_original'), ('b', L[t]['fn'], 'cut_new_start_sec', 'cut_new_end_sec', 'clip_new')]:
        jobs.append((t, side, f, float(r[c0]), float(r[c1]), O + r[clip]))
for r in neg:
    for side, f, c0, c1, clip in [('a', L[r['original_from']]['fo'], 'cut_original_start_sec', 'cut_original_end_sec', 'clip_original'), ('b', L[r['new_from']]['fn'], 'cut_new_start_sec', 'cut_new_end_sec', 'clip_new')]:
        jobs.append((r['neg_id'], side, f, float(r[c0]), float(r[c1]), O + r[clip]))
out = []
for pid, side, f, t0, t1, clip in jobs:
    k, q = find_key(f, t0, t1, clip)
    rec = dict(pid=pid, side=side, src=f, key=k and list(k), q=round(q, 3), t0=t0, t1=t1)
    if k is not None and q >= 0.999:
        a, b = window(f, k, t0, t1); rec.update(a=round(a, 3), b=round(b, 3))
    out.append(rec)
json.dump(out, open('recut/fix15_plan.json', 'w'), indent=1)
bad = [r for r in out if r['q'] < 0.999]
print(len(out), 'unmatched', len(bad))
for r in bad: print(r['pid'], r['side'], r['src'], r['key'], r['q'], r['t0'], r['t1'])
