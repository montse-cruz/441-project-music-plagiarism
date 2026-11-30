"""Write the fixed-length (15 s) clips. Window: contains the matched section (centred on it if the section is longer than 15 s),
and among such windows the one where the track sounds the longest (ties: most centred). Same track and source MIDI as before."""
import sys, json
exec(open('recut/fix15.py').read().split('jobs = []')[0])
import numpy as np
OVERRIDE = {('T39','a'):(4,3), ('T39','b'):(1,0), ('T42','a'):(4,4), ('T43','a'):(0,3), ('T43','b'):(1,0), ('T46','a'):(4,3), ('T49','a'):(1,0), ('T49','b'):(2,1)}
plan = json.load(open('recut/fix15_plan.json'))
F = __import__('os').environ.get('OUTDIR', '/mnt/project-files/final_project/final_testset/')
def sounding(ns, a, b):
    return sum(max(0, min(n[1], b) - max(n[0], a)) for n in ns)
def choose(ns, t0, t1):
    lo, hi = ns[0][0], max(n[1] for n in ns)
    if hi - lo <= LEN: return lo, hi
    c = (t0 + t1) / 2
    if t1 - t0 >= LEN: cands = [c - LEN / 2]
    else: cands = list(np.arange(t1 - LEN, t0 + 1e-6, 0.25)) + [c - LEN / 2]
    cands = [min(max(a, lo), hi - LEN) for a in cands]
    best = max(cands, key=lambda a: (round(sounding(ns, a, a + LEN), 1), -abs(a + LEN / 2 - c)))
    return best, best + LEN
# sections longer than 15 s: take a 15 s part at the same relative position in both songs,
# choosing the position that keeps the most notes (the smaller of the two sides)
def keyof(r):
    key = OVERRIDE.get((r['pid'], r['side']), r['key'] and tuple(r['key']))
    assert key is not None and (r['q'] >= 0.9 or (r['pid'], r['side']) in OVERRIDE or r['pid'] in ('T10', 'N81')), r
    return tuple(key)
bypid = {}
for r in plan: bypid.setdefault(r['pid'], []).append(r)
frac = {}
for pid, rs in bypid.items():
    longs = [r for r in rs if r['t1'] - r['t0'] > LEN]
    if not longs: continue
    def cnt(r, f):
        ns = mono(ld(r['src'])['parts'][keyof(r)]['notes']); a = r['t0'] + f * (r['t1'] - r['t0'] - LEN)
        return sum(1 for x in ns if a - 0.01 <= x[0] < a + LEN)
    fs = [i / 20 for i in range(21)]
    frac[pid] = max(fs, key=lambda f: (min(cnt(r, f) for r in longs), -abs(f - 0.5)))
out = []
for r in plan:
    key = keyof(r)
    ns = mono(ld(r['src'])['parts'][tuple(key)]['notes'])
    if r['t1'] - r['t0'] > LEN:
        a = r['t0'] + frac[r['pid']] * (r['t1'] - r['t0'] - LEN); b = a + LEN
    else:
        a, b = choose(ns, r['t0'], r['t1'])
    n = write_clip(r['src'], key, a, b, F + f"midi/{r['pid']}_{r['side']}.mid")
    inwin = [x for x in ns if x[0] >= a - 0.01 and x[0] < b]
    out.append(dict(pid=r['pid'], side=r['side'], key=list(key), a=round(a, 2), b=round(b, 2), dur=round(b - a, 2), notes=n,
                    sound=round(sounding(inwin, a, b), 1), first=round(inwin[0][0] - a, 2) if inwin else None, last=round(b - max(x[1] for x in inwin), 2) if inwin else None,
                    m0=round(r['t0'] - a, 2), m1=round(r['t1'] - a, 2), src=r['src']))
json.dump(out, open('recut/fix_out_'+str(int(LEN))+'.json', 'w'), indent=1)
import statistics as s
for lab, sel in [('pos', [o for o in out if o['pid'][0] == 'T']), ('neg', [o for o in out if o['pid'][0] == 'N'])]:
    print(lab, len(sel), 'dur<15:', [(o['pid'] + o['side'], o['dur']) for o in sel if o['dur'] < LEN - 0.01],
          '\n  notes med', s.median(o['notes'] for o in sel), 'sound med', s.median(o['sound'] for o in sel),
          'lead silence>3s', sum(1 for o in sel if o['first'] > 3), 'tail silence>3s', sum(1 for o in sel if o['last'] > 3), 'notes<10', sum(1 for o in sel if o['notes'] < 10))

for o in out:
    if o['notes'] < 10: print('few notes', o['pid'], o['side'], o['notes'], o['dur'])
