"""Negative (label 0) pairs from the final 46 positives.
For each positive i: original of i x new song of another positive j (unrelated by the rules below).
 kind=random: one random eligible j.  kind=hard: of 6 other random eligible j, the one with the most similar section.
The section is chosen exactly like the positives: best 22 s window over all non-drum track pairs, counting distinct matched interval 3-grams."""
import sys, json, random, re
src = open('recut/recut.py').read().split('pairs = list(')[0]
sys.argv = ['x', 'up/cs441_handoff/work']; ns = {}; exec(src, ns)
def best(a, b):
    try: return ns['best'](a, b)
    except Exception as e: return None
L = json.load(open('recut/final_files.json'))
GROUP = {'the police': 'police', 'sting': 'police', 'michael jackson': 'mj', 'nirvana': 'nirvana', 'johann pachelbel': 'pachelbel'}
def who(s):
    s = re.sub(r'\(.*?\)', '', s.lower()).split(' feat')[0].strip()
    return GROUP.get(s, s)
def ok(i, j):
    a, b = L[i], L[j]
    if i == j or a['ot'] == b['ot'] or a['ot'] == b['nt'] or a['nt'] == b['nt']: return False
    if who(a['oa']) in (who(b['oa']), who(b['na'])): return False
    return True
rng = random.Random(441)
out = json.load(open('recut/neg.json')) if __import__('os').path.exists('recut/neg.json') else {}
used = set()
for i, a in enumerate(L):
    if a['tid'] in out: continue
    el = [j for j in range(len(L)) if ok(i, j)]
    rng.shuffle(el)
    jr = el[0]; r = best(a['fo'], L[jr]['fn'])
    cands = []
    for j in el[1:7]:
        s = best(a['fo'], L[j]['fn'])
        if s: cands.append((s['distinct'], s['score'], j, s))
    cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
    jh, sh = (cands[0][2], cands[0][3]) if cands else (None, None)
    out[a['tid']] = dict(random=dict(j=L[jr]['tid'], obs=r), hard=dict(j=jh is not None and L[jh]['tid'], obs=sh, tried=[L[c[2]]['tid'] for c in cands], tried_distinct=[c[0] for c in cands]))
    json.dump(out, open('recut/neg.json', 'w'), indent=1)
    print(a['tid'], 'random', L[jr]['tid'], r and r['distinct'], '| hard', jh is not None and L[jh]['tid'], sh and sh['distinct'], flush=True)
