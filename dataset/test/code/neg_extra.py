"""8 extra negatives (N93-N100) to reach 100: 8 different positives (seed 443), 4 random + 4 hard.
Same rules as negatives.py; (original, new song) pairs already used are skipped."""
import sys, json, random, csv
exec(open('recut/negatives.py').read().split('rng = random.Random(441)')[0])
neg = json.load(open('recut/neg.json'))
tid = [x['tid'] for x in L]
usedpair = set((t, neg[t][k]['j']) for t in neg for k in ('random', 'hard') if neg[t][k]['obs'])
rng = random.Random(443)
pick = rng.sample(range(len(L)), 8)
extra = []
for n, i in enumerate(pick):
    kind = 'random' if n < 4 else 'hard'
    el = [j for j in range(len(L)) if ok(i, j) and (tid[i], tid[j]) not in usedpair]
    rng.shuffle(el)
    if kind == 'random':
        for j in el:
            s = best(L[i]['fo'], L[j]['fn'])
            if s: break
        extra.append(dict(t=tid[i], kind=kind, j=tid[j], obs=s, tried=[tid[j]]))
    else:
        c = []
        for j in el[:6]:
            s = best(L[i]['fo'], L[j]['fn'])
            if s: c.append((s['distinct'], s['score'], j, s))
        c.sort(key=lambda t: (t[0], t[1]), reverse=True)
        extra.append(dict(t=tid[i], kind=kind, j=tid[c[0][2]], obs=c[0][3], tried=[tid[x[2]] for x in c]))
    e = extra[-1]; print(e['t'], kind, e['j'], e['obs']['distinct'], flush=True)
json.dump(extra, open('recut/neg_extra.json', 'w'), indent=1)
