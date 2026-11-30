"""Sanity check of the final 20 s clips (not used as labels).
score = longest run of consecutive pitch intervals that both clips share exactly (any key),
        counted only if the run has at least 3 different intervals (so a two-note back-and-forth does not count);
        taken as the larger of: notes as written / repeated same-pitch notes merged."""
import mido, csv, json, sys, statistics as st
D = sys.argv[1]
def pit(fn): return [m.note for t in mido.MidiFile(fn).tracks for m in t if m.type == 'note_on' and m.velocity > 0]
def iv(p): return [b - a for a, b in zip(p, p[1:])]
def dd(p):
    o = p[:1]
    for x in p[1:]:
        if x != o[-1]: o.append(x)
    return o
def nrun(a, b):
    best = 0; prev = [0] * (len(b) + 1)
    for i in range(len(a)):
        cur = [0] * (len(b) + 1)
        for j in range(len(b)):
            if a[i] == b[j]:
                cur[j + 1] = prev[j] + 1
                if cur[j + 1] > best and len(set(a[i - cur[j + 1] + 1:i + 1])) >= 3: best = cur[j + 1]
        prev = cur
    return best
def score(pid):
    pa, pb = pit(f'{D}/midi/{pid}_a.mid'), pit(f'{D}/midi/{pid}_b.mid')
    return max(nrun(iv(pa), iv(pb)), nrun(iv(dd(pa)), iv(dd(pb)))), len(pa), len(pb)
if __name__ == '__main__':
    ids = sys.argv[2].split(',')
    print(json.dumps({p: score(p) for p in ids}))
