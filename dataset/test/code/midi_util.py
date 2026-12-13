"""MIDI reading utilities for notes by track/channel, lyric events and timing in seconds."""
import mido, collections

def load(path):
    mid = mido.MidiFile(path, clip=True)
    # tempo map (tick -> sec)
    tempos = []
    for tr in mid.tracks:
        t = 0
        for m in tr:
            t += m.time
            if m.type == 'set_tempo': tempos.append((t, m.tempo))
    tempos.sort()
    if not tempos or tempos[0][0] != 0: tempos.insert(0, (0, 500000))
    tpb = mid.ticks_per_beat
    cum = [0.0]
    for i in range(1, len(tempos)):
        cum.append(cum[-1] + (tempos[i][0]-tempos[i-1][0]) * tempos[i-1][1] / 1e6 / tpb)
    import bisect
    ticks = [x[0] for x in tempos]
    def t2s(tick):
        i = bisect.bisect_right(ticks, tick) - 1
        return cum[i] + (tick - ticks[i]) * tempos[i][1] / 1e6 / tpb
    parts = collections.defaultdict(lambda: dict(notes=[], name='', prog=0))
    lyrics = []
    for ti, tr in enumerate(mid.tracks):
        t = 0; on = {}; name = ''
        for m in tr:
            t += m.time
            if m.type == 'track_name': name = m.name
            elif m.type in ('lyrics', 'text'):
                txt = m.text
                if not txt.startswith('@'): lyrics.append((t2s(t), txt))
            elif m.type == 'program_change':
                parts[(ti, m.channel)]['prog'] = m.program
            elif m.type == 'note_on' and m.velocity > 0:
                on.setdefault((m.channel, m.note), []).append((t, m.velocity))
            elif m.type == 'note_off' or (m.type == 'note_on' and m.velocity == 0):
                k = (m.channel, m.note)
                if on.get(k):
                    st, vel = on[k].pop(0)
                    parts[(ti, m.channel)]['notes'].append((t2s(st), t2s(t), m.note, vel))
        for k in parts:
            if k[0] == ti and not parts[k]['name']: parts[k]['name'] = name
    for k in parts: parts[k]['notes'].sort()
    lyrics.sort()
    bpm = 60e6 / tempos[0][1]
    return dict(parts=dict(parts), lyrics=lyrics, bpm=bpm, tempos=tempos, tpb=tpb, length=mid.length)

def mono(notes):
    """Build a skyline melody by keeping the highest note among near-simultaneous onsets."""
    out = []
    for n in sorted(notes, key=lambda x: (round(x[0], 2), -x[2])):
        if out and abs(n[0] - out[-1][0]) < 0.03: continue
        out.append(n)
    return out

def describe(path):
    d = load(path)
    rows = []
    for (ti, ch), p in sorted(d['parts'].items()):
        ns = p['notes']
        if not ns: continue
        pit = [n[2] for n in ns]
        m = mono(ns)
        rows.append((ti, ch, p['name'][:22], p['prog'], len(ns), round(len(m)/len(ns), 2), min(pit), round(sum(pit)/len(pit)), max(pit), round(ns[0][0]), round(ns[-1][1])))
    return d, rows
