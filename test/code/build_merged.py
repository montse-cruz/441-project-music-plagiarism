import sys, os, csv, json, shutil, mido
W = 'up/cs441_handoff/work'; sys.path.insert(0, W + '/scripts')
from midi_util import load, mono
from find_segments import CFG
OUT = '/mnt/project-files/final_project/merged_testset/'
os.makedirs(OUT + 'midi', exist_ok=True)
def write_clip(src, key, t0, t1, fn):
    d = load(src); p = d['parts'][tuple(key)]
    ns = [n for n in mono(p['notes']) if n[0] >= t0 - 0.01 and n[0] < t1]
    mid = mido.MidiFile(ticks_per_beat=480); tr = mido.MidiTrack(); mid.tracks.append(tr)
    tr.append(mido.MetaMessage('set_tempo', tempo=500000))
    tr.append(mido.Message('program_change', program=p['prog'], channel=0))
    ev = []
    for s, e, pitch, vel in ns:
        ev.append((round((s - t0) * 960), 1, pitch, vel)); ev.append((round((min(e, t1) - t0) * 960), 0, pitch, 0))
    ev.sort(key=lambda x: (x[0], x[1])); last = 0
    for t, on, pitch, vel in ev:
        tr.append(mido.Message('note_on', note=pitch, velocity=vel if on else 0, channel=0, time=max(0, t - last))); last = max(last, t)
    mid.save(fn); return len(ns)
res = json.load(open('recut/res.json'))
rows = list(csv.DictReader(open('/mnt/project-files/final_project/fresh_review/pairs_recut.csv', encoding='utf-8-sig')))
files = {}
for x in rows:
    pid = x['pair_id']
    if os.path.exists(f'{W}/raw_midi2/{pid}_o.mid'): files[pid] = (f'{W}/raw_midi2/{pid}_o.mid', f'{W}/raw_midi2/{pid}_n.mid')
for k, v in CFG.items(): files[k] = (f'{W}/raw_midi/{v[0]}', f'{W}/raw_midi/{v[2]}')
cols = ['test_id','source','source_pair_id','label','status','original_title','original_artist','new_title','new_artist','borrowed_part','evidence','evidence_url','cut_original_start_sec','cut_original_end_sec','cut_new_start_sec','cut_new_end_sec','match_check_p','match_distinct','uses_bass_track','midi_source_original','midi_source_new','clip_original','clip_new','note']
out = []; n = 0
for x in rows:
    if x['label'] != '1' or x['credit_status'] != 'credited' or x['recut_status'] not in ('pass', 'borderline'): continue
    if x['pair_id'] == 'P66': continue  # replaced by earlier work's Panini cut
    v = res[x['pair_id']]['obs']; n += 1; tid = f'T{n:02d}'
    fa, fb = files[x['pair_id']]
    ca, cb = f'midi/{tid}_a.mid', f'midi/{tid}_b.mid'
    write_clip(fa, v['ka'], v['a0'], v['a1'], OUT + ca); write_clip(fb, v['kb'], v['b0'], v['b1'], OUT + cb)
    out.append(dict(test_id=tid, source='new_chat', source_pair_id=x['pair_id'], label=1, status=x['recut_status'], original_title=x['original_title'], original_artist=x['original_artist'],
        new_title=x['new_title'], new_artist=x['new_artist'], borrowed_part=x['borrowed_part'], evidence=x['evidence'], evidence_url=x['evidence_url'] or 'see evidence',
        cut_original_start_sec=round(v['a0'], 2), cut_original_end_sec=round(v['a1'], 2), cut_new_start_sec=round(v['b0'], 2), cut_new_end_sec=round(v['b1'], 2),
        match_check_p=x['recut_p'], match_distinct=x['recut_distinct'], uses_bass_track=x['recut_uses_bass'], midi_source_original=x['midi_source_original'], midi_source_new=x['midi_source_new'],
        clip_original=ca, clip_new=cb, note=''))
# earlier work
E = '/mnt/project-files/final_project/handoff/02_test_midi_cuts/test_midi/'
old = {}
for r in csv.DictReader(open(E + 'README.csv', encoding='utf-8-sig')): old.setdefault(r['pair_id'], {})[r['side']] = r
cl = json.load(open('recut/clips33.json'))
OLDCRED = {'6': ('Aphex Twin (Richard D. James)', 'Blame_Game'), '8': ('Claus Norreen, Søren Rasted', 'Heaven_%26_Hell_(Ava_Max_album)'), '50': ('Tony Banks, Phil Collins, Mike Rutherford', 'This_Is_the_World_We_Live_In'),
 '55': ('Gianfranco Randone, Maurizio Lobina, Massimo Gabutti', 'Some_Say_(Nea_song)'), '103': ('Kurt Cobain', 'Panini_(song)'), '111': ('Dan Balan', "I_Don't_Wanna_Wait_(David_Guetta_and_OneRepublic_song)"),
 '113': ('Patrice Rushen, Terri McFadden, Freddie Washington', 'Men_in_Black_(song)'), '118': ('Sting', 'Money_for_Nothing'), '139': ('Steve Miller', 'Houdini_(Eminem_song)'),
 '140': ('Stevie Wonder', "Gangsta's_Paradise"), '154': ('George Merrill, Shannon Rubicam, Narada Michael Walden', 'How_Will_I_Know'), '171': ('Johann Pachelbel (composer credit)', 'Christmas_Canon')}
BIT = {'118': 'original MIDI came from bitmidi.com/uploads, which robots.txt disallows', '140': 'new-song MIDI came from bitmidi.com/uploads, which robots.txt disallows'}
for pid, (who, page) in OLDCRED.items():
    a, b = old[pid]['a'], old[pid]['b']; n += 1; tid = f'T{n:02d}'
    ca, cb = f'midi/{tid}_a.mid', f'midi/{tid}_b.mid'
    if pid == '113':
        R = '/mnt/project-files/final_project/handoff/03_raw_midi/candidates_62pairs/'
        write_clip(R + '113_a_os0.mid', [2, 1], 114.0, 131.48, OUT + ca); write_clip(R + '113_b_first0.mid', [6, 5], 214.17, 232.39, OUT + cb)
        t = (114.0, 131.48, 214.17, 232.39); p, dn, note = 0.04, 39, 're-cut 2026-11-28 (old cut spanned 179 s); p is from the 24-song check'
    else:
        shutil.copy(E + a['file'], OUT + ca); shutil.copy(E + b['file'], OUT + cb)
        c = cl['%03d' % int(pid)]; t = (a['cut_start_sec'], a['cut_end_sec'], b['cut_start_sec'], b['cut_end_sec']); p, dn, note = c['p'], c['distinct'], ''
    if pid in BIT: note = (note + '; ' if note else '') + BIT[pid]
    out.append(dict(test_id=tid, source='earlier_work', source_pair_id=pid, label=1, status='pass', original_title=a['song'], original_artist=a['artist'], new_title=b['song'], new_artist=b['artist'],
        borrowed_part='', evidence=f'Writer credits of the new song (Wikipedia) include {who}.', evidence_url='https://en.wikipedia.org/wiki/' + page,
        cut_original_start_sec=t[0], cut_original_end_sec=t[1], cut_new_start_sec=t[2], cut_new_end_sec=t[3], match_check_p=p, match_distinct=dn, uses_bass_track='no',
        midi_source_original=a['source_site'], midi_source_new=b['source_site'], clip_original=ca, clip_new=cb, note=note))
w = csv.DictWriter(open(OUT + 'pairs_merged.csv', 'w', encoding='utf-8-sig', newline=''), fieldnames=cols); w.writeheader(); w.writerows(out)
import collections; print(len(out), collections.Counter((r['source'], r['status']) for r in out))
