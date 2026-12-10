import json,gzip,glob,pickle,os
ME="<team-player-id>"
D=os.path.expanduser('~/fow-sprint/data/replays')
own={}; recent={}
for f in sorted(glob.glob(D+'/compact-*.jsonl.gz')):
    with gzip.open(f,'rt') as g:
        for l in g:
            if ME in l:
                r=json.loads(l); r.pop('finalBoard',None); own[r['id']]=r
            elif '"createdAt":"2026-11-2' in l or '"createdAt":"2026-11-30' in l or '"createdAt":"2026-12-' in l:
                r=json.loads(l); r.pop('finalBoard',None); r.pop('clocks',None); recent[r['id']]=r
pickle.dump(own,open('own.pkl','wb')); pickle.dump(recent,open('recent.pkl','wb'))
print(len(own),len(recent))
import collections
c=collections.Counter()
for r in own.values():
    v=r['whiteVersion'] if r['whitePlayerId']==ME else r['blackVersion']; c[v]+=1
print(sorted(c.items()))
print(max(r['createdAt'] for r in own.values()), max(r['createdAt'] for r in recent.values()))
