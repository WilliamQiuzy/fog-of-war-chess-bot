import pickle,collections,chess,json,os
from queen import bal,VAL
ME="<team-player-id>"
own=pickle.load(open('own.pkl','rb'))
lb=json.load(open(os.path.expanduser('~/fow-sprint/data/leaderboard-20261208T1600Z.json')))
lst=[v for v in lb.values() if isinstance(v,list)][0]
print(lst[0].keys() if isinstance(lst[0],dict) else lst[0]); print({k:v for k,v in lb.items() if not isinstance(v,list)})
rat={t['id']:t.get('rating') for t in lst}
name={t['id']:t.get('name') for t in lst}
rows=[]
reasons=collections.Counter()
for r in own.values():
    w=r['whitePlayerId']==ME; v=r['whiteVersion'] if w else r['blackVersion']
    if v<12: continue
    col=chess.WHITE if w else chess.BLACK
    res=r['result']; s=0.5 if res=='1/2-1/2' else (1.0 if (res=='1-0')==w else 0.0)
    oid=r['blackPlayerId'] if w else r['whitePlayerId']
    b=chess.Board(); tl=[0]
    for u in r['moves']:
        b.push(chess.Move.from_uci(u)); tl.append(bal(b,col))
    reasons[(r['reason'],s)]+=1
    rows.append(dict(id=r['id'],v=v,w=w,s=s,opp=name.get(oid, r['black'] if w else r['white']),orat=rat.get(oid) or 0,n=len(r['moves']),tl=tl,reason=r['reason'],t=r['createdAt']))
pickle.dump(rows,open('own_tl.pkl','wb'))
print(reasons)
def band(x): return '<1700' if x<1700 else '1700-1799' if x<1800 else '1800-1899' if x<1900 else '1900-1999' if x<2000 else '2000+'
B=collections.defaultdict(list)
for r in rows: B[band(r['orat'])].append(r)
def E(d): return 1/(1+10**(-d/400))
for k in ['<1700','1700-1799','1800-1899','1900-1999','2000+']:
    g=B[k]; n=len(g); sc=sum(x['s'] for x in g)
    e2000=sum(E(2000-x['orat']) for x in g); e1860=sum(E(1860-x['orat']) for x in g)
    # shapes of non-wins
    lost=[x for x in g if x['s']<1]
    thrown=sum(1 for x in lost if max(x['tl'])>=3); thrown5=sum(1 for x in lost if max(x['tl'])>=5)
    never=sum(1 for x in lost if max(x['tl'])<=1)
    dr=sum(1 for x in g if x['s']==.5)
    firstlead=sum(1 for x in g if next((1 if t>=2 else -1 for t in x['tl'] if abs(t)>=2),0)==1)
    print(f"{k:10s} n={n:3d} score={sc:5.1f} ({sc/n:.1%}) exp@1860={e1860:5.1f} exp@2000={e2000:5.1f} short={e2000-sc:5.1f} | nonwins {len(lost)} (draws {dr}) had lead>=3: {thrown}, >=5: {thrown5}, never ahead: {never} | first lead ours {firstlead/n:.0%}")
# per-opponent shortfall vs a 2000 player
O=collections.defaultdict(list)
for r in rows: O[r['opp']].append(r)
t=[]
for o,g in O.items():
    sc=sum(x['s'] for x in g); e=sum(E(2000-x['orat']) for x in g)
    t.append((e-sc,o,len(g),sc,g[0]['orat']))
t.sort(reverse=True)
for x in t[:22]: print(f"{x[1][:28]:28s} rating {x[4]:6.0f} games {x[2]:3d} score {x[3]:5.1f} short of 2000-level {x[0]:5.1f}")
print('total shortfall',sum(x[0] for x in t), 'games',len(rows))
