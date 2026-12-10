import pickle,collections
rows=pickle.load(open('own_tl.pkl','rb'))
def settled(tl):
    return [min(tl[i:i+3]) for i in range(len(tl)-2)] or [0]
def band(x): return '<1700' if x<1700 else '1700-1799' if x<1800 else '1800-1899' if x<1900 else '1900-1999' if x<2000 else '2000+'
B=collections.defaultdict(list)
for r in rows:
    r['sl']=settled(r['tl']); r['mx']=max(r['sl']); B[band(r['orat'])].append(r)
print("settled lead = balance held for 2 more plies")
tot=collections.Counter()
for k in ['<1700','1700-1799','1800-1899','1900-1999','2000+']:
    g=B[k]; n=len(g)
    out=[]
    for thr in (3,5,8):
        h=[x for x in g if x['mx']>=thr]
        out.append(f"lead>={thr}: {len(h)} games ({len(h)/n:.0%}) score {sum(x['s'] for x in h)/max(1,len(h)):.1%} lost pts {sum(1-x['s'] for x in h):.1f}")
        tot[thr,'n']+=len(h); tot[thr,'lost']+=sum(1-x['s'] for x in h)
    print(f"{k:10s} n={n:3d} total lost pts {sum(1-x['s'] for x in g):5.1f} | "+" | ".join(out))
    tot['n']+=n; tot['lost']+=sum(1-x['s'] for x in g)
print(dict(tot))
# draws
dr=[x for x in rows if x['s']==.5]
c=collections.Counter()
for x in dr:
    f=x['tl'][-1]; c['ahead>=5' if f>=5 else 'ahead 2-4' if f>=2 else 'level' if f>-2 else 'behind']+=1
print('draws by final balance',dict(c), 'n',len(dr))
c=collections.Counter()
for x in dr: c[band(x['orat'])]+=1
print(dict(c))
# losses: lead at peak then how long until loss; final balance in lost games that had settled lead>=5
L=[x for x in rows if x['s']==0 and x['mx']>=5]
c=collections.Counter()
for x in L:
    f=x['tl'][-2] if len(x['tl'])>1 else 0
    c['still ahead>=3 when king fell' if f>=3 else 'level-ish' if f>-3 else 'behind']+=1
print('losses after settled lead>=5:',len(L),dict(c))
L=[x for x in rows if x['s']==0]
c=collections.Counter()
for x in L:
    f=x['tl'][-2]
    c['ahead>=3' if f>=3 else 'level' if f>-3 else 'behind 3-8' if f>-9 else 'behind 9+']+=1
print('all losses by balance just before king fell:',len(L),dict(c))
W=[x for x in rows if x['s']==1]
c=collections.Counter()
for x in W:
    f=x['tl'][-2]
    c['ahead>=3' if f>=3 else 'level' if f>-3 else 'behind 3-8' if f>-9 else 'behind 9+']+=1
print('all wins by balance just before their king fell:',len(W),dict(c))
