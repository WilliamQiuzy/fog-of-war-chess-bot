import pickle,collections
ME="<team-player-id>"
own=pickle.load(open('own.pkl','rb'))
G=[]
for r in own.values():
    w=r['whitePlayerId']==ME
    v=r['whiteVersion'] if w else r['blackVersion']
    if v<12: continue
    res=r['result']; s=0.5 if res=='1/2-1/2' else (1.0 if (res=='1-0')==w else 0.0)
    G.append(dict(id=r['id'],t=r['createdAt'],w=w,v=v,opp=r['black'] if w else r['white'],ov=r['blackVersion'] if w else r['whiteVersion'],s=s,m=r['moves']))
G.sort(key=lambda g:g['t'])
print(len(G))
def lcp(a,b):
    n=0
    for x,y in zip(a,b):
        if x!=y: break
        n+=1
    return n
# for each game: longest common prefix with any EARLIER game of same colour (any opponent), and who broke it
import statistics
for col in (True,False):
    gs=[g for g in G if g['w']==col]
    rows=[]
    for i,g in enumerate(gs):
        best=(0,None)
        for h in gs[:i]:
            if col==False and (g['v']>=13)!=(h['v']>=13): continue
            n=lcp(g['m'],h['m'])
            if n>best[0]: best=(n,h)
        rows.append((g,best))
    print('WHITE' if col else 'BLACK', len(gs))
    for thr in (8,12,16,20,30,40,60):
        k=[(g,b) for g,b in rows if b[0]>=thr]
        full=[(g,b) for g,b in k if b[0]>=min(len(g['m']),len(b[1]['m']))-1]
        same=sum(1 for g,b in k if g['opp']==b[1]['opp'])
        agree=sum(1 for g,b in k if g['s']==b[1]['s'])
        print(f"  lcp>={thr}: {len(k)} games ({len(k)/len(gs):.1%}); same opp {same}; outcome agrees {agree}; score {sum(g['s'] for g,b in k)}/{len(k)}")
    # who breaks: at divergence ply p (0-based), white moves at even p
    brk=collections.Counter()
    for g,b in rows:
        n=b[0]
        if n>=8 and b[1] is not None and n<min(len(g['m']),len(b[1]['m'])):
            us=( (n%2==0)==col )
            brk[('us' if us else 'them', 'sameopp' if g['opp']==b[1]['opp'] else 'diffopp')]+=1
    print('  break by',dict(brk))
