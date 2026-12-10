import pickle,collections,chess,json,glob,os,sys
ME="<team-player-id>"
VAL={1:1,2:3,3:3,4:5,5:9,6:0}
def bal(b,col):
    s=0
    for sq,p in b.piece_map().items():
        s+=VAL[p.piece_type]*(1 if p.color==col else -1)
    return s
def sees(b,col):
    c=b.copy(stack=False); c.turn=col
    t=set(m.to_square for m in c.pseudo_legal_moves)
    return t
def events(moves):
    """yield per-game list of heavy losses: (ply_of_capture, loser_color, piece_type_lost, net_drop, walked_in, capturer_seen, lastmove_piece)"""
    b=chess.Board(); hist=[]; out=[]
    boards=[b.copy(stack=False)]
    ms=[]
    for u in moves:
        try: m=chess.Move.from_uci(u)
        except: break
        if m not in b.pseudo_legal_moves:
            # castling/king capture oddities: try push anyway
            pass
        cap=b.piece_at(m.to_square)
        ms.append((m,cap,b.piece_at(m.from_square)))
        try: b.push(m)
        except Exception as e: break
        boards.append(b.copy(stack=False))
    n=len(ms)
    for p in range(1,n):
        m,cap,mover=ms[p]
        if cap is None or cap.piece_type not in (5,4,3,2): continue
        loser=cap.color
        # balance for loser before loser's previous move (boards[p-1]) and after loser's reply (boards[min(p+2,n)])
        before=bal(boards[p-1],loser); after=bal(boards[min(p+2,n)],loser)
        drop=before-after
        if drop < VAL[cap.piece_type]-1.5: continue   # traded
        pm,pcap,pmover=ms[p-1]
        walked = (pm.to_square==m.to_square)
        seen = m.from_square in sees(boards[p-1],loser) # capturer visible to loser before loser's move
        out.append((p,loser,cap.piece_type,drop,walked,seen,bool(pcap)))
    return out,n
if __name__=='__main__':
    own=pickle.load(open('own.pkl','rb'))
    lb=json.load(open(os.path.expanduser('~/fow-sprint/data/leaderboard-20261208T1600Z.json')))
    lst=[v for v in lb.values() if isinstance(v,list)][0]
    rating={t['name'] if 'name' in t else t.get('team'):t.get('rating') for t in lst}
    tot=collections.Counter(); rows=[]
    for r in own.values():
        w=r['whitePlayerId']==ME; v=r['whiteVersion'] if w else r['blackVersion']
        if v<12: continue
        col=chess.WHITE if w else chess.BLACK
        res=r['result']; s=0.5 if res=='1/2-1/2' else (1.0 if (res=='1-0')==w else 0.0)
        ev,n=events(r['moves'])
        opp=r['black'] if w else r['white']
        rows.append(dict(id=r['id'],v=v,w=w,s=s,opp=opp,orat=rating.get(opp),n=n,ev=ev,col=col))
    pickle.dump(rows,open('own_ev.pkl','wb'))
    N=len(rows); mv=sum(r['n'] for r in rows)/2
    print('games',N,'own moves',mv, 'score',sum(r['s'] for r in rows)/N)
    for who in ('us','them'):
        for pt,name in ((5,'queen'),(4,'rook'),(3,'bishop'),(2,'knight')):
            games=[]; cnt=0; walk=0; seen=0; first=0
            for r in rows:
                es=[e for e in r['ev'] if e[2]==pt and ((e[1]==r['col'])==(who=='us'))]
                if es:
                    games.append(r); cnt+=len(es); walk+=sum(e[4] for e in es); seen+=sum(e[5] for e in es)
            sc=sum(r['s'] for r in games)/max(1,len(games))
            print(f"{who:5s} loses {name:6s}: events {cnt} ({cnt/mv*1000:.1f}/1000 moves), games {len(games)} ({len(games)/N:.1%}), our score in them {sc:.2f}, walked-in {walk}, capturer seen {seen}")
