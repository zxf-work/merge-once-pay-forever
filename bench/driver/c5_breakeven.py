# Break-even query volumes (desk analysis of existing lifecycle JSONs; paper Figure 6).
#   python3 bench/driver/c5_breakeven.py [TARGET_RECALL=0.9] [RESULTS_ROOT=results/A] > results/derived/A_c5_breakeven_0.9.md
# RESULTS_ROOT defaults to results/A relative to the working directory; pass it to run from elsewhere.
"""C5 break-even, compact. A = robust op, B = cheap op; same round = same live set.
Q*_r = (mergeA_r - mergeB_r) / (qB_r - qA_r)  queries in interval r.  cum Q* = sum savings / sum per-query extra
(equal query volume per interval). rho* = Q*/S, S = vectors ingested per merge interval = n/(R+1).
dcs: merge dcs vs search dcs/query (same code base only).  time: merge CPU-s vs search dcs/query x ns/dcs, where
ns/dcs = median over rounds of single-thread us/dcs of op A's own search curve at target recall (robust; differencing
us directly is too noisy)."""
import json, sys, math, glob, os, statistics as st
T=sys.argv[1] if len(sys.argv)>1 else '0.9'
def lc(path):
    d=json.load(open(path)); out={}; op=d.get('operator','')
    flat = not op.startswith(('hnsw','lucene'))
    for r in d['rounds']:
        c=(r.get('cost_medoid') if flat else r.get('cost')) or {}; u=(r.get('cost_us_medoid') if flat else r.get('cost_us')) or {}
        sep= op=='hnsw_separate'
        out[r['round']]=dict(n=r['size'], mdcs=0.0 if sep else r.get('merge_dcs'), mcpu=0.0 if sep else r.get('merge_cpu_s'), q=c.get(T), qus=u.get(T))
    return out, d.get('R') or d.get('n_merges'), d.get('threads')
def nsdcs(A):
    v=[a['qus']*1e3/a['q'] for a in A.values() if a['q'] and a['qus'] and a['q']==a['q'] and a['qus']==a['qus']]
    return st.median(v) if v else None
def be(A,B,km,ns=None):
    S=E=0.0; per={}
    for r in sorted(set(A)&set(B)):
        a,b=A[r],B[r]
        if None in (a[km],b[km],a['q'],b['q']) or a['q']!=a['q'] or b['q']!=b['q']: per[r]='na'; continue
        sav=a[km]-b[km]; ext=(b['q']-a['q'])*(1.0 if ns is None else ns*1e-9)
        S+=sav; E+=ext
        per[r]=cls(sav,ext)
    return cls(S,E,cum=True), per
def cls(s,e,cum=False):
    if s>0 and e>0: return s/e if cum else '%.3g'%(s/e)
    if s>=0 and e<=0: return 'Bdom'
    if s<=0 and e>=0: return 'Adom'
    return 'rev %.3g'%(s/e)   # B dearer but faster to query: B pays off above this many queries
def fmt(x): return '%.3g'%x if isinstance(x,float) else x
def row(label,A,B,R,Sseg,timing=True):
    ns=nsdcs(A); q1,p1=be(A,B,'mdcs'); 
    out='| %s | %s | %s | %s |'%(label, fmt(q1), fmt(q1/Sseg) if isinstance(q1,float) else '-', p1[max(p1)])
    if timing and ns:
        q2,p2=be(A,B,'mcpu',ns); out+=' %s | %s | %.0f |'%(fmt(q2), fmt(q2/Sseg) if isinstance(q2,float) else '-', ns)
    else: out+=' - | - | - |'
    print(out)
R=sys.argv[2] if len(sys.argv)>2 else 'results/A'
print('target recall',T)
print('\n### closure vs insert (flat)\n| run | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs |\n|---|---|---|---|---|---|---|')
files=sorted(glob.glob(R+'/cpu/f2_sift1m_*_insert.json')+glob.glob(R+'/cluster/f2_*_insert.json'))
files=[f for f in files if 'leveled' not in f]
files+=sorted(glob.glob(R+'/cluster/big/big_*_insert.json')+glob.glob(R+'/cluster/msmarco100m/big_*_insert.json'))
for fi in files:
    fc=fi.replace('_insert.json','_closure.json')
    if not os.path.exists(fc): continue
    (A,Rr,th),(B,_,_)=lc(fi),lc(fc); n=A[max(A)]['n']
    row(os.path.basename(fi).replace('_insert.json','').replace('f2_','').replace('big_',''),A,B,Rr,n/(Rr+1))
print('\n### hnsw_separate (no merge) vs hnsw_insert\n| run | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs |\n|---|---|---|---|---|---|---|')
files=sorted(glob.glob(R+'/cpu/f2_sift1m_*_hnsw_insert.json')+glob.glob(R+'/cluster/f2_*_hnsw_insert.json'))
files=[f for f in files if 'leveled' not in f]
files+=sorted(glob.glob(R+'/cluster/big/big_*_hnsw_insert.json')+glob.glob(R+'/cluster/msmarco100m/big_*_hnsw_insert.json'))
for fi in files:
    fs=fi.replace('_hnsw_insert.json','_hnsw_separate.json')
    if not os.path.exists(fs): continue
    (A,Rr,th),(B,_,_)=lc(fi),lc(fs); n=A[max(A)]['n']
    row(os.path.basename(fi).replace('_hnsw_insert.json','').replace('f2_','').replace('big_',''),A,B,Rr,n/(Rr+1))
def delops(path):
    d=json.load(open(path)); res={}
    for name,o in d['operators'].items():
        sep=name=='hnsw_separate'
        res[name]={r['round']:dict(n=r['live'], mdcs=0.0 if sep else r.get('merge_dcs'), mcpu=0.0 if sep else r.get('merge_cpu_s'), q=r['ev']['cost'].get(T), qus=r['ev']['cost_us'].get(T)) for r in o['rounds']}
    return res, d['R_merges'], d['n0']
print('\n### deletes (C6)\n| run | pair (A -> B) | Q* dcs | rho* dcs | Q*_last dcs | Q* time | rho* time | ns/dcs |\n|---|---|---|---|---|---|---|---|')
for f in sorted(glob.glob(R+'/cpu/del/del_sift1m_R5_*.json')+glob.glob(R+'/cpu/del10m/del_*.json')+glob.glob(R+'/gpu/del/del_gist1m_R5_*.json')):
    if '_hi_' in f or '_drop' in f: continue
    o,Rr,n0=delops(f); nm=os.path.basename(f)[4:-5]
    for a,b in (('insert','closure'),('hnsw_insert','lucene_rule'),('hnsw_insert','hnsw_separate')):
        if a in o and b in o:
            dc = a=='insert' or b=='hnsw_separate'
            import io,contextlib
            buf=io.StringIO()
            with contextlib.redirect_stdout(buf): row(nm,o[a],o[b],Rr,n0/(Rr+1))
            s=buf.getvalue().strip().split('|')
            if not dc: s[2:5]=[' n/a (cross-code dcs) ']*3
            print('|'+s[1]+'| %s -> %s |'%(a,b)+'|'.join(s[2:]))

print('\n### CAGRA FASTENER (B) vs REBUILD (A), GPU seconds; query = GPU s per query at %s in 10K-query batches' % T)
print('| run | Q* | rho* | per round |\n|---|---|---|---|')
for f in sorted(glob.glob(R+'/gpu/cagra/cagra_*.json')):
    d=json.load(open(f)); 
    if 'eval' not in d: continue
    ch={m:{l['round']:l for l in d['chains'][m]['lines'] if 'round' in l and 'verify' not in l} for m in d['chains']}
    S=E=0.0; per=[]
    nq=d.get('nq_gpu',10000)
    for r,e in sorted(d['eval'].items(), key=lambda x:int(x[0])):
        r=int(r); a=ch['rebuild'][r].get('merge_s', ch['rebuild'][r].get('build_s')); b=ch['fastener'][r]['merge_s']
        tA=e['rebuild']['gpu_s'].get(T); tB=e['fastener']['gpu_s'].get(T)
        sav=a-b; ext=(tB-tA)/nq; S+=sav; E+=ext; per.append('r%d:%s'%(r,cls(sav,ext)))
    n=d['n']; Rr=d['R_merges']
    c=cls(S,E,cum=True)
    print('| %s | %s | %s | %s |'%(os.path.basename(f)[6:-5], fmt(c), fmt(c/(n/(Rr+1))) if isinstance(c,float) else '-', ' '.join(per)))
