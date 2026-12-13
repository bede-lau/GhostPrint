"""Cross-fit the graph ranker by simulation and learn how much to trust nearby alerts."""
import argparse
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from joint_fit import TRAIN, TEST, CACHE, OUT, engine, fit, load

C = pl.col


def shortlist(score):
    k = len(score) // 30
    return np.argpartition(-score, k)[:k]


def expanded(score):
    """Include orders within 12 first placements of a positive first-pass margin."""
    hits = np.flatnonzero(score > 0)
    mask = np.zeros(len(score), dtype=bool)
    mask[shortlist(score)] = True
    for offset in range(-12, 13):
        near = hits + offset
        mask[near[(near >= 0) & (near < len(score))]] = True
    return np.flatnonzero(mask)


def support(row, f, score, public, campaign=False, *, select=shortlist, test_root=TEST):
    path = test_root/'features'/(row['file_id']+'.parquet') if public else engine.resolve_train_tape(row['file_id'])
    t = pl.read_parquet(path,columns=['timestamp','order_id','msg_type','side','price','size'])
    ns=t['timestamp'].cast(pl.Int64).to_numpy()
    t=t.with_columns(time=(ns-ns[0])*1e-6).with_row_index('i')
    orders=t.group_by('order_id').agg(
        C('i').first(), C('i').last().alias('j'), C('time').first().alias('a'),
        C('time').last().alias('b'), C('side').first(), C('price').first(), C('size').first())
    frame=f.select('order_id','n_place').join(orders,on='order_id',maintain_order='left')
    a,b,i,j,s,p,q,m=[frame[k].to_numpy().astype(float) for k in ('a','b','i','j','side','price','size','n_place')]
    p=np.rint(p/row['tick_size'])
    index=select(score)
    u=index[:,None]
    v=np.clip(u+np.r_[-36:0,1:37],0,len(f)-1)
    da,db=abs(a[u]-a[v]),abs(b[u]-b[v])
    dx=abs(p[u]-p[v])
    dm=abs(m[u]-m[v])
    ds,de=abs(i[u]-i[v]),abs(j[u]-j[v])
    ratio=np.minimum(q[u],q[v])/np.maximum(q[u],q[v])
    rel=abs((b[u]-a[u])-(b[v]-a[v]))/(1+np.maximum(b[u]-a[u],b[v]-a[v]))
    possible=(s[u]==s[v])&(dx>=1)&(dx<=24)&(v!=u)
    z=score[v]
    entry=np.log1p(da/30)
    leave=np.log1p(db/30)
    scores=[score[index]]
    for cost in (entry+leave,entry,leave,np.log1p(20*rel)+entry,entry+leave+3*dm,
                 np.log1p(ds)+np.log1p(de)+dm+np.maximum(dx-3,0),entry+4*(1-ratio)+dm):
        w=np.where(possible,z-cost,-99)
        values=np.partition(w,-3,axis=1)
        scores.extend([values[:,-3],values[:,-2],values[:,-1]])
        win=(np.arange(len(index)),w.argmax(1))
        scores.extend(x[win] for x in (z,da,db,dx,dm,ds,de,rel,ratio))
    # Marginal evidence for temporally concentrated campaigns outside this burst.
    prob=1/(1+np.exp(-score))
    total=np.r_[0,prob.cumsum()]
    for radius in (1000,30000,180000,600000):
        low,high=np.searchsorted(a,a[index]-radius),np.searchsorted(a,a[index]+radius,'right')
        scores.extend([total[high]-total[low]-prob[index],high-low])
    if campaign:
        # Separate evidence from distinct bursts and from within this burst.
        high=a[score>0]
        t0=a[index]
        before,after=np.searchsorted(high,[t0-5000,t0+5000])
        for sec in (90,240,480,900,1800):
            lo,hi=np.searchsorted(high,[t0-sec*1000,t0+sec*1000])
            scores.extend([before-lo+hi-after,np.minimum(before-lo,hi-after)])
        gaps=np.diff(high,prepend=-np.inf)
        high=high[gaps>5000]
        for sec in (180,480,1200):
            lo,hi=np.searchsorted(high,[t0-sec*1000,t0+sec*1000])
            scores.append(hi-lo)
        scores.extend([t0,a[-1]-t0,t0/a[-1]])
        for window in (300,3000):
            group=possible & (da<window) & (z>-2)
            vals=np.where(group,a[v],a[u])
            start=vals.min(axis=1)
            last=vals.max(axis=1)
            end=np.where(group,b[v],b[u]).min(axis=1)
            finish=np.where(group,b[v],b[u]).max(axis=1)
            dist=f['dist0'].to_numpy()
            scores.extend([group.sum(axis=1),last-start,finish-end,end-last,
                           np.where(group,dist[v],dist[u]).min(axis=1),
                           (group & (f['fills'].to_numpy()[v]>0)).sum(axis=1),
                           (group & (dm==0)).sum(axis=1)])
            # A possible beneficiary can rest on the other side or take liquidity.
            side=t['side'].to_numpy()
            trade=(t['msg_type']=='TRADE').to_numpy()
            for event,sign in ((trade,1),(trade,-1),((t['msg_type']=='PLACE').to_numpy(),-1)):
                prev=np.full(len(index),np.inf)
                nxt=prev.copy()
                near=prev.copy()
                count=prev.copy()
                for direction in (1,-1):
                    mask=s[index]==direction
                    times=t['time'].to_numpy()[event&(side==sign*direction)]
                    left=np.searchsorted(times,start[mask])
                    right=np.searchsorted(times,last[mask])
                    top=np.searchsorted(times,end[mask])
                    prev[mask]=start[mask]-np.r_[-np.inf,times][left]
                    nxt[mask]=np.r_[times,np.inf][right]-last[mask]
                    near[mask]=end[mask]-np.r_[-np.inf,times][top]
                    count[mask]=top-left
                scores.extend([np.minimum(1e6,h) for h in (prev,nxt,near,count)])
    x=f[index].select(engine.feature_columns(f)).to_numpy().astype('f')
    return index,np.column_stack([*scores,x]).astype('f')


def main(public, campaign=False, ensemble=False, *, wide=False, test_root=TEST, augment=None):
    select = expanded if wide else shortlist
    CACHE.mkdir(parents=True,exist_ok=True)
    labels=pl.read_parquet(TRAIN/'labels.parquet').partition_by('file_id',as_dict=True)
    groups=pl.read_parquet(TRAIN/'files.parquet').sort('file_id').partition_by('symbol')
    rows=[g.row(i,named=True) for i in range(16) for g in groups]
    n=80 if public else 60
    target=list(pl.read_parquet(test_root/'files.parquet').iter_rows(named=True)) if public else rows[n:]
    train,meta,results=[],[],[]
    rng=np.random.default_rng(1404)

    def candidates(row, f, z, testing):
        idx,x=support(row,f,z,testing,campaign,select=select,test_root=test_root)
        if augment is not None:
            extra=augment(row,f,z,idx,test_root if testing else TRAIN)
            if extra.shape[0]!=len(idx) or np.isinf(extra).any():
                raise ValueError("Invalid candidate features")
            x=np.column_stack([x,extra]).astype('f')
        return idx,x

    def truth(row,f):
        y=f.select('order_id').join(labels[row['file_id'],],on='order_id',validate='1:1',maintain_order='left')['label'].to_numpy()
        assert len(y)==len(f) and np.isfinite(y).all()
        return y

    for row in rows[:n]:
        f=load(row)
        y=truth(row,f)
        take=(y==1)|(rng.random(len(y))<.035)
        train.append((f.filter(take).select(engine.feature_columns(f)).to_numpy().astype('f'),y[take]))
    for fold in range(3):
        model=fit([part for i,part in enumerate(train) if (i//5)%3!=fold])
        for i,row in enumerate(rows[:n]):
            if (i//5)%3!=fold:continue
            f=load(row)
            z=model.decision_function(f.select(engine.feature_columns(f)).to_numpy().astype('f'))
            index,x=candidates(row,f,z,False)
            meta.append((i, (x,truth(row,f)[index])))
        print('Cross-fit fold',fold,flush=True)
    # The wider model was fitted in simulation order. Preserve fold order for prior runs.
    if wide:
        meta.sort(key=lambda part: part[0])
    meta=[part for _,part in meta]
    models=[fit(meta)]
    if ensemble:
        # Average raw margins. Random feature subsets decorrelate the second-stage trees.
        from sklearn.ensemble import HistGradientBoostingClassifier
        xx,yy=map(np.concatenate,zip(*meta))
        for seed,leaves,rate,penalty,features in (
            (17,12,.065,4,.50),(43,24,.055,6,.35),(89,16,.07,3,.65)):
            models.append(HistGradientBoostingClassifier(
                max_iter=190,max_leaf_nodes=leaves,learning_rate=rate,
                l2_regularization=penalty,max_features=features,
                early_stopping=False,random_state=seed).fit(xx,yy))
        del xx,yy
    del meta
    base=fit(train)
    for row in target:
        f=load(row,public,test_root=test_root)
        z=base.decision_function(f.select(engine.feature_columns(f)).to_numpy().astype('f'))
        index,x=candidates(row,f,z,public)
        r=z.copy()-100
        r[index]=np.mean([m.decision_function(x) for m in models],axis=0)
        if public:
            results.append(f.select(pl.lit(row['file_id']).alias('file_id'),'order_id').with_columns(score=r))
        else:
            y=truth(row,f)
            results.append([average_precision_score(y,s) for s in [z,r,.5*(z+r)]])
    if public:
        name='wide' if wide else 'ensemble' if ensemble else 'campaign' if campaign else 'support'
        if augment is not None:
            name+='-graph'
        suffix='-private' if test_root != TEST else ''
        pl.concat(results).write_parquet(OUT/f'{name}{suffix}.parquet')
    else:
        print('Base, graph propagation, blend',np.round(results,3),np.mean(results,axis=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description="Fit and score offline. No uploads.")
    split=parser.add_mutually_exclusive_group()
    split.add_argument('--public',action='store_true')
    split.add_argument('--private',action='store_true')
    parser.add_argument('--campaign',action='store_true')
    parser.add_argument('--ensemble',action='store_true')
    parser.add_argument('--wide',action='store_true',help="Ensemble with expanded candidate selection")
    parser.add_argument('--graph',action='store_true',help="Expanded ensemble with burst and execution features")
    args=parser.parse_args()
    augment=None
    if args.graph:
        from refine_graph import extra as augment
    wide=args.wide or args.graph
    ensemble=args.ensemble or wide
    with threadpool_limits(2):
        main(args.public or args.private, args.campaign or ensemble, ensemble,
             wide=wide, test_root=TRAIN.with_name('private_test') if args.private else TEST,
             augment=augment)
