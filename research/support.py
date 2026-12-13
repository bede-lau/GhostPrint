"""Cross-fit the graph ranker by simulation and learn how much to trust nearby alerts."""
import sys
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from joint_fit import TRAIN, TEST, CACHE, OUT, engine, fit, load

C = pl.col


def support(row, f, score, public):
    path = TEST/'features'/(row['file_id']+'.parquet') if public else engine.resolve_train_tape(row['file_id'])
    t = pl.read_parquet(path,columns=['timestamp','order_id','msg_type','side','price','size'])
    ns=t['timestamp'].cast(pl.Int64).to_numpy()
    t=t.with_columns(time=(ns-ns[0])*1e-6).with_row_index('i')
    orders=t.group_by('order_id').agg(
        C('i').first(), C('i').last().alias('j'), C('time').first().alias('a'),
        C('time').last().alias('b'), C('side').first(), C('price').first(), C('size').first())
    frame=f.select('order_id','n_place').join(orders,on='order_id',maintain_order='left')
    a,b,i,j,s,p,q,m=[frame[k].to_numpy().astype(float) for k in ('a','b','i','j','side','price','size','n_place')]
    p=np.rint(p/row['tick_size'])
    index=np.argpartition(-score,len(f)//30)[:len(f)//30]
    # Use the strongest 3.3% as candidates, with the full tape as context.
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
    x=f[index].select(engine.feature_columns(f)).to_numpy().astype('f')
    return index,np.column_stack([*scores,x]).astype('f')


def main(public):
    CACHE.mkdir(parents=True,exist_ok=True)
    labels=pl.read_parquet(TRAIN/'labels.parquet').partition_by('file_id',as_dict=True)
    groups=pl.read_parquet(TRAIN/'files.parquet').sort('file_id').partition_by('symbol')
    rows=[g.row(i,named=True) for i in range(16) for g in groups]
    n=80 if public else 60
    target=list(pl.read_parquet(TEST/'files.parquet').iter_rows(named=True)) if public else rows[n:]
    train,meta,results=[],[],[]
    rng=np.random.default_rng(1404)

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
            index,x=support(row,f,z,False)
            meta.append((x,truth(row,f)[index]))
        print('Cross-fit fold',fold,flush=True)
    second=fit(meta)
    base=fit(train)
    for row in target:
        f=load(row,public)
        z=base.decision_function(f.select(engine.feature_columns(f)).to_numpy().astype('f'))
        index,x=support(row,f,z,public)
        r=z.copy()-100
        r[index]=second.decision_function(x)
        if public:
            results.append(f.select(pl.lit(row['file_id']).alias('file_id'),'order_id').with_columns(score=r))
        else:
            y=truth(row,f)
            results.append([average_precision_score(y,s) for s in [z,r,.5*(z+r)]])
    if public:
        pl.concat(results).write_parquet(OUT/'support.parquet')
    else:
        print('Base, graph propagation, blend',np.round(results,3),np.mean(results,axis=0))


if __name__=='__main__':
    with threadpool_limits(2):
        main('--public' in sys.argv)
