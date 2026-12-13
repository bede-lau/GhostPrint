"""Train on local released sessions using ZCode's graph features and negative sampling."""
from pathlib import Path
import hashlib
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import zai_features as engine

OUT = Path("data/cohort")
CACHE = OUT / hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest()[:10]
TRAIN = Path("data/train")
TEST = Path("data/public_test")


def load(row, public=False, *, test_root=TEST):
    key = row['file_id']
    target = CACHE / (key + ".parquet")
    if not target.exists():
        path = test_root/'features'/(key+'.parquet') if public else engine.resolve_train_tape(key)
        t = pl.read_parquet(path,columns=engine.TAPE_COLS)
        f = engine.extract_session_features(t,row['tick_size'],row['lot_size'])
        assert f['order_id'].equals(t.filter(pl.col('msg_type')=='PLACE')['order_id'].unique(maintain_order=True))
        f.write_parquet(target)
    return pl.read_parquet(target)


def fit(train):
    x,y = map(np.concatenate,zip(*train))
    return HistGradientBoostingClassifier(max_iter=160,learning_rate=.08,max_leaf_nodes=16,
            l2_regularization=2,early_stopping=False,random_state=42).fit(x,y)


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    labels = pl.read_parquet(TRAIN/'labels.parquet').partition_by('file_id',as_dict=True)
    rng=np.random.default_rng(1404)
    groups=pl.read_parquet(TRAIN/'files.parquet').sort('file_id').partition_by('symbol')
    train,hold=[],[]
    for n in range(16):
        for group in groups:
            row=group.row(n,named=True)
            f=load(row)
            columns=engine.feature_columns(f)
            x=f.select(columns).to_numpy().astype('f')
            y=f.select('order_id').join(labels[row['file_id'],],on='order_id',validate='1:1',maintain_order='left')['label'].to_numpy()
            assert len(y)==len(f) and np.isfinite(y).all()
            if n in (6,7):
                hold.append((x,y))
            take=(y==1)|(rng.random(len(y))<.035)
            train.append((x[take],y[take]))
        print("Training files extracted",len(train),flush=True)
        if n==7:
            model=fit(train[:30])
            ap=[average_precision_score(y,model.decision_function(x)) for x,y in hold]
            print("Validation AP",np.round(ap,4),np.mean(ap),flush=True)
            hold.clear()
    model=fit(train)
    result=[]
    for row in pl.read_parquet(TEST/'files.parquet').sort('file_id').iter_rows(named=True):
        f=load(row,True)
        pred=model.decision_function(f.select(columns).to_numpy().astype('f'))
        result.append(f.select(pl.lit(row['file_id']).alias('file_id'),'order_id').with_columns(score=pred))
    pl.concat(result).write_parquet(OUT/"joint.parquet")


if __name__=="__main__":
    with threadpool_limits(2):
        main()
