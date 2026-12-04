"""Run in Colab, where the executed assignment's saved data exists."""
from pathlib import Path
import hashlib, json, itertools, zipfile
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances, adjusted_rand_score, normalized_mutual_info_score, accuracy_score
from sklearn.model_selection import train_test_split
from model_core import MODEL, SCRIPTS, CLASSES, unit, script

CONFIG = 'E5_script_adjusted_KMedoids'
SEED = 42

def export(root, destination):
    root, destination = Path(root), Path(destination)
    out = root/'Results/submission_final'
    df = pd.read_csv(out/'clustered_dataset.csv', dtype={'record_id':str}, low_memory=False)
    required = {'record_id','clean_text','english_text','source_lang',CONFIG}
    assert required <= set(df), f'Missing columns: {required-set(df)}'
    assert df.record_id.is_unique and set(df[CONFIG]) == {0,1,2}
    assert df.clean_text.notna().all()
    texts = df.clean_text.astype(str).tolist()
    assert df.english_text.astype(str).tolist() == texts, 'Expected untranslated text in the final experiment.'
    scripts = df.source_lang.astype(str).to_numpy()
    assert np.array_equal(scripts, np.array([script(t) for t in texts])), 'Script tag mismatch.'
    fp = hashlib.sha256((MODEL+df[['record_id','english_text']].to_csv(index=False)).encode()).hexdigest()[:16]
    paths = [root/'Results/final_expanded'/f'e5_{fp}.npy',out/f'e5_{fp}.npy']
    cache = next((p for p in paths if p.exists()), None)
    if cache:
        print('Reusing exact-key embedding cache:',cache)
        E = np.load(cache, allow_pickle=False).astype('float32')
    else:
        print('Cache not found. Re-encoding original comments; no translation.')
        import torch
        from sentence_transformers import SentenceTransformer
        enc = SentenceTransformer(MODEL, device='cuda' if torch.cuda.is_available() else 'cpu')
        E = enc.encode(['passage: '+t for t in texts],batch_size=32,normalize_embeddings=True,show_progress_bar=True).astype('float32')
        np.save(paths[1], E)
    assert E.shape == (len(df),768) and np.isfinite(E).all()
    # Exact script adjustment and PCA recipe from the submitted notebook.
    offsets = np.zeros((4,768), dtype=np.float32)
    center = E.mean(axis=0)
    Z = E.copy()
    for i,s in enumerate(SCRIPTS):
        mask = scripts == s
        if mask.sum() >= 20:
            offsets[i] = .5*(E[mask].mean(axis=0)-center)
            Z[mask] -= offsets[i]
    pca = PCA(n_components=min(100,len(df)-1),random_state=SEED)
    X = unit(pca.fit_transform(Z))
    y = df[CONFIG].to_numpy(dtype=int)
    # Recover one actual member minimizing total Euclidean distance within each frozen cluster.
    # Original fasterpam medoid indices were not saved; this is an explicit reconstruction.
    medoid_rows=[]
    for k in range(3):
        idx=np.flatnonzero(y==k); totals=np.empty(len(idx),dtype=float)
        for start in range(0,len(idx),256):
            totals[start:start+256]=pairwise_distances(X[idx[start:start+256]],X[idx]).sum(axis=1,dtype=np.float64)
        medoid_rows.append(int(idx[np.argmin(totals)]))
    medoids=X[medoid_rows]
    reconstructed=pairwise_distances(X,medoids).argmin(axis=1)
    agreement=float(np.mean(reconstructed==y))
    plot=PCA(n_components=2,random_state=SEED)
    xy=plot.fit_transform(X)
    # Same independent annotation and split as the final notebook; do not invent labels.
    review=pd.read_csv(out/'independent_human_review.csv',dtype=str,keep_default_na=False)
    assert review.record_id.is_unique
    assert set(review.record_id)<=set(df.record_id)
    clear=review[review.human_relevance.eq('1') & review.human_sentiment.isin(CLASSES)].merge(df[['record_id',CONFIG]],on='record_id',validate='one_to_one')
    support=clear.human_sentiment.value_counts().reindex(CLASSES,fill_value=0)
    assert support.min()>=2, 'At least two independently annotated examples per sentiment required for mapping.'
    cal,test=train_test_split(clear,test_size=.5,random_state=SEED,stratify=clear.human_sentiment)
    table=pd.crosstab(cal[CONFIG],cal.human_sentiment).reindex(index=range(3),columns=CLASSES,fill_value=0)
    scores=[(sum(int(table.loc[k,p[k]]) for k in range(3)),p) for p in itertools.permutations(CLASSES)]
    best=max(s[0] for s in scores)
    choices=[p for score,p in scores if score==best]
    forced={str(k):label for k,label in enumerate(choices[0])}
    majority={str(k): (str(table.loc[k].idxmax()) if table.loc[k].max()>0 and (table.loc[k]==table.loc[k].max()).sum()==1 else 'Unresolved') for k in range(3)}
    forced_pred=test[CONFIG].astype(str).map(forced)
    # Calibration evidence and held-out accuracy for the frozen cluster labels, not proof of live prediction quality.
    meta=dict(model=MODEL,configuration=CONFIG,rows=len(df),seed=SEED,
              reconstruction_agreement=agreement,medoid_method='Minimum total distance within each frozen cluster',
              forced_mapping=forced,majority_mapping=majority,mapping_ties=len(choices),
              calibration_counts={str(k):{c:int(table.loc[k,c]) for c in CLASSES} for k in range(3)},
              reviewed_n=int(review.human_relevance.isin(['0','1']).sum()),clear_n=len(clear),test_n=len(test),
              ARI=float(adjusted_rand_score(clear.human_sentiment,clear[CONFIG])),NMI=float(normalized_mutual_info_score(clear.human_sentiment,clear[CONFIG])),
              forced_test_accuracy=float(accuracy_score(test.human_sentiment,forced_pred)),
              forced_neutral_recall=float((forced_pred[test.human_sentiment.eq('Neutral')]=='Neutral').mean()),
              majority_test_accuracy=float(accuracy_score(test.human_sentiment,test[CONFIG].astype(str).map(majority))),
              disclaimer='Candidate dataset; not all comments verified relevant. One-to-one labels are exploratory, not validated sentiment predictions.')
    destination.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination/'model.npz',script_offsets=offsets,pca_mean=pca.mean_,pca_components=pca.components_,medoids=medoids,plot_mean=plot.mean_,plot_components=plot.components_)
    # No raw comments, author identifiers, or original record IDs in deployment bundle.
    pd.DataFrame({'PC1':xy[:,0],'PC2':xy[:,1],'cluster':y,'script':scripts}).to_csv(destination/'points.csv',index=False)
    (destination/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    if (out/'internal_metrics.csv').exists():
        pd.read_csv(out/'internal_metrics.csv').to_csv(destination/'internal_metrics.csv',index=False)
    print(json.dumps(meta,indent=2)); print('Exported',destination)
    return meta

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--destination',default='data'); args=p.parse_args()
    export(args.root,args.destination)
