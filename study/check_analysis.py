import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];folder=ROOT/'results'
a=json.loads((folder/'analysis.json').read_text());m=json.loads((folder/'metrics.json').read_text());y=np.load(folder/'inputs.npz')['labels'];correct={}
for arm in ['independent','same_class','conditioned']:
    correct[arm]=np.vstack([np.equal(next(r['predictions'] for r in m if r['arm']==arm and r['seed']==s and r['nfe']==16),y) for s in range(4)])
    assert np.isclose(correct[arm].mean(),a['accuracy_at_primary'][arm])
delta=np.subtract(correct['same_class'].astype(int),correct['independent'].astype(int));assert np.allclose(delta.mean(axis=1),a['seed_accuracy_difference']);assert np.allclose(delta.mean(axis=0),a['primary_per_image_difference']);assert np.isclose(delta.mean(),a['primary_mean_accuracy_difference'])
rng=np.random.default_rng(883);means=[]
for _ in range(2000):
    total=0
    for label in range(10):
        ids=np.flatnonzero(y==label);sample=ids[rng.integers(len(ids),size=len(ids))];total+=delta[:,sample].sum()
    means.append(total/(1797*4))
assert np.allclose(np.quantile(means,[.025,.975]),a['test_identity_stratified_bootstrap_95_interval'])
print('All primary counts, paired seed/image differences and 2000 stratified bootstrap replicates match independent reconstruction.')
