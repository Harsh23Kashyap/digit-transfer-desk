"""Registered fixed-model, class-stratified test-identity analysis."""
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];folder=ROOT/'results';out=folder/'analysis.json'
if out.exists():raise SystemExit('Refusing to overwrite first analysis')
manifest=json.loads((folder/'terminal-manifest.json').read_text());assert manifest['state']=='terminal' and manifest['models']==12 and manifest['conditions']==96
for name,digest in manifest['files'].items():assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest,name
metrics=json.loads((folder/'metrics.json').read_text());baselines=json.loads((folder/'baselines.json').read_text());inputs=np.load(folder/'inputs.npz');y=inputs['labels'];assert len(y)==1797
selected={(r['arm'],r['seed']):r for r in metrics if r['nfe']==16};assert len(selected)==12
correct={arm:np.array([np.array(selected[arm,s]['predictions'])==y for s in range(4)]) for arm in ['independent','same_class','conditioned']}
difference=correct['same_class'].astype(float)-correct['independent'];per_image=difference.mean(axis=0);rng=np.random.default_rng(883);pools=[np.flatnonzero(y==k) for k in range(10)];samples=[]
for _ in range(2000):
 ids=np.concatenate([rng.choice(pool,len(pool),replace=True) for pool in pools]);samples.append(float(per_image[ids].mean()))
result={'scope':'Actual UCI digit split, authored 90-degree source domain; fixed models, training labels add supervision','primary_nfe':16,'primary_mean_accuracy_difference':float(difference.mean()),'seed_accuracy_difference':difference.mean(axis=1).tolist(),'test_identity_stratified_bootstrap_95_interval':np.quantile(samples,[.025,.975]).tolist(),'bootstrap_limitation':'Fixed four models; does not capture training-seed or new-domain uncertainty','accuracy_at_primary':{arm:float(values.mean()) for arm,values in correct.items()},'source_accuracy':float(np.mean(np.array(baselines['source_predictions'])==y)),'inverse_accuracy':float(np.mean(np.array(baselines['inverse_predictions'])==y)),'classifier_warnings':baselines['classifier_warnings'],'conditioned_requires_true_test_label':True,'known_inverse_cheaper_than_neural_flow':True,'primary_per_image_difference':per_image.tolist()}
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='primary_per_image_difference'},indent=2))
