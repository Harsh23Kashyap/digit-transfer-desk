import hashlib,json
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];folder=ROOT/'results';site=ROOT/'website';site.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text());sha=lambda b:hashlib.sha256(b).hexdigest()
validation=read(folder/'validation.json');assert validation['state']=='pass'
terminal=read(folder/'terminal-manifest.json')
for name,digest in terminal['files'].items():assert sha((folder/name).read_bytes())==digest,name
inputs=np.load(folder/'inputs.npz');raw=(inputs['target']*16).astype(np.uint8);assert np.array_equal(raw/16,inputs['target']);pixels=raw.tobytes()+inputs['labels'].astype(np.uint8).tobytes();(site/'digits.bin').write_bytes(pixels)
conditions=[];checks=[];nfes=[1,2,4,8,16,32,64,128];parameter_count=0
for seed in range(4):
 for arm in ['independent','same_class','conditioned']:
  source=folder/'outputs'/f'{arm}-{seed}.npz';arrays=np.load(source);body=b''.join(arrays[f'euler{n}'].astype('<f4').tobytes() for n in nfes);name=f'conditions/{arm}-{seed}.bin';(site/name).write_bytes(body)
  state=torch.load(folder/'models'/f'{arm}-{seed}.pt',weights_only=True,map_location='cpu');layers=[]
  for i in [0,2,4]:
   w=state[f'mlp.layers.{i}.weight'].numpy();b=state[f'mlp.layers.{i}.bias'].numpy();layers.append({'input':w.shape[1],'output':w.shape[0],'weights':w.reshape(-1).tolist(),'bias':b.tolist()});parameter_count+=w.size+b.size
  model={'arm':arm,'seed':seed,'conditioned':arm=='conditioned','layers':layers,'source_checkpoint_sha256':sha((folder/'models'/f'{arm}-{seed}.pt').read_bytes())};model_name=f'models/{arm}-{seed}.json';model_body=(json.dumps(model,separators=(',',':'))+'\n').encode();(site/model_name).write_bytes(model_body)
  conditions.append({'arm':arm,'seed':seed,'file':name,'bytes':len(body),'sha256':sha(body),'source_outputs_sha256':sha(source.read_bytes()),'model_file':model_name,'model_sha256':sha(model_body)})
  for row in inputs['trace_rows']:
   for nfe in [1,16,128]:checks.append({'arm':arm,'seed':seed,'row':int(row),'nfe':nfe,'endpoint':arrays[f'euler{nfe}'][row].tolist()})
summary={'scope':'Actual UCI digit transfer audit; authored rotation domain; no paper benchmark reproduction','pin':read(ROOT/'SOURCE_MANIFEST.json')['pin'],'analysis':read(folder/'analysis.json'),'metrics':read(folder/'metrics.json'),'baselines':read(folder/'baselines.json'),'nfe':nfes,'rows':1797,'pixels':64,'digits_sha256':sha(pixels),'conditions':conditions,'classifier':{'coef':inputs['classifier_coef'].tolist(),'intercept':inputs['classifier_intercept'].tolist(),'classes':inputs['classifier_classes'].tolist()},'validation':validation,'terminal_manifest_sha256':sha((folder/'terminal-manifest.json').read_bytes())}
(site/'data.json').write_text(json.dumps(summary,separators=(',',':'))+'\n');(ROOT/'results/browser-checks.json').write_text(json.dumps(checks,separators=(',',':'))+'\n');print('Projected all1797cases×96conditions; exactfloat32endpoints,12models,',parameter_count,'parameters;',len(checks),'browser-inference checks')
