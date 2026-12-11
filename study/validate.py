"""Independent saved-weight NumPy integration and all-case metric check."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1];folder=ROOT/'results'
threadpool_limits(limits=1);torch.set_num_threads(1)

def close(a,b,atol=1e-6):assert np.allclose(a,b,atol=atol,rtol=1e-6),(np.max(abs(np.asarray(a)-np.asarray(b))),atol)
def rotate(array):return array.reshape(-1,8,8).transpose(0,2,1)[:,:,::-1].reshape(-1,64).copy()
def main():
    manifest=json.loads((folder/'terminal-manifest.json').read_text());assert manifest['state']=='terminal'
    for name,digest in manifest['files'].items():assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest,name
    source_manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text());raw=[]
    for name,n in [('optdigits.tra',3823),('optdigits.tes',1797)]:
        body=(ROOT/'sources'/name).read_bytes();assert hashlib.sha256(body).hexdigest()==source_manifest['data'][name]['sha256'];a=np.array([[int(x) for x in line.split(b',')] for line in body.splitlines()]);assert a.shape==(n,65);raw.append(a)
    inputs=np.load(folder/'inputs.npz');truth=raw[1][:,64];target=raw[1][:,:64]/16.;start=rotate(target)
    close(inputs['target'],target,atol=0);close(inputs['source'],start,atol=0);assert np.array_equal(inputs['labels'],truth)
    expected_trace=sorted(range(1797),key=lambda i:hashlib.sha256(f'digit-flow-trace-v1:{i}'.encode()).digest())[:64];assert inputs['trace_rows'].tolist()==expected_trace
    coef,intercept,classes=inputs['classifier_coef'],inputs['classifier_intercept'],inputs['classifier_classes']
    predict=lambda x:classes[np.argmax(x@coef.T+intercept,axis=1)]
    baseline=json.loads((folder/'baselines.json').read_text());assert np.array_equal(predict(start),baseline['source_predictions']) and np.array_equal(predict(target),baseline['inverse_predictions'])
    metrics=json.loads((folder/'metrics.json').read_text());assert len(metrics)==96;lookup={(r['arm'],r['seed'],r['nfe']):r for r in metrics};assert len(lookup)==96
    logs=json.loads((folder/'training.json').read_text());assert len(logs)==12
    for seed in range(4):
        rows={r['arm']:r for r in logs if r['seed']==seed};assert len(rows)==3
        for key in ['source_stream_sha256','time_stream_sha256']:assert len({r[key] for r in rows.values()})==1
        assert rows['independent']['initial_state_sha256']==rows['same_class']['initial_state_sha256']
        assert rows['same_class']['pair_stream_sha256']==rows['conditioned']['pair_stream_sha256']
    conditions=0;integrations=0;worst=0.
    for seed in range(4):
        for arm in ['independent','same_class','conditioned']:
            state=torch.load(folder/'models'/f'{arm}-{seed}.pt',map_location='cpu',weights_only=True)
            digest=hashlib.sha256(b''.join(k.encode()+v.numpy().tobytes() for k,v in sorted(state.items()))).hexdigest();assert digest==next(r['final_state_sha256'] for r in logs if r['arm']==arm and r['seed']==seed)
            layers=[(state[f'mlp.layers.{i}.weight'].numpy().astype(np.float64),state[f'mlp.layers.{i}.bias'].numpy().astype(np.float64)) for i in [0,2,4]]
            labels=np.eye(10)[truth]
            def velocity(x,t):
                parts=[x,np.full((len(x),1),t)]
                if arm=='conditioned':parts.append(labels)
                z=np.concatenate(parts,axis=1)
                for i,(weight,bias) in enumerate(layers):
                    z=z@weight.T+bias
                    if i<2:z=np.maximum(z,0)
                return z
            def solve(steps,heun=False,record=False):
                x=start.copy();energy=np.zeros(len(x));trace=[x[expected_trace].copy()] if record else []
                for i in range(steps):
                    v=velocity(x,i/steps)
                    if heun:v=(v+velocity(x+v/steps,(i+1)/steps))/2
                    energy+=(v*v).mean(axis=1)/steps;x=x+v/steps
                    if record:trace.append(x[expected_trace].copy())
                return x,energy-((x-start)**2).mean(axis=1),np.array(trace)
            outputs=np.load(folder/'outputs'/f'{arm}-{seed}.npz')
            for steps in [128,256]:
                result,_,_=solve(steps,heun=True);close(result,outputs[f'reference_heun{steps}'],atol=1e-3);integrations+=1
            gap=float(np.sqrt(np.mean((outputs['reference_heun128']-outputs['reference_heun256'])**2)))
            for steps in [1,2,4,8,16,32,64,128]:
                endpoint,variation,trace=solve(steps,record=steps==128);saved=outputs[f'euler{steps}'];error=float(np.max(abs(endpoint-saved)));worst=max(worst,error);close(endpoint,saved,atol=1e-3)
                row=lookup[arm,seed,steps];pred=predict(saved);assert np.array_equal(pred,row['predictions']);close(np.mean(pred==truth),row['accuracy']);close(np.mean((saved-target)**2),row['pixel_mse_to_original']);close(np.mean((saved-start)**2),row['mean_displacement_squared']);close(np.sqrt(np.mean((saved-outputs['reference_heun256'])**2)),row['rms_to_heun256']);close(gap,row['reference_rms_gap']);close(np.mean(variation),row['mean_discrete_velocity_variation'],atol=1e-4)
                if steps==128:close(trace,outputs['trace128'],atol=1e-3)
                integrations+=1;conditions+=1
            print('Validated model',arm,seed,flush=True)
    report={'state':'pass','models':12,'conditions':conditions,'test_images_per_condition':1797,'independent_numpy_integrations':integrations,'worst_euler_absolute_pixel_error':worst,'prediction_and_metric_checks_all_cases':True,'model_hashes_and_aligned_training_streams':True,'trace_rows_checked':64,'oracle_scope':'Independent float64 NumPy forward/Euler/Heun replay of all heldout cases, not retraining or exact ODE proof','weights_only_load':True}
    (folder/'validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
