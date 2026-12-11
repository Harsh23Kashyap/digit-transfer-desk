"""Frozen actual-digit transfer study. CPU only; no test-based model selection."""
import hashlib,importlib.util,json,os,subprocess,time,warnings
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
ARMS=['independent','same_class','conditioned'];NFES=[1,2,4,8,16,32,64,128]

def sha(body):return hashlib.sha256(body).hexdigest()
def load_source(relative):
    p=ROOT/'sources/upstream/rectified_flow'/relative
    manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text());assert sha(p.read_bytes())==manifest['source_sha256'][relative]
    spec=importlib.util.spec_from_file_location(relative.replace('/','_'),p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def data():
    manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text());arrays=[]
    for name,n in [('optdigits.tra',3823),('optdigits.tes',1797)]:
        p=ROOT/'sources'/name;assert sha(p.read_bytes())==manifest['data'][name]['sha256'];a=np.loadtxt(p,delimiter=',',dtype=np.int64)
        assert a.shape==(n,65) and np.array_equal(a,a.astype(int));assert ((a[:,:64]>=0)&(a[:,:64]<=16)).all() and ((a[:,64]>=0)&(a[:,64]<10)).all()
        arrays.append(a)
    return arrays

def rotate(x):return np.rot90(x.reshape(-1,8,8),k=-1,axes=(1,2)).reshape(-1,64).copy()
def state_hash(model):return sha(b''.join(k.encode()+v.detach().numpy().tobytes() for k,v in sorted(model.state_dict().items())))

def train(arm,seed,x,y,model_module,criterion):
    torch.manual_seed(seed)
    model=(model_module.MLPVelocityConditioned(64,hidden_sizes=[128,128],label_dim=10) if arm=='conditioned' else model_module.MLPVelocity(64,hidden_sizes=[128,128]))
    initial=state_hash(model);optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    source=torch.tensor(rotate(x));target=torch.tensor(x);labels=torch.tensor(np.eye(10,dtype=np.float32)[y])
    source_rng=np.random.default_rng(1000+seed);target_rng=np.random.default_rng(2000+seed);time_rng=torch.Generator().manual_seed(3000+seed)
    pools=[np.flatnonzero(y==k) for k in range(10)];pair_hash=hashlib.sha256();source_hash=hashlib.sha256();time_hash=hashlib.sha256();losses=[]
    for step in range(4000):
        i=source_rng.integers(0,len(x),128);u=target_rng.random(128)
        if arm=='independent':j=np.floor(u*len(x)).astype(np.int64);j=np.where(j==i,(j+1)%len(x),j)
        else:
            j=np.empty(128,dtype=np.int64)
            for k,pool in enumerate(pools):
                mask=y[i]==k;ranks=np.floor(u[mask]*len(pool)).astype(np.int64);chosen=pool[ranks];j[mask]=np.where(chosen==i[mask],pool[(ranks+1)%len(pool)],chosen)
            assert np.array_equal(y[i],y[j])
        assert np.all(i!=j)
        t=torch.rand((128,1),generator=time_rng);xt=(1-t)*source[i]+t*target[j];displacement=target[j]-source[i]
        vt=model(xt,t,labels[i]) if arm=='conditioned' else model(xt,t)
        loss=criterion(vt,displacement,xt,t,torch.ones(128));assert torch.isfinite(loss)
        optimizer.zero_grad();loss.backward();optimizer.step()
        pair_hash.update(np.stack([i,j],axis=1).astype('<i8').tobytes());source_hash.update(i.astype('<i8').tobytes());time_hash.update(t.numpy().astype('<f4').tobytes())
        if step%200==0 or step==3999:losses.append({'step':step+1,'loss':float(loss.detach())})
    return model.eval(),{'arm':arm,'seed':seed,'initial_state_sha256':initial,'final_state_sha256':state_hash(model),'pair_stream_sha256':pair_hash.hexdigest(),'source_stream_sha256':source_hash.hexdigest(),'time_stream_sha256':time_hash.hexdigest(),'loss_checkpoints':losses,'steps':4000,'batch_size':128}

@torch.no_grad()
def integrate(model,start,labels,steps,heun=False,trace_indices=None):
    x=start.clone();onehot=torch.tensor(np.eye(10,dtype=np.float32)[labels]);conditioned=model.__class__.__name__=='MLPVelocityConditioned';energy=torch.zeros(len(x));trace=[]
    if trace_indices is not None:trace.append(x[trace_indices].numpy().copy())
    def velocity(z,t):
        times=torch.full((len(z),1),t);return model(z,times,onehot) if conditioned else model(z,times)
    for step in range(steps):
        v=velocity(x,step/steps)
        if heun:v=(v+velocity(x+v/steps,(step+1)/steps))/2
        energy+=(v*v).mean(dim=1)/steps
        x=x+v/steps
        if trace_indices is not None:trace.append(x[trace_indices].numpy().copy())
    assert torch.isfinite(x).all()
    variation=energy-((x-start)**2).mean(dim=1)
    return x.numpy(),variation.numpy(),np.array(trace,dtype=np.float32)

def main():
    torch.set_num_threads(1);threadpool_limits(limits=1);torch.use_deterministic_algorithms(True)
    folder=ROOT/'results';lock=folder/'execution-start.json'
    if lock.exists():raise SystemExit('Execution already started; refusing overwrite')
    lock.write_text(json.dumps({'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'started':time.time(),'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','torch_threads':1},indent=2)+'\n')
    train_data,test_data=data();x=train_data[:,:64].astype(np.float32)/16;y=train_data[:,64];test=test_data[:,:64].astype(np.float32)/16;test_y=test_data[:,64];source=rotate(test)
    assert np.array_equal(np.rot90(source.reshape(-1,8,8),k=1,axes=(1,2)).reshape(-1,64),test)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');classifier=LogisticRegression(C=1,solver='lbfgs',max_iter=2000,random_state=0).fit(x,y)
    model_module=load_source('models/toy_mlp.py');loss_module=load_source('flow_components/loss_function.py');criterion=loss_module.RectifiedFlowLossFunction('mse')
    trace_ids=sorted(range(len(test)),key=lambda i:hashlib.sha256(f'digit-flow-trace-v1:{i}'.encode()).digest())[:64]
    np.savez_compressed(folder/'inputs.npz',source=source,target=test,labels=test_y,trace_rows=np.array(trace_ids),classifier_coef=classifier.coef_,classifier_intercept=classifier.intercept_,classifier_classes=classifier.classes_)
    (folder/'models').mkdir();(folder/'outputs').mkdir();metrics=[];training=[]
    baseline={'source_predictions':classifier.predict(source).tolist(),'inverse_predictions':classifier.predict(test).tolist(),'classifier_warnings':[str(w.message) for w in caught]}
    for seed in range(4):
        for arm in ARMS:
            model,log=train(arm,seed,x,y,model_module,criterion);training.append(log);torch.save(model.state_dict(),folder/'models'/f'{arm}-{seed}.pt')
            start=torch.tensor(source);r128,_,_=integrate(model,start,test_y,128,heun=True);r256,_,_=integrate(model,start,test_y,256,heun=True)
            arrays={'reference_heun128':r128,'reference_heun256':r256}
            reference_gap=float(np.sqrt(np.mean((r128-r256)**2)))
            for nfe in NFES:
                endpoint,variation,trace=integrate(model,start,test_y,nfe,trace_indices=trace_ids if nfe==128 else None);pred=classifier.predict(endpoint)
                arrays[f'euler{nfe}']=endpoint
                if nfe==128:arrays['trace128']=trace
                metrics.append({'arm':arm,'seed':seed,'nfe':nfe,'predictions':pred.tolist(),'accuracy':float(np.mean(pred==test_y)),'pixel_mse_to_original':float(np.mean((endpoint-test)**2)),'mean_displacement_squared':float(np.mean((endpoint-source)**2)),'reference_rms_gap':reference_gap,'rms_to_heun256':float(np.sqrt(np.mean((endpoint-r256)**2))),'mean_discrete_velocity_variation':float(np.mean(variation))})
            np.savez_compressed(folder/'outputs'/f'{arm}-{seed}.npz',**arrays)
            (folder/'training.json').write_text(json.dumps(training,indent=2)+'\n')
            print('Finished frozen model',arm,seed,flush=True)
    # No model selection: all final checkpoints and heldout outcomes retained.
    (folder/'baselines.json').write_text(json.dumps(baseline,separators=(',',':'))+'\n');(folder/'metrics.json').write_text(json.dumps(metrics,separators=(',',':'))+'\n')
    files={str(p.relative_to(folder)):sha(p.read_bytes()) for p in folder.rglob('*') if p.is_file() and p.name!='terminal-manifest.json'}
    (folder/'terminal-manifest.json').write_text(json.dumps({'state':'terminal','models':12,'test_images':1797,'conditions':96,'files':files,'primary_classification_available':not baseline['classifier_warnings'],'scope':'Learned transfer of actual UCI digits; labels add supervision; no image realism or paper benchmark claim'},indent=2)+'\n')
if __name__=='__main__':main()
