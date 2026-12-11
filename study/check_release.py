"""Dependency-free release check: bind every endpoint byte to retained scientific output."""
import ast,hashlib,json,struct,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];folder=ROOT/'results';site=ROOT/'website'
read=lambda p:json.loads(p.read_text());sha=lambda b:hashlib.sha256(b).hexdigest()
def npy(body):
    assert body[:6]==b'\x93NUMPY';version=body[6:8];size=2 if version==b'\x01\x00' else 4;length=int.from_bytes(body[8:8+size],'little');head=ast.literal_eval(body[8+size:8+size+length].decode());assert not head['fortran_order'];return head,body[8+size+length:]
def array(archive,name):return npy(archive.read(name+'.npy'))
manifest=read(folder/'terminal-manifest.json');assert manifest['state']=='terminal' and manifest['models']==12
for name,digest in manifest['files'].items():assert sha((folder/name).read_bytes())==digest,name
summary=read(site/'data.json');assert summary['terminal_manifest_sha256']==sha((folder/'terminal-manifest.json').read_bytes())
for key,name in [('analysis','analysis.json'),('metrics','metrics.json'),('baselines','baselines.json'),('validation','validation.json')]:assert summary[key]==read(folder/name),key
with zipfile.ZipFile(folder/'inputs.npz') as z:
    head,target=array(z,'target');lh,labels=array(z,'labels');assert head['shape']==(1797,64) and head['descr']=='<f4';assert lh['shape']==(1797,) and lh['descr']=='<i8'
    pixels=bytes(round(v*16) for (v,) in struct.iter_unpack('<f',target));classes=bytes(v for (v,) in struct.iter_unpack('<q',labels));assert (site/'digits.bin').read_bytes()==pixels+classes
assert sha((site/'digits.bin').read_bytes())==summary['digits_sha256']
for c in summary['conditions']:
    with zipfile.ZipFile(folder/'outputs'/f"{c['arm']}-{c['seed']}.npz") as z:
        expected=[]
        for budget in summary['nfe']:
            h,b=array(z,f'euler{budget}');assert h['shape']==(1797,64) and h['descr']=='<f4';expected.append(b)
    actual=(site/c['file']).read_bytes();assert actual==b''.join(expected);assert len(actual)==c['bytes'] and sha(actual)==c['sha256']
    model_body=(site/c['model_file']).read_bytes();assert sha(model_body)==c['model_sha256'];model=json.loads(model_body);assert model['source_checkpoint_sha256']==manifest['files'][f"models/{c['arm']}-{c['seed']}.pt"]
    assert model['arm']==c['arm'] and model['seed']==c['seed']
assert len(summary['conditions'])==12 and len(summary['metrics'])==96
release_path=ROOT/'RELEASE_MANIFEST.json';current={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in site.rglob('*') if p.is_file()}
current['results/browser-checks.json']=sha((folder/'browser-checks.json').read_bytes())
if '--write' in sys.argv:release_path.write_text(json.dumps({'scientific_terminal_sha256':sha((folder/'terminal-manifest.json').read_bytes()),'files':current},indent=2)+'\n')
else:assert read(release_path)=={'scientific_terminal_sha256':sha((folder/'terminal-manifest.json').read_bytes()),'files':current}
print('PASS: all1797×96endpointpixels exactly match retained NPZ; source hashes, all metrics and release assets checked.')
