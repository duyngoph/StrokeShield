"""Fetch pinned public model files to runs/weights using HTTPS and Hub LFS hashes."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1] / 'runs/weights'
MODELS = {
    'sd15': ('stable-diffusion-v1-5/stable-diffusion-v1-5','451f4fe16113bff5a5d2269ed5ad43b0592e9a14', [
        'text_encoder/model.fp16.safetensors','text_encoder/config.json','tokenizer/merges.txt','tokenizer/vocab.json','tokenizer/tokenizer_config.json','tokenizer/special_tokens_map.json','model_index.json','scheduler/scheduler_config.json','unet/config.json','unet/diffusion_pytorch_model.fp16.safetensors','vae/config.json','vae/diffusion_pytorch_model.fp16.safetensors','feature_extractor/preprocessor_config.json','safety_checker/config.json','safety_checker/model.fp16.safetensors']),
    'canny': ('lllyasviel/control_v11p_sd15_canny','115a470d547982438f70198e353a921996e2e819',['config.json','diffusion_pytorch_model.fp16.safetensors']),
    'scribble': ('lllyasviel/control_v11p_sd15_scribble','3564ec7b87dd706d5fc760d21c9e90bb160d1e9f',['config.json','diffusion_pytorch_model.fp16.safetensors']),
    'clip32': ('openai/clip-vit-base-patch32','3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268',['config.json','pytorch_model.bin','merges.txt','preprocessor_config.json','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.json'])}

def fetch(item):
    name,repo,sha,filename,record=item
    dest=ROOT/name/filename
    dest.parent.mkdir(parents=True,exist_ok=True)
    digest = record.get('lfs', {}).get('sha256')

    def verified(path):
        if not path.is_file() or path.stat().st_size != record['size']:
            return False
        if digest:
            with path.open('rb') as file:
                return hashlib.file_digest(file, 'sha256').hexdigest() == digest
        # Hub's blobId is a Git object hash for small files.
        blob = path.read_bytes()
        return hashlib.sha1(b'blob ' + str(len(blob)).encode() + b'\0' + blob).hexdigest() == record['blobId']

    if verified(dest):
        return
    tmp=dest.with_suffix(dest.suffix+'.part')
    url=f'https://huggingface.co/{repo}/resolve/{sha}/{filename}'
    subprocess.run(['curl','-fsSL','--retry','4','--retry-all-errors','--connect-timeout','20',url,'-o',str(tmp)],check=True)
    if not verified(tmp):
        raise RuntimeError(f'Incomplete or changed file {filename}')
    tmp.replace(dest)
    print(dest,flush=True)

if __name__=='__main__':
    ROOT.mkdir(parents=True, exist_ok=True)
    aesthetic_path = ROOT / 'laion_aesthetic_b32.pth'
    expected = 'c7b14cead230694acc7b9447974d3cad78003c72da032e402a303b6c2429e85f'
    if not aesthetic_path.exists() or hashlib.sha256(aesthetic_path.read_bytes()).hexdigest() != expected:
        url = ('https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/'
               '6d122adad522ab246644d9dc1c6d7a3810ee255f/sa_0_4_vit_b_32_linear.pth')
        with urllib.request.urlopen(url, timeout=60) as response:
            weights = response.read()
        if hashlib.sha256(weights).hexdigest() != expected:
            raise RuntimeError('Aesthetic checkpoint digest mismatch')
        tmp = aesthetic_path.with_suffix('.part')
        tmp.write_bytes(weights)
        tmp.replace(aesthetic_path)
    jobs=[]
    for name,(repo,sha,files) in MODELS.items():
        with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{sha}?blobs=true') as response:
            records={record['rfilename']:record for record in json.load(response)['siblings']}
        jobs.extend((name,repo,sha,path,records[path]) for path in files)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch,jobs))
