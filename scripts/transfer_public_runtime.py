"""Bounded LAN transport: ONLY public weights/wheels, restricted to lab158 IP."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import signal
import threading
import urllib.request
ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['serve','receive']);parser.add_argument('--port',type=int,default=18971)
    parser.add_argument('--qwen-only',action='store_true');parser.add_argument('--metadata-only',action='store_true')
    args=parser.parse_args()
    signal.alarm(3600)
    if args.mode=='serve':
        files={}
        if not args.qwen_only:
            for folder in ['.cache/cuda-wheels','.cache/linux-wheels']:
                for p in (ROOT/folder).glob('*.whl'):files[p.relative_to(ROOT).as_posix()]=p
            base=ROOT/'.cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots/1001bb4d826a52d1f399e183466143f4da7b741b'
            for p in base.glob('*.safetensors'):files[p.relative_to(ROOT).as_posix()]=p
        else:
            qwen=ROOT/'.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
            for p in qwen.iterdir():
                if p.is_file() and p.suffix in {'.safetensors','.json','.jinja','.txt','.md'} and '.chunks.' not in p.name and not (args.metadata_only and p.name.endswith('.safetensors')):
                    files[p.relative_to(ROOT).as_posix()]=p
        manifest=[dict(path=k,bytes=p.stat().st_size,sha256=sha(p)) for k,p in files.items()]
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.client_address[0]!='10.103.10.158':self.send_error(403);return
                if self.path=='/manifest':
                    data=json.dumps(manifest).encode();self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data);return
                if self.path=='/done':
                    self.send_response(200);self.end_headers();threading.Thread(target=self.server.shutdown,daemon=True).start();return
                path=files.get(self.path.removeprefix('/'))
                if path is None:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Length',str(path.stat().st_size));self.end_headers()
                with path.open('rb') as f:shutil.copyfileobj(f,self.wfile,1024*1024)
            def log_message(self,*args):pass
        with ThreadingHTTPServer(('10.103.11.151',args.port),Handler) as server:
            print('public transport ready',len(files),flush=True);server.serve_forever()
    else:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url=f'http://10.103.11.151:{args.port}'
        with opener.open(url+'/manifest',timeout=60) as r:manifest=json.load(r)
        for item in manifest:
            path=ROOT/item['path'];assert path.resolve().is_relative_to(ROOT/'.cache')
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists() and path.stat().st_size==item['bytes'] and sha(path)==item['sha256']:continue
            partial=path.with_suffix(path.suffix+'.lan.partial')
            with opener.open(url+'/'+item['path'],timeout=1200) as src,partial.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
            assert partial.stat().st_size==item['bytes'] and sha(partial)==item['sha256']
            partial.replace(path);print('LAN VERIFIED',path.name,item['bytes'],flush=True)
        (ROOT/'results/environment/lan_transport.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        opener.open(url+'/done',timeout=10).close()


if __name__=='__main__':main()
