import json
import socket
import time
import urllib.request
repo='Qwen/Qwen3.5-4B';rev='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
for host in ['https://huggingface.co','https://hf-mirror.com','https://modelscope.cn/models']:
    started=time.perf_counter()
    try:
        version='master' if 'modelscope' in host else rev
        req=urllib.request.Request(f'{host}/{repo}/resolve/{version}/model.safetensors-00001-of-00002.safetensors?transport_probe=2',headers={'Range':'bytes=0-2097151'})
        with urllib.request.urlopen(req,timeout=20) as response:
            data=response.read(2097153)
            print(json.dumps(dict(host=host,status=response.status,content_range=response.headers.get('Content-Range'),received=len(data),seconds=time.perf_counter()-started)),flush=True)
    except Exception as e:print(json.dumps(dict(host=host,error=f'{type(e).__name__}: {e}',seconds=time.perf_counter()-started)),flush=True)
