"""Pack sealed per-example feature bytes. No labels or model imports needed."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import json,sys
proto=Path("protocol.json").read_bytes()
counts=json.loads(proto)["counts"]
for split in sys.argv[1:]:
    want=counts[split]
    items={}
    for i in range(3):
        file=Path(f"part{i:02}.jsonl")
        meta=json.loads(file.with_suffix(".json").read_bytes())
        assert meta["identity"]["protocol"]==sha256(proto).hexdigest()
        for j,line in enumerate(file.read_bytes().splitlines(keepends=True)):
            if not line.endswith(b"\n"): break
            row=json.loads(line)
            if row["split"]!=split: continue
            assert row["file"]==f"{j:05}.npy"
            key=f"hidden{i:02}/"+row["file"]
            assert key not in items
            items[key]=row["feature_sha256"]
    assert len(items)==want,(split,len(items),want)
    name=Path(split+".zip")
    with ZipFile(name.with_suffix(".zip.tmp"),"w",compression=ZIP_DEFLATED,compresslevel=1) as archive:
        for key,h in items.items():
            data=Path(key).read_bytes()
            assert sha256(data).hexdigest()==h
            archive.writestr(key,data)
    name.with_suffix(".zip.tmp").replace(name)
    print(name,len(items),name.stat().st_size,sha256(name.read_bytes()).hexdigest(),flush=True)
