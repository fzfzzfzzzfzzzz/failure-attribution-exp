"""Re-encode saved Qwen prompts and decode completions without running a model."""
import argparse
import json
from pathlib import Path
from abcd_a_selector import frozen,rows,messages,digest,sha,encode,write


def check(out,model):
    from transformers import AutoTokenizer
    qs,seal=frozen(out)
    qs={q["qid"]:q for q in qs}
    audit=json.loads((out/"selector_audit.json").read_bytes())
    setup=json.loads((out/"selector_setup.json").read_bytes())
    assert audit["protocol_sha256"]==setup["protocol_sha256"]==seal
    hashes={name:h for h,name in (line.split() for line in (out/"model.sha256").read_text().splitlines())}
    assert setup["model_files"]==hashes
    assert all(sha(model/f)==h for f,h in hashes.items() if f.endswith(".json"))
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
    checked=0
    input_tokens=0
    output_tokens=0
    first={}
    for name,expected in audit["round_sha256"].items():
        assert sha(out/name)==expected
        for row in rows(out/name):
            q=qs[row["qid"]]
            msg=messages(q,row["order"])
            ids=tokenizer.apply_chat_template(msg,add_generation_prompt=True,enable_thinking=False,tokenize=True)
            if hasattr(ids,"input_ids"):
                ids=ids.input_ids
            assert digest(encode(ids))==row["input_ids_sha256"]
            assert len(ids)==row["prompt_tokens"]
            if row["depth"]==1:
                first[row["qid"]]=len(ids)
            decoded=tokenizer.decode(row["output_ids"],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            assert decoded.strip()==row["response"].strip()
            checked+=1
            input_tokens+=len(ids)
            output_tokens+=len(row["output_ids"])
    assert checked==audit["calls"] and input_tokens==audit["total_prompt_tokens"]
    if (out/"qwen_tokenizer_check.json").is_file():
        assert first==json.loads((out/"qwen_tokenizer_check.json").read_bytes())["prompt_tokens"]
    result=dict(protocol_sha256=seal,checked=checked,first=len(first),input_tokens=input_tokens,
                output_tokens=output_tokens,verified_first_template=True,verified_saved_ids=True)
    write(out/"tokens_audit.json",result)
    print(result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=Path("."))
    cli.add_argument("--model",type=Path,default=Path("/data/fangc/models/Qwen3-8B"))
    args=cli.parse_args()
    check(args.out,args.model)
