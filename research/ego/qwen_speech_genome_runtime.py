"""R1.4K standalone subword speech shadow. No Qwen or GGUF access at inference."""
import argparse,json,pathlib
import torch
from tokenizers import Tokenizer
import evolution as e
from qwen_speech_genome import Lexicon,SubwordSpeech,PARENTS

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bundle",type=pathlib.Path,required=True)
    p.add_argument("--candidate",required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--prompt",required=True)
    a=p.parse_args()
    if pathlib.Path(a.candidate).name!=a.candidate or not a.candidate.endswith(".pt"):raise ValueError("candidate name")
    torch.set_num_threads(2)
    f=a.bundle/a.candidate
    if e.sha(f)!=a.sha256:raise ValueError("candidate digest")
    obj=torch.load(f,map_location="cpu",weights_only=True)
    if obj["base"]!=e.WEIGHTS or obj["parent"] not in PARENTS.values() or obj["production_admission"] is not False:raise ValueError("lineage")
    tk=a.bundle/"tokenizer.json";lx=a.bundle/"lexicon.json"
    if e.sha(tk)!=obj["tokenizer_sha256"] or e.sha(lx)!=obj["lexicon_sha256"]:raise ValueError("lexical digest")
    lex=Lexicon(Tokenizer.from_file(str(tk)),json.loads(lx.read_text(encoding="utf-8")))
    model=SubwordSpeech(lex)
    model.load_state_dict(obj["state"],strict=True)
    text,ids,valid=model.answer(a.prompt.strip()+"\nJANUS:")
    print(json.dumps({"raw":text,"token_ids":ids,"utf8_valid":valid,"eos":bool(ids and ids[-1]==lex.eos),
      "sha256":a.sha256,"runtime_donor_required":False,"production_admission":False,"scope":"text-only research candidate"},ensure_ascii=True))
if __name__=="__main__":main()
