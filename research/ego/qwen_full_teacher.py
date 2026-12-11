"""Bounded R1.4K full local IQ3 donor evidence. No remote model calls.
Official pinned llama.cpp binary, localhost-only, one slot, 3 CPU threads.
Only this process's server is stopped. No model file modification.
"""
import argparse,hashlib,json,os,pathlib,random,subprocess,time,zipfile
import requests
from qwen_neural_transplant import dataset,norm

RELEASE="b13047"
ASSET="llama-b13047-bin-win-vulkan-x64.zip"
ASSET_SHA="c9612fcf6c8ef4f7c641c3c4a1da34e0b96291f1c90bd972e61b312e74eb023d"
IQ_SIZE=15440519296
URL="https://github.com/ggml-org/llama.cpp/releases/download/"+RELEASE+"/"+ASSET

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()
def write(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(path)
def check_resources():
    # Conservative runtime memory checks; leave room for desktop.
    import ctypes
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_=[("dwLength",ctypes.c_ulong),("dwMemoryLoad",ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ("ullTotalPhys","ullAvailPhys","ullTotalPageFile","ullAvailPageFile","ullTotalVirtual","ullAvailVirtual","ullAvailExtendedVirtual")]
    m=MEMORYSTATUSEX();m.dwLength=ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):raise RuntimeError("memory probe")
    if m.ullAvailPhys<2*1024**3:raise RuntimeError("ROWAN_RAM_RESERVE")
    return int(m.ullAvailPhys)
def install(root):
    root.mkdir(exist_ok=False,parents=True)
    archive=root/ASSET
    with requests.get(URL,stream=True,timeout=(20,120)) as r:
        r.raise_for_status()
        with archive.open("xb") as f:
            for b in r.iter_content(1024*1024):f.write(b)
    if sha(archive)!=ASSET_SHA:raise RuntimeError("runtime archive hash mismatch")
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            dest=(root/info.filename).resolve()
            if not dest.is_relative_to(root.resolve()):raise RuntimeError("unsafe archive path")
        z.extractall(root)
    exe=list(root.rglob("llama-server.exe"))
    if len(exe)!=1:raise RuntimeError("server binary missing")
    print("RUNTIME_VERIFIED "+json.dumps({"release":RELEASE,"sha256":ASSET_SHA,"exe":str(exe[0])}),flush=True)
    return exe[0]

def corpus():
    # Training-only source: prior authored rows, grouped evenly. No held rows.
    train,held=dataset()
    groups={}
    for row in train:groups.setdefault((row["lang"],row["kind"]),[]).append(row)
    rng=random.Random(1408)
    selected=[]
    for k in sorted(groups):
        selected+=rng.sample(groups[k],min(8,len(groups[k])))
    return selected

def prompt(row):
    system="Answer in the user's language. Return only the concise answer, without explanation."
    q=row["prompt"].removesuffix("\nJANUS:")
    return "<|im_start|>system\n"+system+"<|im_end|>\n<|im_start|>user\n"+q+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

def session(exe,model,out,embedding,rows,port,ngl):
    name="embedding" if embedding else "generation"
    base=f"http://127.0.0.1:{port}"
    s=requests.Session();s.trust_env=False
    try:
        s.get(base+"/health",timeout=1)
    except requests.RequestException:pass
    else:raise RuntimeError("port already in use; no foreign server access")
    args=[str(exe),"-m",str(model),"--host","127.0.0.1","--port",str(port),"-c","512","-np","1","-t","3","-tb","3","-ngl",str(ngl),"-b","128","-ub","128","--cache-ram","0","--no-warmup"]
    if embedding:args+=["--embedding","--pooling","last"]
    result=[];started=time.monotonic()
    with (out/(name+".log")).open("wb") as log:
        proc=subprocess.Popen(args,cwd=exe.parent,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        try:
            for _ in range(100):
                if proc.poll() is not None:raise RuntimeError("server exited "+str(proc.returncode))
                try:
                    if s.get(base+"/health",timeout=2).status_code==200:break
                except requests.RequestException:pass
                time.sleep(2)
            else:raise RuntimeError("server startup timeout")
            print("FULL_MODEL_READY "+name+" pid="+str(proc.pid),flush=True)
            for i,row in enumerate(rows):
                if time.monotonic()-started>600:raise RuntimeError("phase wall budget")
                free=check_resources()
                if embedding:
                    resp=s.post(base+"/embeddings",json={"content":prompt(row)},timeout=120)
                    resp.raise_for_status();obj=resp.json()
                    v=obj[0]["embedding"]
                    if len(v)==1 and isinstance(v[0],list):v=v[0]
                    if not isinstance(v,list) or len(v)!=2048 or not all(isinstance(x,(float,int)) for x in v):raise RuntimeError("unexpected context shape")
                    item={**row,"embedding":v}
                else:
                    resp=s.post(base+"/completion",json={"prompt":prompt(row),"n_predict":40,"temperature":0.0,"n_probs":4,"stream":False,
                      "stop":["<|im_end|>","<|endoftext|>"]},timeout=120)
                    resp.raise_for_status();obj=resp.json()
                    raw=obj.get("content","")
                    item={**row,"raw":raw,"correct":norm(raw)==norm(row["answer"]),
                      "stopped_eos":obj.get("stopped_eos"),"tokens_predicted":obj.get("tokens_predicted"),
                      "probabilities":obj.get("completion_probabilities",[]),"timings":obj.get("timings",{})}
                result.append(item)
                write(out/(name+".json"),result)
                print("TEACHER_ROW "+json.dumps({"phase":name,"index":i,"lang":row["lang"],"kind":row["kind"],"free_ram":free,
                    **({"correct":item["correct"],"raw":item["raw"]} if not embedding else {"dimension":len(v)})},ensure_ascii=True),flush=True)
        finally:
            proc.terminate()
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
            s.close()
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--model",type=pathlib.Path,required=True)
    p.add_argument("--out",type=pathlib.Path,required=True);p.add_argument("--port",type=int,default=18741)
    p.add_argument("--gpu-layers",type=int,default=8);p.add_argument("--rows",type=int,default=24)
    a=p.parse_args()
    if a.model.stat().st_size!=IQ_SIZE or not 0<=a.gpu_layers<=8 or not 6<=a.rows<=48:raise ValueError("resource/model contract")
    if check_resources()<12*1024**3:raise RuntimeError("insufficient starting RAM")
    a.out.mkdir(parents=True,exist_ok=False)
    exe=install(a.out/"runtime")
    # Hash complete smaller donor once (read-only).
    model_sha=sha(a.model)
    rows=corpus()
    # Interleave the six language/task strata, preserving exact source prompts.
    strata={}
    for row in rows:strata.setdefault((row["lang"],row["kind"]),[]).append(row)
    rows=[v[i] for i in range(8) for k,v in sorted(strata.items()) if i<len(v)][:a.rows]
    write(a.out/"contract.json",{"release":RELEASE,"asset_sha256":ASSET_SHA,"model_sha256":model_sha,
      "rows":rows,"gpu_layers":a.gpu_layers,"threads":3,"context":512,"teacher_local":True})
    report={"version":"R1.4K","full_model_sha256":model_sha,"runtime_sha256":ASSET_SHA,
        "generation":"PENDING","embeddings":"PENDING","paid_model_calls":0,"promotion":False}
    write(a.out/"teacher-result.json",report)
    for embedding in (False,True):
        key="embeddings" if embedding else "generation"
        try:
            data=session(exe,a.model,a.out,embedding,rows,a.port,a.gpu_layers)
            report[key]={"status":"PASS","rows":len(data)}
            if not embedding:report[key]["exact_correct"]=sum(r["correct"] for r in data)
        except Exception as exc:
            report[key]={"status":"HOLD","reason":str(exc)}
            print("PHASE_HOLD "+key+" "+str(exc),flush=True)
        write(a.out/"teacher-result.json",report)
    print("TEACHER_RESULT "+json.dumps(report),flush=True)
if __name__=="__main__":main()
