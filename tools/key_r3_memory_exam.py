"""Live source-consumption and retrieval exam in isolated temporary Cortex state.
Never writes operational memory, never uses provider secrets, never trains weights."""
import json,tempfile,sys
from pathlib import Path
from janus_model import memory_cortex_growth as g
def run(history):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);s=g.new_state()
        scan=g.read_key_leads(s,Path(history))
        targets=sorted(s["beetle_queue"])
        assert targets and len(targets)<=16
        read=g.consume_beetle(root,s,max_fetches=min(8,len(targets)))
        acquired=[i for i in targets if s["beetle_done"].get(i,{}).get("status")=="PRIMARY_TEXT_VERIFIED_OR_DUPLICATE"]
        result={"schema":"janus.key.r3.intake_exam.v1","scan":scan,"read":read,"targets":targets,"acquired":acquired,"questions":[],"active_memory_modified":False,"model_weights_updated":False,"independent_snap":False,"paid_provider_calls":0,"gs_delta":None}
        if acquired:
            g.publish(root,s,"ISOLATED_KEY_EXAM")
            g.write_json(root/"STATE.json",g.sealed(s))
            for ident in acquired:
                digest=s["beetle_done"][ident]["sha256"]
                rec=s["records"][digest]
                title=g.read_object(root,digest,rec["size"]).decode().splitlines()[0]
                q=" ".join(title.split()[:6])[:120]
                reply=g.query(root,q)
                hit=any(c["sha256"]==digest and c["origin"].get("primary_id")==ident for c in reply["citations"])
                result["questions"].append({"primary_id":ident,"question":q,"baseline_without_source":False,"retrieval_hit":hit,"sha256":digest,"key_origin":rec["origin"].get("key_provenance")})
        result["retrieval_correct"]=sum(q["retrieval_hit"] for q in result["questions"])
        result["retrieval_total"]=len(result["questions"])
        result["no_refetch"]=g.consume_beetle(root,s,max_fetches=8,now=0)["primary_fetches"]==0
        result["status"]="PRIMARY_SOURCE_RETRIEVAL_PASS" if len(acquired)==len(targets) and result["retrieval_correct"]==len(targets) and result["no_refetch"] else "HOLD"
        result=g.sealed(result)
        Path("key-r3-intake-exam.json").write_text(json.dumps(result,indent=2)+"\n")
        print("KEY_R3_EXAM "+json.dumps(result))
        if result["status"]!="PRIMARY_SOURCE_RETRIEVAL_PASS":raise SystemExit(2)
if __name__=="__main__":run(sys.argv[1])
