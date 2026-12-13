"""Bind actual public R1 care records via original Habitat, PHYSARIUS and DemiHead V3.
Local invocation of pinned organs, not remote process attestation.
"""
import hashlib,json,os,subprocess,sys,urllib.request
from pathlib import Path

PINS={
"Hrain":("fe86fcf6773da911ed514b266eebbde6039b5277",{
"habitat-tool.js":"0959541a2c6960322a62dd7f33761ba7d375808d","demihead-bridge.js":"4f775aac12e11abbfc0bd9a60bc37c5286650218","goldprompt-handshake.js":"d11244174badf43506bff58cff472d0804e26a19","intent-handoff.js":"126ec2484e8018ce2a5b5860ec4a0b00e4e35936","hemispheric-commissure.js":"93441eb78407ec25b99e1785a7ef7baac4dcd96a"}),
"iNaiHR":("fa78924a2914b196102401ff3bf94ccaa58503d4",{
"habitat-tool.js":"da0de60e34217356efb640e0617a208011018aa6","demihead-bridge.js":"3f058c08a069238cfec73b8d4146a2761a07dfe3","goldprompt-handshake.js":"87d9fcb1cc8e3f42a53a4799fae289ff7d8b7776","intent-handoff.js":"0ff2100b932a0a95b5f6a7ae8cbbbf5181c2938d","hemispheric-commissure.js":"101671428d8ff54df942b19437b48eeb3fead4dc"}),
"Demi_Head":("166ff4c4b9ffb583cdd52d4158f07e563a10509d",{
"tools/hemisphere_bridge_intent_v3.py":"db1428d92ee97ef0e09cb77730a7c2067b84db3a","tools/hemisphere_bridge.py":"e508ed2931beb38460dadb5ae38eb52ab4022fdb","tools/goldprompt_handshake.py":"2d0a030288c6b2566add8d3a4b5d8a92867f0145","tools/goldprompt_intent_handoff.py":"3608e2ea2ad046b72e5bb5f061ce8ad3d5bac5c9"})}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
def load(root):
    for repo,(rev,files) in PINS.items():
        for path,blob in files.items():
            url="https://raw.githubusercontent.com/Hawkar-usls/"+repo+"/"+rev+"/"+path
            with urllib.request.urlopen(url,timeout=30) as response:raw=response.read(500001)
            need(0<len(raw)<=500000 and hashlib.sha1(b"blob "+str(len(raw)).encode()+bytes([0])+raw).hexdigest()==blob,"ORIGINAL_BLOB:"+repo+":"+path)
            out=root/repo/path;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(raw)
def env(repo):
    return {**os.environ,"GITHUB_SHA":PINS[repo][0],"JANUS_SOURCE_REVISION":PINS[repo][0]}
def run_json(args,body=None,environment=None):
    return json.loads(subprocess.check_output(args,input=json.dumps(body,ensure_ascii=False).encode() if body is not None else None,env=environment,timeout=45))
def bind(feed,provenance,out):
    root=(out/"original-bridge").resolve();load(root)
    task={"operation":"Compare HRAiN and iNaiHR jointly in inherited JANUS learning; preserve disagreement and source authority.","feed":feed["sha256"],"run":os.environ["GITHUB_RUN_ID"]}
    anchor={"schema":"janus.goldprompt.intent_anchor.v1","current_turn_digest":sha(task),"requested_operation":"BICAMERAL_EMPATHY_RESEARCH","primary_entities":{"AGAPE":["care"],"HRAiN":["structure"],"iNaiHR":["association"]},"must_answer_points":["compare matched learning arms","preserve provenance"],"required_answer_evidence":[["held field measurements","optimizer continuity"]],"operation_markers":["RESEARCH"],"optional_association_markers":["CANDIDATE_ONLY"],"explicit_constraints":["NO_SOURCE_MUTATION","NO_EXTERNAL_EFFECT","NO_PRODUCTION_PROMOTION"],"allow_anaphoric_continuation":False,"context_priority":["CURRENT_EXPLICIT_USER_REQUEST","IMMEDIATELY_REQUIRED_RECENT_REFERENTS","ACTIVE_PROJECT_CONSTRAINTS_REQUIRED_FOR_CORRECTNESS","OLDER_RELEVANT_CONTEXT","ASSOCIATIVE_OR_EMERGENT_CONTEXT"]}
    anchor["intent_id"]=sha(anchor)
    nodes=[];edges=[];right_nodes=[];right_edges=[]
    for path,v in sorted(provenance.items()):
        record=v["hrain_record"];ident=record["id"]
        nodes.append({"id":ident,"label":path,"origin":"SYSTEM","type":"info"})
        right_nodes.append({"id":ident,"label":path,"origin":"SYSTEM"})
    for route in feed["routes"]:
        cid=route["candidate_id"];a,b=[provenance[v["path"]]["hrain_record"]["id"] for v in route["source_records"]]
        right_nodes.append({"id":cid,"label":route["question"],"origin":"SYSTEM"})
        right_edges.extend([{"source":a,"target":cid},{"source":cid,"target":b}])
    packets={}
    for repo,slug,operation,workspace in (
      ("Hrain","hrain","STRUCTURE_CONTEXT",{"nodes":nodes,"links":edges}),
      ("iNaiHR","inaihr","BRIDGE_PACKET",{"nodes":right_nodes,"links":right_edges})):
        request={"schema":"janus.habitat."+slug+".request.v1","request_id":"care-"+os.environ["GITHUB_RUN_ID"],"operation":operation,"workspace":workspace,"intent_anchor":anchor}
        response=run_json(["node",str(root/repo/"habitat-tool.js")],request,env(repo))
        need(response["authority_delta"]==0 and response["source_mutation_allowed"] is False and response["request_id"]==request["request_id"],"HABITAT_GATE")
        packets[repo]=response["packet"]
        (root/(slug+".json")).write_text(json.dumps(response["packet"],ensure_ascii=False))
    js="""const fs=require('fs');const root=process.argv[1];const l=require(root+'/Hrain/hemispheric-commissure.js');const r=require(root+'/iNaiHR/hemispheric-commissure.js');const a=JSON.parse(fs.readFileSync(root+'/hrain.json'));const b=JSON.parse(fs.readFileSync(root+'/inaihr.json'));(async()=>{const x=await l.buildExchange(a,'CONTEXT_REQUEST',{intent:a.intent_anchor.intent_id},null,'care-request-'+a.packet_id);const ax=await r.acceptExchange(x);const y=await r.buildExchange(b,'HYPOTHESIS_CANDIDATE',{intent:b.intent_anchor.intent_id,request:x.exchange_sha256},x.exchange_sha256,'care-return-'+b.packet_id);const ay=await l.acceptExchange(y);console.log(JSON.stringify({request:x,request_accept:ax,response:y,response_accept:ay}));})().catch(e=>{console.error(e);process.exit(1)});"""
    exchange=run_json(["node","-e",js,str(root)])
    need(exchange["response"]["previous_exchange_sha256"]==exchange["request"]["exchange_sha256"] and exchange["request_accept"]["evidence_authority"] is False and exchange["response_accept"]["evidence_authority"] is False,"COMMISSURE_GATE")
    result=run_json([sys.executable,str(root/"Demi_Head/tools/hemisphere_bridge_intent_v3.py"),"--left",str(root/"hrain.json"),"--right",str(root/"inaihr.json")],environment=env("Demi_Head"))
    b=result["bicameral_result"]
    need(result["intent_chain"]["all_handoffs_same_intent"] is True and b["routing"]["disagreement_preserved"] is True and b["routing"]["external_effect_permitted"] is False and b["claim_ceiling"]["authority_delta"]==0,"DEMIHEAD_GATE")
    need(len(b["comparison"]["shared_semantic_keys"])==len(nodes) and len(b["comparison"]["right_only_semantic_keys"])==len(feed["routes"]),"DEMIHEAD_CANDIDATE_PRESERVATION")
    receipt={"schema":"janus.agape.bicameral.original_bridge.v1","status":"LOCAL_ORIGINAL_DUPLEX_BOUND","source_pins":PINS,"feed":feed["sha256"],"task":task,"packets":packets,"exchange":exchange,"demihead":result,"authority":False,"independent_remote_execution":False}
    receipt["sha256"]=sha(receipt)
    (out/"original-bridge-receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,sort_keys=True,indent=2)+"\n")
    print("ORIGINAL_BICAMERAL_DUPLEX",receipt["sha256"],flush=True)
    return receipt
