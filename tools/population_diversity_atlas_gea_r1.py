"""GEA-inspired shadow selection over native CHAMPION LEAGUE receipts.
Continuous held-loss profile adaptation; no training, replacement or promotion.
"""
import json,math,os,time
from pathlib import Path
from janus_model.extensions.temporal_address import seal,verified,digest
P=Path("demiurge/conductor/state")
R1=P/"CHAMPION_LEAGUE_BIDIRECTIONAL_R1"/"f564076b04c0373b75524069a5e2b53fb47c4f3e5ec52c872ed522137d1d61e9"
R2=P/"CHAMPION_LEAGUE_ASYNC_R2"/"770dcc83066be3077bbaf1d0c469f3b95094af00d27fad63172404a8b5a68708"
DEST=P/"EXTERNAL_EVOLUTION_GEA_R1"
PROTOCOL=Path("protocol/ATLAS_GEA_POPULATION_DIVERSITY_R1.json")
AGENTS=("CHAMPION","SCOUT_GENESIS_17","SCOUT_HRAIN_02")
DOMAINS=("SCOUT_GENESIS_17","SCOUT_HRAIN_02","anchor")
ARM="SELECTIVE_DONOR"
K=2
M=2
def need(ok,msg):
    if not ok:raise ValueError(msg)
def finite(x):
    return type(x) in (float,int) and math.isfinite(x)
def checked(path):
    q=json.loads(path.read_bytes());need(verified(q) and q["authority"] is False,"SOURCE_SEAL");return q
def profile(loss):
    need(set(loss)==set(DOMAINS) and all(finite(v) and v>0 for v in loss.values()),"DOMAIN_BIND")
    z=tuple(math.exp(-loss[k]) for k in DOMAINS)
    need(all(x>0 for x in z),"PROFILE_UNDERFLOW")
    return z
def distance(a,b):
    need(len(a)==len(b)>0 and all(finite(x) and x>=0 for x in (*a,*b)),"PROFILE")
    u=math.hypot(*a);v=math.hypot(*b)
    need(u>0 and v>0,"ZERO_PROFILE")
    sim=math.fsum((x/u)*(y/v) for x,y in zip(a,b))
    return min(1.,max(0.,1.-sim))
def select(profiles,k=K,m=M):
    need(2<=len(profiles) and 1<=k<=len(profiles) and 1<=m<len(profiles),"POPULATION_SCOPE")
    records={}
    for name,z in profiles.items():
        need(len(z)==len(DOMAINS) and all(finite(x) and 0<x<=1 for x in z),"QUALITY_PROFILE")
        ds=sorted(distance(z,other) for n,other in profiles.items() if n!=name)
        novelty=math.fsum(ds[:m])/m
        quality=math.fsum(z)/len(z)
        records[name]={"profile":list(z),"performance":quality,"novelty":novelty,"score":quality*math.sqrt(novelty)}
    baseline=sorted(records,key=lambda n:(-records[n]["performance"],n))[:k]
    diversity=sorted(records,key=lambda n:(-records[n]["score"],n))[:k]
    return baseline,diversity,records
def subset_metrics(names,losses):
    need(len(names)==len(set(names))==K and all(a in losses for a in names),"SUBSET")
    z={a:profile(losses[a]) for a in names}
    best={d:min(losses[a][d] for a in names) for d in DOMAINS}
    mean=math.fsum(losses[a][d] for a in names for d in DOMAINS)/(len(names)*len(DOMAINS))
    return {"identities":names,"mean_nll":mean,
            "oracle_best_domain_nll":best,"oracle_mean_nll":math.fsum(best.values())/len(best),
            "pair_cosine_distance":distance(z[names[0]],z[names[1]])}
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF")=="refs/heads/main"
         and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    spec=json.loads(PROTOCOL.read_bytes())
    need(spec["schema"]=="janus.atlas.gea.population_diversity.r1" and spec["authority"] is False
         and tuple(spec["agents"])==AGENTS and tuple(spec["domains"])==DOMAINS and spec["arm"]==ARM,"PROTOCOL")
    r=checked(R1/"result.json");p=checked(R1/"plan.json")
    need(r["sha256"]==spec["source_result"] and p["sha256"]==r["plan"]==spec["source_plan"]
         and r["actual_updates"]==36 and r["independent_exam"] is False and r["production_promotion"] is False
         and set(r["rows"])==set(AGENTS),"R1_BIND")
    parents={};archives={};losses={}
    for a in AGENTS:
        v=r["rows"][a][ARM]
        need(v["retention"] is True and v["updates"]==4,"R1_RETENTION")
        parents[a]=v["tensor"];archives[a]=v["archive"]["sha256"];losses[a]=v["after"]
    need(len(set(parents.values()))==len(set(archives.values()))==len(AGENTS),"INDIVIDUALITY")
    start=time.process_time_ns()
    baseline,diversity,ranking=select({a:profile(losses[a]) for a in AGENTS})
    cost=max(1,time.process_time_ns()-start)
    decision=seal({"schema":"janus.atlas.gea.shadow_decision.v1","source":r["sha256"],
                   "protocol_sha256":digest(spec),"parent_tensors":parents,"parent_archives":archives,
                   "performance_only":baseline,"performance_novelty":diversity,"ranking":ranking,
                   "selector_cpu_ns":cost,"authority":False})
    DEST.mkdir(parents=True,exist_ok=True)
    run=os.environ["GITHUB_RUN_ID"]
    def write(name,data):
        with (DEST/(run+"-"+name+".json")).open("x",encoding="utf8") as f:json.dump(data,f,sort_keys=True,allow_nan=False)
    write("decision",decision)
    # Only now open next-generation outcomes. This is retrospective, not blind.
    q=checked(R2/"result.json");plan=checked(R2/"plan.json")
    need(q["sha256"]==spec["next_result"] and plan["sha256"]==q["plan"]==spec["next_plan"]
         and q["source"]==plan["source"]==r["sha256"] and plan["parents"]==parents and plan["archives"]==archives
         and plan["baseline"]==losses and q["exact_serial_parallel"] is True and q["unique_research_updates"]==12
         and q["independent_exam"] is False and q["production_promotion"] is False,"R2_LINEAGE")
    serial=q["modes"]["serial"]["workers"];parallel=q["modes"]["parallel"]["workers"]
    need(set(serial)==set(parallel)==set(AGENTS),"R2_POPULATION")
    next_loss={};next_tensors={};next_archives={}
    for a in AGENTS:
        x=serial[a];y=parallel[a]
        need(verified(x) and verified(y) and x["agent"]==y["agent"]==a and x["plan"]==y["plan"]==plan["sha256"],"WORKER_SEAL")
        v=x["rows"][ARM];u=y["rows"][ARM]
        need(v==u and v["retention"] is True and v["updates"]==2 and v["tensor"]!=parents[a],"R2_RETENTION")
        next_loss[a]=v["after"];next_tensors[a]=v["tensor"];next_archives[a]=v["archive"]["sha256"]
    need(len(set(next_tensors.values()))==len(set(next_archives.values()))==len(AGENTS),"R2_INDIVIDUALITY")
    a=subset_metrics(baseline,next_loss);b=subset_metrics(diversity,next_loss)
    report=seal({"schema":"janus.atlas.gea.shadow_result.v1","source":r["sha256"],"next":q["sha256"],
            "decision":decision["sha256"],"run":run,"all_lineages_retained":True,
            "next_tensors":next_tensors,"next_archives":next_archives,
            "before_selection":{"performance_only":subset_metrics(baseline,losses),"performance_novelty":subset_metrics(diversity,losses)},
            "next_generation":{"performance_only":a,"performance_novelty":b},
            "selection_changed":set(baseline)!=set(diversity),
            "mean_nll_improvement":a["mean_nll"]-b["mean_nll"],
            "oracle_nll_improvement":a["oracle_mean_nll"]-b["oracle_mean_nll"],
            "diversity_delta":b["pair_cosine_distance"]-a["pair_cosine_distance"],
            "selector_cpu_ns":cost,"status":"RETROSPECTIVE_SHADOW_MEASURED__PROSPECTIVE_HOLD",
            "independent_exam":False,"production_promotion":False,"authority":False,
            "gradient_updates_new":0,"gs_delta":0})
    write("result",report)
    print("ATLAS_GEA_REPLAY",json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
