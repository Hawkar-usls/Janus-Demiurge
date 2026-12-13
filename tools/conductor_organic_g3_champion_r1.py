"""One owner-authorized G3 continuation of exact G2; no promotion.
Original R12 trainer remains unchanged, including all retention checks.
Champion benchmark uses exposed historical development data only.
"""
import json,os,subprocess,sys
from pathlib import Path

from tools import conductor_candidate_continuity_r12 as c
from tools import demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal,verified

PROTOCOL="https://github.com/Hawkar-usls/janus-meta-registry/blob/4a16a5b4c18ee84b62206e16cf5fae898e5d3500/data/JANUS-ORGANIC-G3-CHAMPION-BENCHMARK-R1-PROTOCOL-2026-12-13.json"
POP="c315d70804548b8c3e5dbb07d678fdf7eb52407b1c39cfbcaba8d3e6dbf0422b"
R3="6b8d02589f51b23901722a67de899619734f3bea15eeeae14073435300b53644"
G2="cd15094f2f0866a967a7ce1acec0c537a76d76f642edf988d13a41dbb8eadf36"
CHAMPION="2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
BASE_BLOB="3e7cdcd1d0c5b11053318e889e977bfc9285b9b9"
ROOT=c.ROOT/POP/R3
OUT=Path("demiurge/conductor/state/ORGANIC_G3_CHAMPION_R1")/G2
WORK=Path("runtime/organic-g3-benchmark-r1")

def need(ok,msg):
    if not ok:raise ValueError(msg)

def read(path):
    v=json.loads(path.read_bytes())
    need(verified(v) and v["authority"] is False,"SEAL")
    return v

def write(path,v):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:
        json.dump(seal(v),f,sort_keys=True,allow_nan=False);f.write("\n")

# Narrow recovery from the already-running pre-fix wrapper, only if its
# exact sealed error proves failure at the second configure() before R12
# creates its work directory, builds a training plan, or executes a step.
LEGACY_RUN="49111581532"

def reservation_target():
    first=OUT/"reservation.json"
    if not first.exists():
        return first if not list(OUT.glob("failure-*.json")) else None
    prior=read(first)
    need(prior["g2"]==G2 and prior["protocol"]==PROTOCOL,"RESERVATION_BIND")
    retry=OUT/"pretraining-configure-recovery-reservation.json"
    fail=OUT/("failure-"+LEGACY_RUN+".json")
    if retry.exists() or (ROOT/"3").exists() or (OUT/"result.json").exists() or not fail.is_file():
        return None
    x=read(fail)
    if (prior["run"]==LEGACY_RUN and prior["champion"]==CHAMPION and prior["max_updates"]==24
        and x["run"]==LEGACY_RUN and x["g2"]==G2 and x["protocol"]==PROTOCOL
        and x["champion"]==CHAMPION and x["status"]=="HOLD_FAILURE"
        and x["gradient_updates"] is None and x["error_class"]=="RuntimeError"
        and "cannot set number of interop threads" in x["error"]
        and "champion_losses" in x and "g2_comparison" in x
        and len(list(OUT.glob("failure-*.json")))==1):
        return retry
    return None

def ready():
    h=pop.head()
    f=ROOT/"2/result.json"
    if h is None or h["sha256"]!=POP or not f.is_file() or (ROOT/"3").exists():
        return False
    if pop.c.filehash(p.PARENT)!=CHAMPION or reservation_target() is None:return False
    v=read(f)
    return v["sha256"]==G2 and all(a["research_continuation_eligible"] is True for a in v["agents"].values())

def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF")=="refs/heads/main"
         and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    reservation=reservation_target()
    if reservation is None:
        print("G3_CHAMPION_R1 existing reservation; no repeat")
        return
    h=pop.head()
    need(h is not None and h["sha256"]==POP,"POPULATION_BIND")
    _,r3,_=c.source(h)
    need(r3["sha256"]==R3,"R3_BIND")
    g2=read(ROOT/"2/result.json");plan=read(ROOT/"2/plan.json")
    need(g2["sha256"]==G2 and g2["plan"]==plan["sha256"] and g2["generation"]==2
         and g2["run"]!=os.environ["GITHUB_RUN_ID"] and not (ROOT/"3").exists()
         and set(g2["agents"])==set(p.AGENTS)
         and all(v["optimizer_steps"]==72 and v["research_continuation_eligible"] is True
                 and v["exact_adamw_restore"] is True and v["exact_rng_restore"] is True
                 for v in g2["agents"].values()),"G2_BIND")
    need(subprocess.check_output(["git","hash-object","tools/conductor_candidate_continuity_r12.py"],text=True).strip()==BASE_BLOB,"BASE_CODE")
    need(pop.c.filehash(p.PARENT)==CHAMPION,"CHAMPION_CHANGED")
    run=os.environ["GITHUB_RUN_ID"]
    report={"schema":"janus.organic.g3.champion.r1.result","protocol":PROTOCOL,"run":run,
            "g2":G2,"champion":CHAMPION,"authority":False,"gs_delta":0,
            "production_promotion":False,"independent_exam":False,"gradient_updates":None}
    try:
        pop.c.configure()
        WORK.mkdir(parents=True,exist_ok=False);p.OUT=WORK
        datasets={a:p.build(a) for a in p.AGENTS}
        need(all(datasets[a][1]==plan["corpora"][a] for a in p.AGENTS),"CORPUS_BIND")
        anchor=n.tokens(n.DEFAULT_ANCHOR)
        champion,_=n.load_checkpoint(p.PARENT,expected_sha256=CHAMPION)
        losses=r.evaluate(champion.eval(),datasets,anchor)
        report["champion_losses"]=losses
        report["g2_comparison"]={a:{"losses":v["after"],
              "relative_to_champion":{k:v["after"][k]/losses[k]-1 for k in losses}}
              for a,v in g2["agents"].items()}
        need(pop.c.filehash(p.PARENT)==CHAMPION,"CHAMPION_MUTATION")
        # Reserve exactly one attempt for this lineage; all original R12 checks remain.
        write(reservation,{"schema":"janus.organic.g3.champion.r1.reservation",
             "protocol":PROTOCOL,"g2":G2,"run":run,"champion":CHAMPION,
             "base_blob":BASE_BLOB,"authority":False,"max_updates":24,
             "recovery_of":read(OUT/("failure-"+LEGACY_RUN+".json"))["sha256"] if reservation.name!="reservation.json" else None})
        need(c.MAX_GENERATIONS==2 and c.STEPS==12,"BASE_BUDGET")
        # PyTorch interop thread count can be configured only once per process.
        # R12 configures its own runtime; keep the benchmark and trainer in separate processes.
        subprocess.run([sys.executable, '-c',
            'from tools import conductor_candidate_continuity_r12 as c; c.MAX_GENERATIONS=3; c.main()'], check=True)
        g3=read(ROOT/"3/result.json")
        need(g3["previous"]==G2 and g3["generation"]==3 and g3["run"]==run
             and g3["gradient_updates"]==24
             and all(v["inherited_steps"]==72 and v["optimizer_steps"]==84
                     and v["parent_tensor"]==g2["agents"][a]["tensor"]
                     for a,v in g3["agents"].items()),"G3_BIND")
        need(pop.c.filehash(p.PARENT)==CHAMPION,"CHAMPION_MUTATION")
        report.update(g3=g3["sha256"],gradient_updates=g3["gradient_updates"],
             agents={a:{"losses":v["after"],"relative_to_champion":{k:v["after"][k]/losses[k]-1 for k in losses},
                        "relative_to_g2":{k:v["after"][k]/g2["agents"][a]["after"][k]-1 for k in losses},
                        "optimizer_steps":v["optimizer_steps"],"eligible":v["research_continuation_eligible"]}
                     for a,v in g3["agents"].items()},
             status="G3_TRAINING_ATTESTED__INDEPENDENT_SKILL_HOLD")
        write(OUT/"result.json",report)
        print("G3_CHAMPION_R1",report["status"],report["agents"],flush=True)
    except Exception as exc:
        report.update(status="HOLD_FAILURE",error_class=type(exc).__name__,error=str(exc)[:200])
        write(OUT/("failure-"+run+".json"),report)
        raise

if __name__=="__main__":main()
