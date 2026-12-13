"""FVS R1: bounded verified shard quorum on real NIMB R2C data.
Preserve R1 full archive receipt. Race roles, not competing semantic answers.
No training, publication, credentials, or production routing authority.
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tools import conductor_nimb_swarm_peer_exchange_r1 as base
from tools import nimb_swarm_r2c_successor as swarm
from janus_model.extensions.temporal_address import seal, verified

PROTOCOL = "https://github.com/Hawkar-usls/janus-meta-registry/blob/870b368490e6cd0fe94958b61f044a44d924b982/data/JANUS-AGAPE-FIRST-VALID-SEEDER-R1-PROTOCOL-2026-12-13.json"
OUT = Path("demiurge/conductor/state/AGAPE_FIRST_VALID_SEEDER_R1")
CAP = 6

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def race(stripe, account):
    """Request three distinct authenticated roles and select first verified quorum.
    Monotonic completion time is stamped by worker after hash verification.
    All requests are drained and counted, including unused responses.
    """
    need(len(stripe) == 3 and account["attempts"] + 3 <= CAP, "REQUEST_BOUND")
    account["attempts"] += 3
    started = time.monotonic_ns()
    def fetch(role):
        h = stripe[role]
        repo = swarm.PEERS[role]
        row = {"role":role,"provider":repo,"ref":base.PINS[repo],"piece_sha256":h}
        raw = None
        try:
            b = swarm.get(repo,base.PINS[repo],str(swarm.ROOT/"chunks"/(h+".bin")),swarm.CHUNK)
            row["bytes_received"] = len(b)
            need(len(b)==swarm.CHUNK and swarm.sha(b)==h,"SHARD_HASH")
            raw = b
            row["status"] = "VERIFIED"
        except (ValueError,OSError) as exc:
            row.update(status="HOLD",error_class=type(exc).__name__)
        row["completed_ns"] = time.monotonic_ns()-started
        return row,raw
    # No claim of cancelling a running urllib request; measure total drain too.
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(fetch,i) for i in range(3)]
        results = [future.result() for future in as_completed(futures)]
    drain_ns = time.monotonic_ns()-started
    results.sort(key=lambda v:(v[0]["completed_ns"],v[0]["role"]))
    rows = [v[0] for v in results]
    good = [(row,b) for row,b in results if b is not None]
    account["received_bytes"] += sum(row.get("bytes_received",0) for row in rows)
    account["verified_bytes"] += sum(len(b) for _,b in good)
    selected = good[:2]
    report = {"events":rows,"selected_roles":[row["role"] for row,_ in selected],
              "quorum_ready_ns":selected[-1][0]["completed_ns"] if len(selected)==2 else None,
              "drain_wall_ns":drain_ns,"stripe_verified":False,
              "unused_verified_bytes":sum(len(b) for _,b in good[2:])}
    if len(selected)!=2:
        report["status"]="HOLD_QUORUM"
        return report
    data={row["role"]:b for row,b in selected}
    missing=next(i for i in range(3) if i not in data)
    recovered=swarm.xor(*data.values())
    if swarm.sha(recovered)!=stripe[missing]:
        report["status"]="HOLD_PARITY"
        return report
    data[missing]=recovered
    need(all(swarm.sha(data[i])==stripe[i] for i in range(3)),"STRIPE_INTEGRITY")
    report.update(status="VERIFIED_QUORUM",stripe_verified=True,recovered_role=missing,
                  parity_verified=True)
    return report

def main():
    need(os.environ.get("GITHUB_REPOSITORY")==swarm.SOURCE
         and os.environ.get("GITHUB_REF")=="refs/heads/main","SCOPE")
    terminal=OUT/"pilot.json"
    if terminal.exists():
        old=json.loads(terminal.read_bytes())
        need(verified(old) and old["protocol"]==PROTOCOL and old["authority"] is False,"TERMINAL_BIND")
        print("FVS_R1 existing observation",old["status"])
        return
    if not (base.OUT/"pilot.json").exists():
        print("FVS_R1 HOLD_R1_PREREQUISITE")
        return
    prior=json.loads((base.OUT/"pilot.json").read_bytes())
    base.check_terminal(prior)
    account={"attempts":0,"received_bytes":0,"verified_bytes":0}
    out={"schema":"janus.agape.fvs.r1.observation","protocol":PROTOCOL,
         "run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],
         "prior_transport":prior["sha256"],"manifest_sha256":base.MANIFEST,
         "account":account,"stripes":[],"authority":False,"gradient_updates_new":0,"gs_delta":0,
         "learning_closure":False,"actual_agent_demands":0,"payload_persisted":False,
         "scope":"First stripe per archive, not whole archive reconstruction or semantic exchange."}
    try:
        files=base.manifest()
        for recipient,owner,preferred in base.REQUESTS:
            row=race(files[owner]["stripes"][0],account)
            byrole={e["role"]:e for e in row["events"]}
            pair=preferred[:2]
            row.update(owner=owner,recipient=recipient,stripe=0,preferred_roles=list(pair),
                       preferred_pair_ready_ns=max(byrole[i]["completed_ns"] for i in pair)
                       if all(byrole[i]["status"]=="VERIFIED" for i in pair) else None)
            out["stripes"].append(row)
        out["status"]="QUORUM_PASS__LEARNING_HOLD" if all(v["stripe_verified"] for v in out["stripes"]) else "HOLD_QUORUM"
    except (ValueError,OSError,KeyError,TypeError) as exc:
        out.update(status="HOLD_TRANSPORT",error_class=type(exc).__name__,error=str(exc)[:160])
    OUT.mkdir(parents=True,exist_ok=True)
    with terminal.open("x",encoding="utf-8") as f:
        json.dump(seal(out),f,sort_keys=True,allow_nan=False);f.write("\n")
    print("FVS_R1",out["status"],account)
if __name__=="__main__":
    main()
