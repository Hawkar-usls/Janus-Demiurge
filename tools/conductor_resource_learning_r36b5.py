"""Causal resource reuse probe in the existing Conductor observation path.
One fixed historical delivered result, matched real CPU task; no model admission.
"""
import hashlib,json,time
from pathlib import Path
from tools.beacon_external_receiver import check,seal
from tools.conductor_resource_routing_r36b4 import source,SOURCES,need
from tools.conductor_organism_observation import gh_read

TASK="key-r36b5-prime-summary-reuse-v1"
def baseline():
    primes=[];ops=0
    for n in range(2,4097):
        d=2
        while d*d<=n:
            ops+=1
            if n%d==0:break
            d+=1
        else:primes.append(n)
    return {"prime_count":len(primes),"prime_sum":sum(primes),"prime_sha256":hashlib.sha256(",".join(map(str,primes)).encode()).hexdigest()},ops
def summary(payload):
    count=payload["prime_count"];total=payload["prime_sum"]
    need(type(count) is int and type(total) is int and count>0 and total>0,"PAYLOAD")
    return {"count":count,"sum":total,"mean_rational":[total,count],"source_prime_digest":payload["prime_sha256"]}
def evaluate(feedback,read=gh_read):
    check(feedback)
    report={"schema":"janus.key.r36b5.causal_probe.v1","task":TASK,"resource_id":None,"observation_id":None,"status":"HOLD_NO_BOUND_DELIVERY","paired_observations":0,"training_rows":0,"tachyon_status":"HOLD_NO_INDEPENDENT_UTILITY_ADMISSION","production":False,"paid_budget":0,"provider_calls":0,"authority_delta":0,"gs_delta":0}
    try:
        need(feedback["status"]=="VERIFIED_HISTORICAL_RESOURCE_FEEDBACK","FEEDBACK")
        r=next(x for x in feedback["events"] if x["delivery"]=="VERIFIED_HISTORICAL_ACK")
        need(r["receiver"]==SOURCES[2][0],"RECIPIENT")
        # End-to-end costs recorded separately. Never use a self-asserted payload.
        start=time.perf_counter_ns();cpu=time.process_time_ns()
        payload=source(read,SOURCES[0]);ack=source(read,SOURCES[2])
        need(payload["sha256"]==r["event_id"] and ack["sha256"]==r["ack"] and ack["source_result_sha256"]==payload["sha256"] and ack["result"]==payload["payload"],"BOUND_ACK")
        acquisition_cpu=time.process_time_ns()-cpu;acquisition_wall=time.perf_counter_ns()-start
        # Both arms produce the same downstream summary. Repeated timings are
        # measurement replicates of one task, never independent training rows.
        cold=[];warm=[];ops=0
        for i in range(8):
            for arm in (("cold","warm") if i%2==0 else ("warm","cold")):
                t=time.process_time_ns()
                if arm=="cold":
                    computed,ops=baseline();out=summary(computed);cold.append(time.process_time_ns()-t)
                else:
                    out2=summary(ack["result"]);warm.append(time.process_time_ns()-t)
            need(out==out2 and computed==ack["result"],"COUNTERFACTUAL_MISMATCH")
        from statistics import median
        identity=seal({"task":TASK,"resource_id":r["event_id"],"receiver_ack":r["ack"]})["sha256"]
        report.update(resource_id=r["event_id"],observation_id=identity,status="MATCHED_LOCAL_REUSE_OBSERVED",paired_observations=1,downstream_output=out,receiver_ack=r["ack"],cold_divisibility_checks=ops,warm_divisibility_checks=0,cold_cpu_ns_median=median(cold),warm_cpu_ns_median=median(warm),acquisition_cpu_ns=acquisition_cpu,acquisition_wall_ns=acquisition_wall,timing_replicates=8,net_end_to_end_gain_proven=False,independent_exam=False,limitations=["One historical CPU result; one downstream engineering probe, not production consumer utility","Local reuse conditioned on verified delivery; acquisition cost is separate and no total gain is claimed","Same runner and author, not EGO/SNAP independent admission","No new data from repeated observation identity"])
    except (ValueError,KeyError,TypeError,OSError,StopIteration,AttributeError):
        report["status"]="HOLD_SOURCE_OR_PAIR_INVALID"
    return seal(report)
def main():
    import sys
    p=Path(sys.argv[1]);out=Path(sys.argv[2])
    r=evaluate(json.loads(p.read_text())["resource_routing_r36b4"])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
    print("KEY_R36B5_CAUSAL",json.dumps(r,sort_keys=True))
if __name__=="__main__":main()
