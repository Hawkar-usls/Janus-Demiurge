import unittest
from datetime import datetime,timezone
from tools.beacon_sensory_feedback import initial,advance,BASE,SEED,LINES
from tools.beacon_external_receiver import seal
def iso(t):return datetime.fromtimestamp(t,timezone.utc).isoformat().replace("+00:00","Z")
def base():
    return {"receipt_chain_sha256":BASE,"checkpoint_sha256":"a"*64,"last":100000,"production":False,"dispatch_authorized":False,"timing":{k:{"learned_state":{"last_completion_epoch":99000,"ewma_gap_seconds":3600,"recent_gaps_seconds":[3600]*12}} for k in LINES}}
def row(key,t,scheduled,completion):
    lines={k:{"status":"UNKNOWN"} for k in LINES};k=LINES[0]
    lines[k]={"status":"SCHEDULE_OK","run_id":completion,"completion_basis":"JOB_COMPLETED_AT","reported_at":iso(completion)}
    return {"authority":False,"mailbox_sha256":str(completion),"observation":{"schema":"janus.beacon.external_observation.v1","source":"EXTERNAL_SILENCE_WITNESS","origin_class":"RELAY_NORMALIZED_TASK_RESULT","run_id":key,"observed_at_utc":iso(t),"scheduled_for":iso(scheduled),"source_completed_at":iso(t),"coverage":{"pages":20,"records":200,"api_status":"OK"},"lines":lines,"authority":{"command":False,"runtime":False,"science":False},"production":False},"crosscheck":{j:{"status":"UNKNOWN_NO_LABEL"} if j!=k else {"status":"CORROBORATED_COMPLETION_ONLY","run_id":completion,"completed_at":iso(completion),"importer_receipt_sha256":"b"*64} for j in LINES}}
def receiver(rows):return seal({"schema":"janus.beacon.external.receiver.state.v1","records":rows,"production":False})
class Feedback(unittest.TestCase):
    def test_seed_not_counted(self):
        s,r=advance(initial(base()),receiver({SEED:row(SEED,100010,100000,99000)}),100020)
        self.assertEqual(r["new_distinct_completions_learned"],0)
        self.assertEqual(r["candidate_hourly_streak"],0)
    def test_future_learning_and_duplicate(self):
        s,_=advance(initial(base()),receiver({}),100020)
        key="00000000-0000-0000-0000-000000000001";x=receiver({key:row(key,103000,102000,102800)})
        t,r=advance(s,x,103010)
        self.assertEqual(r["new_distinct_completions_learned"],1)
        self.assertEqual(r["new_prospective_scores"],1)
        u,q=advance(t,x,103010)
        self.assertEqual(t,u);self.assertEqual(q["new_distinct_completions_learned"],0)
    def test_three_packets_not_three_distinct_completions(self):
        rows={}
        for i in range(3):
            key=f"00000000-0000-0000-0000-{i+1:012d}"
            rows[key]=row(key,103000+i*3600,102000+i*3600,102800)
        t,r=advance(initial(base()),receiver(rows),111000)
        self.assertEqual(r["candidate_hourly_streak"],3)
        self.assertEqual(r["new_distinct_completions_learned"],1)
        self.assertEqual(r["automatic_transfer_proof"],"REQUIRES_SEPARATE_RELAY_RUN_EVIDENCE")
    def test_tamper(self):
        s=initial(base());s["production"]=True
        with self.assertRaises(ValueError):advance(s,receiver({}),100020)

    def test_r28_early_observation_keeps_slot_and_dedup(self):
        key="00000000-0000-0000-0000-000000000028"
        x=receiver({key:row(key,103000,103183,102800)})
        s,r=advance(initial(base()),x,103010)
        self.assertEqual(r["new_distinct_completions_learned"],1)
        self.assertEqual(r["candidate_hourly_streak"],1)
        self.assertEqual(x["records"][key]["observation"]["scheduled_for"],iso(103183))
        t,q=advance(s,x,103010)
        self.assertEqual(s,t);self.assertEqual(q["new_distinct_completions_learned"],0)
    def test_r28_early_unknown_never_learns(self):
        key="00000000-0000-0000-0000-000000000029";rec=row(key,103000,103183,102800)
        rec["observation"]["coverage"]={"pages":0,"records":0,"api_status":"UNAVAILABLE"}
        rec["observation"]["lines"]={k:{"status":"UNKNOWN"} for k in LINES}
        rec["crosscheck"]={k:{"status":"UNKNOWN_NO_LABEL"} for k in LINES}
        s,r=advance(initial(base()),receiver({key:rec}),103010)
        self.assertEqual(r["new_distinct_completions_learned"],0);self.assertEqual(r["new_prospective_scores"],0)

    def test_r28b_resealed_unknown_label_rejected(self):
        key="00000000-0000-0000-0000-000000000031";rec=row(key,103000,102000,102800)
        rec["observation"]["lines"][LINES[0]]={"status":"UNKNOWN"}
        with self.assertRaisesRegex(ValueError,"LABEL_BINDING"):
            advance(initial(base()),receiver({key:rec}),103010)

    def test_r28b_completion_time_binding(self):
        key="00000000-0000-0000-0000-000000000032";rec=row(key,103000,102000,102800)
        rec["crosscheck"][LINES[0]]["completed_at"]=iso(102803)
        with self.assertRaisesRegex(ValueError,"COMPLETION_BINDING"):
            advance(initial(base()),receiver({key:rec}),103010)
        rec["crosscheck"][LINES[0]]["completed_at"]=iso(102802)
        _,report=advance(initial(base()),receiver({key:rec}),103010)
        self.assertEqual(report["new_distinct_completions_learned"],1)

    def test_r28b_updated_at_is_not_shadow_status_proof(self):
        key="00000000-0000-0000-0000-000000000033";rec=row(key,103000,102000,102800)
        rec["observation"]["lines"][LINES[0]]["completion_basis"]="UPDATED_AT"
        rec["crosscheck"][LINES[0]]["status"]="CORROBORATED_STATUS_SHADOW"
        with self.assertRaisesRegex(ValueError,"STATUS_BASIS"):
            advance(initial(base()),receiver({key:rec}),103010)
        rec["crosscheck"][LINES[0]]["status"]="CORROBORATED_COMPLETION_ONLY"
        _,report=advance(initial(base()),receiver({key:rec}),103010)
        self.assertEqual(report["new_distinct_completions_learned"],1)

    def test_r28b_receipt_shape_and_unverified_no_learning(self):
        key="00000000-0000-0000-0000-000000000034";rec=row(key,103000,102000,102800)
        rec["crosscheck"][LINES[0]]["importer_receipt_sha256"]="not-a-hash"
        with self.assertRaisesRegex(ValueError,"IMPORTER_RECEIPT_BINDING"):
            advance(initial(base()),receiver({key:rec}),103010)
        rec["crosscheck"][LINES[0]]={"status":"UNCORROBORATED_NO_LABEL"}
        _,report=advance(initial(base()),receiver({key:rec}),103010)
        self.assertEqual(report["new_distinct_completions_learned"],0)
        self.assertEqual(report["new_prospective_scores"],0)

    def test_r28b_seven_unknown_packets_preserve_learned_history(self):
        key="00000000-0000-0000-0000-000000000040"
        rows={key:row(key,103000,102000,102800)}
        prior,_=advance(initial(base()),receiver(rows),103010)
        for i in range(7):
            k=f"00000000-0000-0000-0000-{41+i:012d}"
            t=104000+i*3600;rec=row(k,t,t,102800)
            rec["observation"]["coverage"]={"pages":0,"records":0,"api_status":"UNAVAILABLE"}
            rec["observation"]["lines"]={j:{"status":"UNKNOWN"} for j in LINES}
            rec["crosscheck"]={j:{"status":"UNKNOWN_NO_LABEL"} for j in LINES}
            rows[k]=rec
        after,report=advance(prior,receiver(rows),130000)
        self.assertEqual(report["new_packets"],7)
        self.assertEqual(report["new_distinct_completions_learned"],0)
        self.assertEqual(report["new_prospective_scores"],0)
        for line in LINES:
            for field in ("last","ema","recent","updates","prospective"):
                self.assertEqual(after["lines"][line][field],prior["lines"][line][field])
        self.assertEqual(len(after["seen"]),8)
        replay,r=advance(after,receiver(rows),130000)
        self.assertEqual(replay,after)
        self.assertEqual(r["new_packets"],0)
        print("R28B_UNKNOWN_HISTORY_IMMUNITY_PASS",flush=True)
