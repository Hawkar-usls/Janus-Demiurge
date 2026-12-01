import copy
import sqlite3
import unittest
import test_beacon_distributed_trust_immunity as fixture
from tools.beacon_distributed_trust_immunity import transition
from tools.beacon_native_provenance_verifier import canonical,sha
from tools.beacon_anti_equivocation_immunity import reconcile,persist,recover,EMPTY_INVENTORY

class AntiEquivocation(unittest.TestCase):
    setUp=fixture.DistributedTrust.setUp
    key=fixture.DistributedTrust.key
    sign=fixture.DistributedTrust.sign
    event=fixture.DistributedTrust.event
    cert=fixture.DistributedTrust.cert
    fact=fixture.DistributedTrust.fact
    def snapshot(self,events,signers=("a0","a1","a2"),at=20):
        c=self.cert(signers,at)
        return {"events":events,"certificate":c,"certificate_pin":sha(canonical(c)),"nonce":"1"*64,"as_of":at+5}
    def compare(self,*rows):return reconcile(self.p,self.pin,"test",list(rows))
    def forks(self):
        old=copy.deepcopy(self.s)
        a=self.fact("left");left=self.snapshot([a])
        self.s=old
        b=self.event("REGISTER_FACT",{"fact_id":"right","evidence_sha256":"e"*64,"depends_on":[]},old=("g1","g2","g3"))
        self.s=transition(self.s,b)
        return left,self.snapshot([b],("a1","a2","a3"))
    def test_valid_conflicting_quorums_identify_double_signers(self):
        a,b=self.forks();q=self.compare(a,b)
        self.assertEqual(q["decision"],"FORK_HOLD")
        proof=q["comparisons"][0]["proof"]
        self.assertEqual(proof["double_signing_governors"],["g1","g2"])
        self.assertEqual(proof["double_signing_anchors"],["a1","a2"])
        self.assertEqual(q["quarantined_facts"],["left","right"])
        self.assertIsNone(q["selected_head"])
    def test_compatible_prefix_not_finality(self):
        a=self.snapshot([]);e=self.fact("x");b=self.snapshot([e])
        q=self.compare(a,b)
        self.assertEqual(q["comparisons"][0]["relation"],"PREFIX_ONLY")
        self.assertIsNone(q["selected_head"])
    def test_same_payload_different_quorums_not_fork(self):
        old=copy.deepcopy(self.s);body={"fact_id":"x","evidence_sha256":"f"*64,"depends_on":[]}
        a=self.event("REGISTER_FACT",body)
        b=self.event("REGISTER_FACT",body,old=("g0","g1","g3"))
        self.s=transition(old,a);x=self.snapshot([a])
        self.s=transition(old,b);y=self.snapshot([b],("a0","a1","a3"))
        self.assertEqual(self.compare(x,y)["comparisons"][0]["relation"],"SAME_HEAD")
    def test_forged_vote_does_not_become_proof(self):
        a,b=self.forks();b["events"][0]["old_signatures"]["g1"]=a["events"][0]["old_signatures"]["g1"]
        with self.assertRaisesRegex(ValueError,"SIGNATURE"):self.compare(a,b)
    def test_repetition_cannot_clear_fork(self):
        a,b=self.forks();q=self.compare(a,b,*([a]*10))
        self.assertEqual(q["verified_snapshots"],2);self.assertEqual(q["decision"],"FORK_HOLD")
    def test_descendant_cannot_clear_fork(self):
        a,b=self.forks();e=self.fact("descendant",("right",));c=self.snapshot(b["events"]+[e])
        q=self.compare(a,b,c);self.assertEqual(q["decision"],"FORK_HOLD")
        self.assertIn("descendant",q["quarantined_facts"])
    def test_two_local_replica_archives_reopen(self):
        a,b=self.forks();pa=self.dir/"a.db";pb=self.dir/"b.db"
        ha=persist(pa,self.p,self.pin,"test",a,EMPTY_INVENTORY)
        hb=persist(pb,self.p,self.pin,"test",b,EMPTY_INVENTORY)
        q=self.compare(*(recover(pa,self.p,self.pin,"test",ha)+recover(pb,self.p,self.pin,"test",hb)))
        self.assertEqual(q["decision"],"FORK_HOLD")
        self.assertEqual(len(q["comparisons"][0]["proof"]["signed_events"]),2)
    def test_archive_cas_and_idempotent(self):
        a,b=self.forks();p=self.dir/"archive.db"
        h=persist(p,self.p,self.pin,"test",a,EMPTY_INVENTORY)
        self.assertEqual(persist(p,self.p,self.pin,"test",a,h),h)
        with self.assertRaisesRegex(ValueError,"INVENTORY_CAS"):persist(p,self.p,self.pin,"test",b,EMPTY_INVENTORY)
        self.assertEqual(recover(p,self.p,self.pin,"test",h),[a])
    def test_archive_truncation_detected_against_pin(self):
        a,b=self.forks();p=self.dir/"archive.db"
        h=persist(p,self.p,self.pin,"test",a,EMPTY_INVENTORY)
        h=persist(p,self.p,self.pin,"test",b,h)
        with sqlite3.connect(p) as db:db.execute("DELETE FROM snapshots WHERE digest=?",(sha(canonical(a)),))
        with self.assertRaisesRegex(ValueError,"INVENTORY_PIN"):recover(p,self.p,self.pin,"test",h)
    def test_stale_or_wrong_checkpoint_rejected(self):
        a,b=self.forks();b["as_of"]=500
        with self.assertRaisesRegex(ValueError,"CHECKPOINT_TIME"):self.compare(a,b)
    def test_order_independence_and_no_authority(self):
        a,b=self.forks();q=self.compare(a,b)
        self.assertEqual(q,self.compare(b,a))
        for k in ("conflict_release","authority","learning_authorized","production"):self.assertFalse(q[k])
        self.assertIsNone(q["external_custody"])
        print("R28G5_SIGNED_FORK_IMMUNITY_PASS",flush=True)

    def test_reopen_checks_ledger_and_policy(self):
        a,b=self.forks();p=self.dir/"archive.db"
        h=persist(p,self.p,self.pin,"test",a,EMPTY_INVENTORY)
        with self.assertRaisesRegex(ValueError,"LEDGER"):recover(p,self.p,self.pin,"wrong",h)
        with self.assertRaisesRegex(ValueError,"PIN_MISMATCH"):recover(p,self.p,"0"*64,"test",h)
