import unittest
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from critic import seal
import journal
from journal import append, empty, validate, verify_baseline, training_diagnostic, run

A="a"*40
B="b"*40
C="c"*40
D="d"*40

class JournalTest(unittest.TestCase):
    def test_baseline(self):
        verify_baseline(Path(__file__).with_name("founding_review.json"))
    def test_chain_and_failure(self):
        j=append(empty(),[(A,[{"status":"FAIL"}]),(B,[])])
        self.assertEqual(validate(j),{A,B})
        self.assertEqual(j["records"][0]["evidence"][0]["status"],"FAIL")
        self.assertEqual(j["records"][1]["parent"],j["records"][0]["digest"])
    def test_nonadjacent_replay(self):
        j=append(empty(),[(A,[]),(B,[])])
        with self.assertRaises(ValueError): append(j,[(A,[])])
    def test_tamper_and_reseal(self):
        j=append(empty(),[(A,[]),(B,[])])
        j["records"][0]["new_score"]=10
        j["records"][0]["digest"]=seal({k:v for k,v in j["records"][0].items() if k!="digest"})
        j["seal"]=seal({k:v for k,v in j.items() if k!="seal"})
        with self.assertRaises(ValueError): validate(j)
    def test_locked_even_with_pass(self):
        j=append(empty(),[(A,[{"status":"PASS"}])])
        self.assertEqual(j["records"][0]["ego_tears"],"LOCKED")
        self.assertIsNone(j["records"][0]["new_score"])
    def test_regression(self):
        d=training_diagnostic({"incumbent_eval_loss":1.0,"candidate_eval_loss":1.1})
        self.assertEqual(d["metrics"]["adaptive"]["verdict"],"REPORTED_REGRESSION")
        self.assertEqual(d["metrics"]["anchor"]["verdict"],"UNKNOWN")
        self.assertFalse(d["independent"])
    def test_bad_numeric(self):
        for a in (True,float("nan"),0,-1,None):
            d=training_diagnostic({"incumbent_eval_loss":a,"candidate_eval_loss":1})
            self.assertEqual(d["metrics"]["adaptive"]["verdict"],"UNKNOWN")
    def test_idempotent_empty(self):
        j=append(empty(),[(A,[])])
        self.assertEqual(j,append(j,[]))
    def test_bounded_catch_up_resumes_without_losing_ancestry(self):
        chain=[A,B,C]
        def fake_git(*args):
            if args[0]=="rev-parse": return (args[1][:40]+"\n").encode()
            if args[0]=="merge-base": return b""
            if args[0]=="rev-list":
                rev_range=args[-1]
                start,end=rev_range.split("..")
                if start==end: return b""
                if start==journal.START: return "\n".join(chain[:chain.index(end)+1]).encode()
                return "\n".join(chain[chain.index(start)+1:chain.index(end)+1]).encode()
            raise AssertionError(args)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"journal.json"
            path.write_text(json.dumps(empty()))
            with patch.object(journal,"git",side_effect=fake_git), \
                 patch.object(journal,"verify_baseline"), \
                 patch.object(journal,"git_evidence",side_effect=lambda sha:[{"sha":sha}]):
                first=run(path,C,path,batch_size=2)
                self.assertEqual(first["cursor"],B)
                self.assertFalse(first["catch_up"]["complete"])
                self.assertEqual(first["catch_up"]["target"],C)
                second=run(path,C,path,batch_size=2,expected_seal=first["seal"])
            self.assertEqual(second["cursor"],C)
            self.assertTrue(second["catch_up"]["complete"])
            self.assertEqual([r["change_sha"] for r in second["records"]],chain)
            self.assertEqual(validate(second),set(chain))
    def test_stale_compare_and_swap_is_rejected(self):
        chain=[A,B]
        def fake_git(*args):
            if args[0]=="rev-parse": return (args[1][:40]+"\n").encode()
            if args[0]=="merge-base": return b""
            if args[0]=="rev-list":
                start,end=args[-1].split("..")
                if start==end: return b""
                if start==journal.START: return "\n".join(chain[:chain.index(end)+1]).encode()
                return "\n".join(chain[chain.index(start)+1:chain.index(end)+1]).encode()
            raise AssertionError(args)
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"source.json"
            output=Path(tmp)/"output.json"
            source.write_text(json.dumps(empty()))
            with patch.object(journal,"git",side_effect=fake_git), \
                 patch.object(journal,"verify_baseline"), \
                 patch.object(journal,"git_evidence",side_effect=lambda sha:[{"sha":sha}]):
                first=run(source,B,output,batch_size=1)
                with self.assertRaisesRegex(ValueError,"compare-and-swap"):
                    run(source,B,output,batch_size=1)
            self.assertEqual(json.loads(output.read_text())["seal"],first["seal"])
    def test_concurrent_same_path_writers_are_serialized(self):
        chain=[A,B,C,D]
        def fake_git(*args):
            if args[0]=="rev-parse": return (args[1][:40]+"\n").encode()
            if args[0]=="merge-base": return b""
            if args[0]=="rev-list":
                start,end=args[-1].split("..")
                if start==end: return b""
                if start==journal.START: return "\n".join(chain[:chain.index(end)+1]).encode()
                return "\n".join(chain[chain.index(start)+1:chain.index(end)+1]).encode()
            raise AssertionError(args)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"journal.json"
            path.write_text(json.dumps(empty()))
            with patch.object(journal,"git",side_effect=fake_git), \
                 patch.object(journal,"verify_baseline"), \
                 patch.object(journal,"git_evidence",side_effect=lambda sha:[{"sha":sha}]):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    results=list(pool.map(lambda _:run(path,D,path,batch_size=2),range(2)))
            final=json.loads(path.read_text())
            self.assertEqual(final["cursor"],D)
            self.assertTrue(final["catch_up"]["complete"])
            self.assertEqual(len(final["records"]),4)
