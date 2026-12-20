import unittest
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from critic import seal
import journal
from journal import (
    append, empty, git_evidence, run, strict_json, training_diagnostic, validate,
    verify_baseline,
)

A="a"*40
B="b"*40
C="c"*40
D="d"*40

def fake_git_for_graph(order, parents):
    def ancestors(sha):
        found=set()
        pending=[sha]
        while pending:
            current=pending.pop()
            if current==journal.START or current in found:
                continue
            found.add(current)
            pending.extend(parents.get(current,[]))
        return found
    def fake_git(*args):
        if args[0]=="rev-parse":
            return (b"false\n" if args[1]=="--is-shallow-repository"
                    else (args[1].removesuffix("^{commit}")+"\n").encode())
        if args[0]=="merge-base": return b""
        if args[0]!="rev-list": raise AssertionError(args)
        rev_range=args[-1]
        if ".." not in rev_range:
            start,end=journal.START,rev_range
        else:
            start,end=rev_range.split("..")
        selected=ancestors(end)-ancestors(start)
        ordered=[sha for sha in order if sha in selected]
        if "--first-parent" in args:
            path=[]
            current=end
            while current!=start and current in parents:
                path.append(current)
                current=parents[current][0]
            if ".." not in rev_range:
                return "\n".join([start,*reversed(path)]).encode()
            if current!=start: raise AssertionError("cursor is not on first-parent chain")
            return "\n".join(reversed(path)).encode()
        if "--parents" in args:
            return "\n".join(" ".join([sha,*parents.get(sha,[])]) for sha in ordered).encode()
        return "\n".join(ordered).encode()
    return fake_git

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
    def test_strict_json_rejects_duplicate_nonfinite_and_deep_values(self):
        for data in (b'{"x":1,"x":2}',b'{"x":NaN}',b"["*12000+b"0"+b"]"*12000):
            with self.assertRaises((ValueError,RecursionError)):
                strict_json(data)
    def test_explicit_json_depth_and_quoted_delimiters(self):
        text = ('[{]"\\' * 1000)
        self.assertEqual(strict_json(json.dumps({"text":text})), {"text":text})
        self.assertIsInstance(strict_json("["*128+"0"+"]"*128), list)
        with self.assertRaisesRegex(ValueError,"nesting exceeds limit"):
            strict_json("["*129+"0"+"]"*129)
        for data in ("1e999", "-1e999"):
            with self.assertRaisesRegex(ValueError,"nonfinite JSON float"):
                strict_json(data)
        self.assertEqual(strict_json(b'\xef\xbb\xbf{"ok":true}'), {"ok":True})

    def test_deep_git_receipt_becomes_unknown(self):
        deep=b"["*12000+b"0"+b"]"*12000
        def fake_git(*args):
            if args[0]=="diff-tree":
                return b"janus_model/receipts/training-fixture.json\0"
            if args[0]=="rev-parse": return (A+"\n").encode()
            if args[0]=="cat-file" and args[1]=="-s": return str(len(deep)).encode()
            if args[0]=="cat-file": return deep
            raise AssertionError(args)
        with patch.object(journal,"git",side_effect=fake_git):
            result=git_evidence(A)
        self.assertEqual(result,[{"path":"janus_model/receipts/training-fixture.json",
                                  "status":"INVALID_OR_MISSING_UNKNOWN"}])
    def test_idempotent_empty(self):
        j=append(empty(),[(A,[])])
        self.assertEqual(j,append(j,[]))
    def test_bounded_catch_up_resumes_without_losing_ancestry(self):
        chain=[A,B,C]
        fake_git=fake_git_for_graph(
            chain,{A:[journal.START],B:[A],C:[B]})
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"journal.json"
            initial=empty()
            path.write_text(json.dumps(initial))
            with patch.object(journal,"git",side_effect=fake_git), \
                 patch.object(journal,"verify_baseline"), \
                 patch.object(journal,"git_evidence",side_effect=lambda sha:[{"sha":sha}]):
                first=run(path,C,path,batch_size=2,expected_seal=initial["seal"])
                self.assertEqual(first["cursor"],B)
                self.assertEqual(first["generation"],1)
                self.assertEqual(first["parent_seal"],initial["seal"])
                self.assertFalse(first["catch_up"]["complete"])
                self.assertEqual(first["catch_up"]["target"],C)
                second=run(path,C,path,batch_size=2,expected_seal=first["seal"])
            self.assertEqual(second["cursor"],C)
            self.assertEqual(second["generation"],2)
            self.assertEqual(second["parent_seal"],first["seal"])
            self.assertTrue(second["catch_up"]["complete"])
            self.assertEqual([r["change_sha"] for r in second["records"]],chain)
            self.assertEqual(validate(second),set(chain))
            with patch.object(journal,"git",side_effect=fake_git), \
                 patch.object(journal,"verify_baseline"), \
                 patch.object(journal,"git_evidence",side_effect=lambda sha:[{"sha":sha}]):
                unchanged=run(path,C,path,batch_size=1,expected_seal=second["seal"])
            self.assertEqual(unchanged,second)
    def test_real_history_checkpoint_tamper_and_cold_restore(self):
        history=journal.git("rev-list","--first-parent","--reverse",
                            journal.START+"..HEAD").decode().splitlines()
        if len(history)<3:
            self.skipTest("full Git history with at least three commits required")
        target=history[2]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"original.json"
            original=empty()
            partial=run(path,target,path,batch_size=1,expected_seal=original["seal"])
            self.assertFalse(partial["catch_up"]["complete"])
            checkpoint=path.read_bytes()
            tampered=json.loads(checkpoint)
            tampered["records"][0]["evidence"].append({"status":"tampered"})
            tamper_path=root/"tampered.json"
            tamper_path.write_text(json.dumps(tampered))
            with self.assertRaises(ValueError):
                run(tamper_path,target,tamper_path,batch_size=1,
                    expected_seal=partial["seal"])
            tampered=json.loads(checkpoint)
            tampered["generation"]+=1
            tampered["seal"]=seal({k:v for k,v in tampered.items() if k!="seal"})
            tamper_path.write_text(json.dumps(tampered))
            with self.assertRaisesRegex(ValueError,"compare-and-swap"):
                run(tamper_path,target,tamper_path,batch_size=1,
                    expected_seal=partial["seal"])
            restored_path=root/"restored.json"
            restored_path.write_bytes(checkpoint)
            current=strict_json(restored_path.read_bytes())
            while not current["catch_up"]["complete"]:
                current=run(restored_path,target,restored_path,batch_size=1,
                            expected_seal=current["seal"])
            clean_path=root/"clean.json"
            clean=empty()
            while not clean.get("catch_up",{}).get("complete"):
                clean=run(clean_path,target,clean_path,batch_size=1,
                          expected_seal=clean["seal"])
            self.assertEqual(restored_path.read_bytes(),clean_path.read_bytes())
            self.assertEqual(current,clean)
    def test_incomplete_target_is_frozen_and_empty_target_completes(self):
        chain=[A,B]
        fake_git=fake_git_for_graph(chain,{A:[journal.START],B:[A]})
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"journal.json"
            initial=empty()
            path.write_text(json.dumps(initial))
            with patch.object(journal,"git",side_effect=fake_git), \
                 patch.object(journal,"verify_baseline"), \
                 patch.object(journal,"git_evidence",side_effect=lambda sha:[{"sha":sha}]):
                partial=run(path,B,path,batch_size=1,expected_seal=initial["seal"])
                self.assertFalse(partial["catch_up"]["complete"])
                with self.assertRaisesRegex(ValueError,"target is frozen"):
                    run(path,A,path,batch_size=1,expected_seal=partial["seal"])
                self.assertEqual(json.loads(path.read_text()),partial)
                current=empty()
                empty_path=Path(tmp)/"empty.json"
                empty_path.write_text(json.dumps(current))
                completed=run(empty_path,journal.START,empty_path,
                              batch_size=1,expected_seal=current["seal"])
            self.assertEqual(completed["cursor"],journal.START)
            self.assertEqual(completed["catch_up"],
                             {"target":journal.START,"complete":True})
            self.assertEqual(json.loads(empty_path.read_text()),completed)
    def test_journal_symlink_paths_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/"journal.json"
            link=Path(tmp)/"journal-link.json"
            target.write_text(json.dumps(empty()))
            link.symlink_to(target)
            with self.assertRaisesRegex(ValueError,"symlinks"):
                run(link,A,link,expected_seal=empty()["seal"])
            self.assertEqual(json.loads(target.read_text()),empty())
    def test_stale_compare_and_swap_is_rejected(self):
        chain=[A,B]
        fake_git=fake_git_for_graph(chain,{A:[journal.START],B:[A]})
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"journal.json"
            initial=empty()
            path.write_text(json.dumps(initial))
            with patch.object(journal,"git",side_effect=fake_git), \
                 patch.object(journal,"verify_baseline"), \
                 patch.object(journal,"git_evidence",side_effect=lambda sha:[{"sha":sha}]):
                first=run(path,B,path,batch_size=1,expected_seal=initial["seal"])
                with self.assertRaisesRegex(ValueError,"compare-and-swap"):
                    run(path,B,path,batch_size=1,expected_seal=initial["seal"])
            self.assertEqual(json.loads(path.read_text())["seal"],first["seal"])
    def test_concurrent_same_path_writers_are_serialized(self):
        chain=[A,B,C,D]
        fake_git=fake_git_for_graph(
            chain,{A:[journal.START],B:[A],C:[B],D:[C]})
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"journal.json"
            initial=empty()
            path.write_text(json.dumps(initial))
            with patch.object(journal,"git",side_effect=fake_git), \
                 patch.object(journal,"verify_baseline"), \
                 patch.object(journal,"git_evidence",side_effect=lambda sha:[{"sha":sha}]):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures=[pool.submit(run,path,D,path,2,initial["seal"]) for _ in range(2)]
                    successes=[f.result() for f in futures if not f.exception()]
                    failures=[f.exception() for f in futures if f.exception()]
                self.assertEqual(len(successes),1)
                self.assertEqual(len(failures),1)
                self.assertRegex(str(failures[0]),"compare-and-swap")
                current=json.loads(path.read_text())
                run(path,D,path,2,current["seal"])
            final=json.loads(path.read_text())
            self.assertEqual(final["cursor"],D)
            self.assertTrue(final["catch_up"]["complete"])
            self.assertEqual(len(final["records"]),4)
    def test_merge_boundary_keeps_side_branch_for_resumption(self):
        x,m,f,t="1"*40,"2"*40,"3"*40,"4"*40
        order=[x,m,f,t]
        parents={x:[journal.START],m:[x],f:[x],t:[m,f]}
        fake_git=fake_git_for_graph(order,parents)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"journal.json"
            initial=empty()
            path.write_text(json.dumps(initial))
            with patch.object(journal,"git",side_effect=fake_git), \
                 patch.object(journal,"verify_baseline"), \
                 patch.object(journal,"git_evidence",side_effect=lambda sha:[{"sha":sha}]):
                first=run(path,t,path,batch_size=3,expected_seal=initial["seal"])
                self.assertEqual(first["cursor"],m)
                self.assertFalse(first["catch_up"]["complete"])
                second=run(path,t,path,batch_size=3,expected_seal=first["seal"])
            self.assertEqual(second["cursor"],t)
            self.assertEqual({r["change_sha"] for r in second["records"]},set(order))
            self.assertTrue(second["catch_up"]["complete"])
    def test_oversized_merge_boundary_fails_closed(self):
        x,m,f="5"*40,"6"*40,"7"*40
        order=[x,f,m]
        parents={x:[journal.START],f:[x],m:[x,f]}
        fake_git=fake_git_for_graph(order,parents)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"journal.json"
            initial=empty()
            path.write_text(json.dumps(initial))
            with patch.object(journal,"git",side_effect=fake_git), \
                 patch.object(journal,"verify_baseline"), \
                 patch.object(journal,"git_evidence",side_effect=lambda sha:[{"sha":sha}]):
                first=run(path,m,path,batch_size=1,expected_seal=initial["seal"])
                with self.assertRaisesRegex(ValueError,"ancestor-closed"):
                    run(path,m,path,batch_size=1,expected_seal=first["seal"])
