"""JANUS Champion Release: fail-closed receipts and real local Git rollback."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from daddy_keymaster.broker import sha
from daddy_keymaster.champion_release import (
    Hold, CHECKPOINT, STATE, ROLLBACK, authoritative_state,
    digest, journaled_state, rollback_latest, source_preflight,
    verify_audit, publish,
    final_challenge_bytes, final_challenge_text, require_independent_custody, _require_local_preview_remote,
)


def run(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True,
                                   stderr=subprocess.STDOUT).strip()


class ChampionAuditTests(unittest.TestCase):
    def test_final_challenge_excludes_training_and_evaluation_streams(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            protected = [root / n for n in ('train', 'registry_train', 'holdout', 'anchor')]
            for i, path in enumerate(protected):
                path.write_bytes(bytes([65+i])*5000)
            final = root / 'final'
            raw = b'Z'*5000
            final.write_bytes(raw)
            manifest = {'schema':'janus.daddy_keymaster.blind_final.v1',
                        'training_excluded':True, 'selection_excluded':True,
                        'checkpoint_source_sha256':'a'*64, 'corpus_source_digest':'b'*64,
                        'sha256':digest(raw)}
            snapshot = final_challenge_bytes(final,manifest,protected,'a'*64,'b'*64)
            final.write_bytes(b'Q'*5000)
            self.assertEqual(snapshot,raw)
            with self.assertRaisesRegex(Hold,'FINAL_HOLDOUT_NOT_VERIFIABLE'):
                final_challenge_bytes(final,manifest,protected,'a'*64,'b'*64)
            for source in protected:
                manifest['sha256'] = digest(source.read_bytes())
                with self.assertRaisesRegex(Hold,'FINAL_HOLDOUT_OVERLAP'):
                    final_challenge_bytes(source,manifest,protected,'a'*64,'b'*64)
                final.write_bytes(source.read_bytes())
                with self.assertRaisesRegex(Hold,'FINAL_HOLDOUT_OVERLAP'):
                    final_challenge_bytes(final,manifest,protected,'a'*64,'b'*64)
            manifest['checkpoint_source_sha256'] = 'f'*64
            with self.assertRaisesRegex(Hold,'FINAL_HOLDOUT_NOT_VERIFIABLE'):
                final_challenge_bytes(final,manifest,protected,'a'*64,'b'*64)

    def test_no_self_asserted_custody_grants_authority(self):
        with self.assertRaisesRegex(Hold,'INDEPENDENT_CUSTODY_NOT_AVAILABLE'):
            require_independent_custody()

    def test_final_text_uses_same_newline_rules_as_training(self):
        self.assertEqual(final_challenge_text(b'a\r\nb\rc\n'), 'a\nb\nc\n')

    def test_assessment_holds_even_with_forged_custody_flag(self):
        from daddy_keymaster.champion_release import _assess, read_json
        from janus_model.eval_contract import DEFAULT_ANCHOR, contract_identity
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            train=root/'train.txt'; registry=root/'registry_train.txt'
            holdout=root/'holdout.txt'; final=root/'final.txt'
            train.write_bytes(b'T'*5000); registry.write_bytes(b'R'*5000)
            holdout.write_bytes(b'H'*10001); final.write_bytes(b'F'*5000)
            candidate=root/'candidate'; candidate.write_bytes(b'candidate')
            audit=self.audit()
            parent=audit['incumbent_checkpoint_sha256']
            audit['winner']['candidate_checkpoint_sha256']=digest(candidate.read_bytes())
            audit['workers'][0]['candidate_checkpoint_sha256']=digest(candidate.read_bytes())
            audit['evaluation_contract_sha256']=contract_identity()['contract_sha256']
            audit['corpus_inputs_manifest_sha256']='f'*64
            audit['holdout_sha256']=digest(holdout.read_bytes())
            audit['receipt_sha256']=sha({k:v for k,v in audit.items() if k!='receipt_sha256'})
            corpus={'source_digest':audit['source_digest'],'corpus_inputs_manifest_sha256':'f'*64,
                    'corpus_inputs':{'holdout_sha256':digest(holdout.read_bytes())},
                    'evaluation_contract_sha256':audit['evaluation_contract_sha256'],
                    'anchor_is_training_source':False,'holdout_bytes':10001}
            challenge={'schema':'janus.daddy_keymaster.blind_final.v1',
                       'training_excluded':True,'selection_excluded':True,
                       'checkpoint_source_sha256':parent,'corpus_source_digest':audit['source_digest'],
                       'adaptive_holdout_sha256':digest(holdout.read_bytes()),
                       'anchor_sha256':digest(DEFAULT_ANCHOR.read_bytes()),'sha256':digest(final.read_bytes()),
                       'independent_custody':True}
            for name,obj in (('audit.json',audit),('corpus.json',corpus),('final.json',challenge)):
                (root/name).write_text(json.dumps(obj))
            def no_final_manifest(path):
                if Path(path) == root/'final.json':
                    self.fail('withheld manifest read before custody authentication')
                return read_json(path)
            with mock.patch('daddy_keymaster.champion_release.authoritative_state',return_value=({},parent)), \
                 mock.patch('daddy_keymaster.champion_release.read_json',side_effect=no_final_manifest), \
                 mock.patch('daddy_keymaster.champion_release.final_challenge_bytes') as read_final, \
                 mock.patch('janus_model.memory_admission.validate_training_inputs'), \
                 mock.patch('janus_model.memory_admission.validate_training_publication'):
                with self.assertRaisesRegex(Hold,'INDEPENDENT_CUSTODY_NOT_AVAILABLE'):
                    _assess(root,candidate,root/'audit.json',root/'corpus.json',
                            holdout,final,root/'final.json')
                read_final.assert_not_called()

    def test_bare_remote_detection_with_explicit_git_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            remote=root/'remote.git'
            repo=root/'repo'
            run('git','init','--bare',str(remote))
            run('git','init',str(repo))
            run('git','remote','add','origin',str(remote),cwd=repo)
            _require_local_preview_remote(repo)
            run('git','remote','set-url','origin',str(repo),cwd=repo)
            with self.assertRaisesRegex(Hold,'REAL_REMOTE_PUBLISH_FORBIDDEN'):
                _require_local_preview_remote(repo)
            run('git','remote','set-url','origin','../remote.git',cwd=repo)
            with self.assertRaisesRegex(Hold,'REAL_REMOTE_PUBLISH_FORBIDDEN'):
                _require_local_preview_remote(repo)

    def audit(self):
        c = 'a' * 64
        x = {'schema': 'janus.daddy_keymaster.native_calibration_audit.v1',
             'status': 'BEST_CANDIDATE_REVIEW_ONLY',
             'main_checkpoint_mutated': False,
             'automatic_production_promotion': False,
             'incumbent_checkpoint_sha256': 'b' * 64,
             'commit': 'c' * 40,
             'source_digest': 'd' * 64,
             'evaluation_contract_sha256': 'e' * 64,
             'workers': [
                 {'architecture': 'X64', 'verdict': 'INDEPENDENTLY_VERIFIED_BETTER',
                  'candidate_checkpoint_sha256': c},
                 {'architecture': 'ARM64', 'verdict': 'REJECTED_BY_ORIGINAL_GATE'}],
             'winner': {'architecture': 'X64', 'candidate_checkpoint_sha256': c}}
        x['receipt_sha256'] = sha(x)
        return x

    def test_review_receipt_is_not_production_authority(self):
        verify_audit(self.audit(), 'b' * 64, 'a' * 64)

    def test_identical_checkpoint_is_not_a_winner(self):
        with self.assertRaisesRegex(Hold, 'CANDIDATE_IDENTICAL_TO_INCUMBENT'):
            verify_audit(self.audit(), 'a' * 64, 'a' * 64)

    def test_rejected_audit_refused(self):
        x = self.audit()
        x['status'] = 'INCUMBENT_RETAINED'
        x['winner'] = None
        x['receipt_sha256'] = sha({k: v for k, v in x.items()
                                  if k != 'receipt_sha256'})
        with self.assertRaisesRegex(Hold, 'NO_VERIFIED_WINNER'):
            verify_audit(x, 'b' * 64, 'a' * 64)

    def test_altered_receipt_refused(self):
        x = self.audit()
        x['winner']['architecture'] = 'ARM64'
        with self.assertRaisesRegex(Hold, 'AUDIT_DIGEST_INVALID'):
            verify_audit(x, 'b' * 64, 'a' * 64)

    def test_wrong_parent_refused(self):
        with self.assertRaisesRegex(Hold, 'SOURCE_OR_PARENT_DRIFT'):
            verify_audit(self.audit(), '0' * 64, 'a' * 64)

    def test_unproven_winner_refused(self):
        x = self.audit()
        x['workers'][0]['verdict'] = 'REJECTED_BY_ORIGINAL_GATE'
        x['receipt_sha256'] = sha({k: v for k, v in x.items()
                                  if k != 'receipt_sha256'})
        with self.assertRaisesRegex(Hold, 'WINNER_NOT_PROVEN'):
            verify_audit(x, 'b' * 64, 'a' * 64)

    def test_journal_preserves_history_counters(self):
        old = {'schema': 'janus.model.state.v1', 'checkpoint_sha256': 'b' * 64,
               'promotion_count': 5, 'rejection_count': 99,
               'history': [{'status': 'old'}]}
        report = {'candidate_checkpoint_sha256': 'a' * 64,
                  'parent_checkpoint_sha256': 'b' * 64,
                  'calibration_run_id': '41139181887',
                  'source_digest': 'd' * 64,
                  'final_corpus_sha256': 'f' * 64}
        new = journaled_state(old, report)
        self.assertEqual(new['promotion_count'], 6)
        self.assertEqual(new['rejection_count'], 99)
        self.assertEqual(new['history'][0]['status'], 'old')
        self.assertEqual(new['checkpoint_sha256'], 'a' * 64)
        self.assertEqual(old['checkpoint_sha256'], 'b' * 64)


class GitCASRollbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.remote = self.base / 'remote.git'
        self.repo = self.base / 'writer'
        run('git', 'init', '--bare', '--initial-branch=main', str(self.remote))
        run('git', 'clone', str(self.remote), str(self.repo))
        run('git', 'switch', '-c', 'main', cwd=self.repo)
        run('git', 'config', 'user.name', 'JANUS TEST', cwd=self.repo)
        run('git', 'config', 'user.email', 'test@example.invalid', cwd=self.repo)
        (self.repo / CHECKPOINT).parent.mkdir(parents=True)
        (self.repo / STATE).parent.mkdir(parents=True)
        (self.repo / CHECKPOINT).write_bytes(b'previous verified checkpoint')
        self.base_sha = digest((self.repo / CHECKPOINT).read_bytes())
        st = {'schema': 'janus.model.state.v1',
              'checkpoint_sha256': self.base_sha,
              'promotion_count': 5, 'history': []}
        (self.repo / STATE).write_text(json.dumps(st))
        run('git', 'add', '.', cwd=self.repo)
        run('git', 'commit', '-m', 'old champion', cwd=self.repo)
        run('git', 'push', 'origin', 'HEAD:main', cwd=self.repo)
        self.original_commit = run('git', 'rev-parse', 'HEAD', cwd=self.repo)

    def new_champion_commit(self):
        (self.repo / CHECKPOINT).write_bytes(b'new, externally admitted candidate')
        self.new_sha = digest((self.repo / CHECKPOINT).read_bytes())
        st = json.loads((self.repo / STATE).read_text())
        st['checkpoint_sha256'] = self.new_sha
        (self.repo / STATE).write_text(json.dumps(st))
        rec = {'schema': 'janus.daddy_keymaster.rollback.v1',
               'status': 'AVAILABLE',
               'to_git_commit': self.original_commit,
               'to_checkpoint_sha256': self.base_sha,
               'from_checkpoint_sha256': self.new_sha}
        (self.repo / ROLLBACK).write_text(json.dumps(rec))
        run('git', 'add', '.', cwd=self.repo)
        run('git', 'commit', '-m', 'new champion', cwd=self.repo)
        run('git', 'push', 'origin', 'HEAD:main', cwd=self.repo)
        return run('git', 'rev-parse', 'HEAD', cwd=self.repo)

    def test_clean_head_required(self):
        source_preflight(self.repo, self.original_commit)
        (self.repo / STATE).write_text('{}')
        with self.assertRaisesRegex(Hold, 'WORKTREE_DIRTY'):
            source_preflight(self.repo, self.original_commit)

    def test_stale_head_fails_closed(self):
        self.new_champion_commit()
        with self.assertRaisesRegex(Hold, 'STALE_LOCAL_HEAD'):
            source_preflight(self.repo, self.original_commit)

    def test_rollback_compensating_commit_preserves_history(self):
        current = self.new_champion_commit()
        back = rollback_latest(self.repo, current, enable=True)
        self.assertNotEqual(back, self.original_commit)
        self.assertEqual(run('git', 'rev-parse', 'HEAD^', cwd=self.repo), current)
        self.assertEqual(run('git', 'rev-parse', 'origin/main', cwd=self.repo), back)
        state, state_sha = authoritative_state(self.repo)
        self.assertEqual(state_sha, self.base_sha)
        self.assertEqual(state['rollback_count'], 1)
        self.assertEqual(state['status'], 'NATIVE_MODEL_ROLLED_BACK')
        self.assertEqual(json.loads((self.repo / ROLLBACK).read_text())['status'],
                         'CONSUMED')
        with self.assertRaisesRegex(Hold, 'ROLLBACK_NOT_APPLICABLE'):
            rollback_latest(self.repo, back, enable=True)

    def test_rollback_without_enable_denied(self):
        current = self.new_champion_commit()
        with self.assertRaisesRegex(Hold, 'ROLLBACK_DISABLED'):
            rollback_latest(self.repo, current)
        self.assertEqual(run('git', 'rev-parse', 'origin/main', cwd=self.repo),
                         current)

    def test_live_github_remote_never_published_by_preview(self):
        # Enforce the production embargo BEFORE any network fetch or file edit.
        candidate = self.base / 'candidate.pt'
        candidate.write_bytes(b'potential candidate')
        run('git', 'remote', 'set-url', 'origin',
            'https://github.com/Hawkar-usls/Janus-Demiurge.git', cwd=self.repo)
        with self.assertRaisesRegex(Hold, 'REAL_REMOTE_PUBLISH_FORBIDDEN'):
            publish(self.repo, candidate, {'source_authentication':
                    'TRUSTED_WORKFLOW_VERIFIED'}, self.original_commit,
                    enable=True)
        self.assertEqual((self.repo / CHECKPOINT).read_bytes(),
                         b'previous verified checkpoint')

    def test_live_github_remote_never_rolled_back_by_preview(self):
        current = self.new_champion_commit()
        before = (self.repo / CHECKPOINT).read_bytes()
        run('git', 'remote', 'set-url', 'origin',
            'https://example.invalid/production.git', cwd=self.repo)
        with self.assertRaisesRegex(Hold, 'REAL_REMOTE_PUBLISH_FORBIDDEN'):
            rollback_latest(self.repo, current, enable=True)
        self.assertEqual((self.repo / CHECKPOINT).read_bytes(), before)
        self.assertEqual(run('git', 'rev-parse', 'HEAD', cwd=self.repo), current)

    def test_pushurl_override_denied_for_both_operations(self):
        current = self.new_champion_commit()
        before = (self.repo / CHECKPOINT).read_bytes()
        candidate = self.base / 'candidate.pt'
        candidate.write_bytes(b'candidate')
        run('git', 'remote', 'set-url', '--push', 'origin',
            'https://example.invalid/production.git', cwd=self.repo)
        for action in (lambda: rollback_latest(self.repo, current, enable=True),
                       lambda: publish(self.repo, candidate, {}, current, enable=True)):
            with self.assertRaisesRegex(Hold, 'REAL_REMOTE_PUBLISH_FORBIDDEN'):
                action()
        self.assertEqual((self.repo / CHECKPOINT).read_bytes(), before)
        self.assertEqual(run('git', 'rev-parse', 'HEAD', cwd=self.repo), current)

    def test_report_cannot_publish_without_trusted_issuer(self):
        candidate = self.base / 'candidate.pt'
        candidate.write_bytes(b'potential candidate')
        report = {'status': 'BLIND_GATE_PASS__READY_FOR_SEPARATE_CAS',
                  'parent_checkpoint_sha256': self.base_sha,
                  'candidate_checkpoint_sha256': digest(candidate.read_bytes()),
                  'source_authentication': 'REQUIRES_TRUSTED_INDEPENDENT_WORKFLOW'}
        with self.assertRaisesRegex(Hold, 'UNTRUSTED_OR_STALE_RELEASE'):
            publish(self.repo, candidate, report, self.original_commit, enable=True)
        self.assertEqual((self.repo / CHECKPOINT).read_bytes(),
                         b'previous verified checkpoint')


if __name__ == '__main__':
    unittest.main()
