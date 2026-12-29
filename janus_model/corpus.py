from __future__ import annotations
import os
import argparse, hashlib, json, re, subprocess
from pathlib import Path
from typing import Iterable

from janus_model.eval_contract import contract_identity
from janus_model.reflection_firewall import is_reflection_control_path
from janus_model.memory_admission import ocean_training_hold
from janus_model.keymaster import collect as collect_keymaster
from tools.registry_adaptive_curriculum import load_feedback, select_sources

SEMANTIC_EXTENSIONS={'.json','.md','.markdown','.txt','.py','.yml','.yaml','.toml','.ini','.cfg','.csv','.tsv','.html','.htm','.js','.ts','.tsx','.jsx','.css','.scss','.sh','.ps1','.xml','.jsonl','.ndjson'}
SECRETISH=re.compile(r'(?:^|[._-])(env|secret|token|credential|password|private[_-]?key)(?:$|[._-])',re.I)
TOKEN_PATTERNS=[re.compile(r'ghp_[A-Za-z0-9]{20,}'),re.compile(r'github_pat_[A-Za-z0-9_]{20,}'),re.compile(r'sk-[A-Za-z0-9_-]{20,}'),re.compile(r'AIza[A-Za-z0-9_-]{20,}')]
DEFAULT_KEYMASTER_CONFIG=Path(__file__).resolve().parent/'keymaster'/'PRIMARY_REPOSITORY_CONTRIBUTORS-v2.json'
DEFAULT_FRONTIER_MEMORY_TRAINING=Path(__file__).resolve().parent/'state'/'JANUS_TRUMP_FRONTIER_MEMORY.txt'
DEFAULT_FRONTIER_MEMORY_MANIFEST=Path(__file__).resolve().parent/'state'/'JANUS_TRUMP_FRONTIER_MEMORY_MANIFEST.json'
REQUIRED_KEYMASTER_CONTRIBUTORS=8
FRONTIER_MEMORY_SCHEMA='janus.trump.frontier_training_memory.v1'

def sha256_bytes(raw): return hashlib.sha256(raw).hexdigest()

def scrub(text):
    for p in TOKEN_PATTERNS: text=p.sub('[REDACTED_SECRET]',text)
    return text

def load_eye_exclusions(registry):
    obj=json.loads((registry/'EYE/training/EYE-META-REGISTRY-TRAINING-MANIFEST-v1.0.json').read_text(encoding='utf-8'))
    c=obj['corpus_contract']
    return list(c.get('excluded_generated_prefixes',[])),list(c.get('excluded_generated_exact_paths',[]))

def iter_source_files(registry:Path)->Iterable[Path]:
    prefixes,exact=load_eye_exclusions(registry)
    excluded_dirs={'.git','node_modules','__pycache__','.venv','venv','.mypy_cache','.pytest_cache'}
    for path in sorted(registry.rglob('*')):
        if path.is_symlink() or not path.is_file(): continue
        rel=path.relative_to(registry).as_posix(); parts=path.relative_to(registry).parts
        if any(x in excluded_dirs for x in parts): continue
        if is_reflection_control_path(rel): continue
        if rel in exact or any(rel.startswith(p) for p in prefixes): continue
        if SECRETISH.search(path.name) or path.suffix.lower() not in SEMANTIC_EXTENSIONS: continue
        yield path

def scan_ocean_source_holds(registry:Path, paths:Iterable[Path]):
    """Inventory exact bytes first so path-only holds also exclude byte aliases."""
    inventory=[]; held_sha256=set()
    for path in paths:
        rel=path.relative_to(registry).as_posix()
        raw=path.read_bytes(); file_sha=sha256_bytes(raw)
        parsed=None
        # A neutral extension must not hide a JSON receipt.
        try:
            parsed=json.loads(raw)
        except (ValueError,UnicodeError):
            pass
        if ocean_training_hold(rel,parsed):
            held_sha256.add(file_sha)
        inventory.append((path,file_sha))
    return inventory,held_sha256

def _git_head(repo): return subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()

def _load_keymaster(training_path:Path,manifest_path:Path):
    pack=training_path.read_bytes()
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema')!='janus.keymaster.learning_contribution_manifest.v2':
        raise RuntimeError('KEYMASTER_V2_MANIFEST_SCHEMA_REJECTED')
    if manifest.get('status')!='READY_8_OF_8' or manifest.get('contributor_count')!=REQUIRED_KEYMASTER_CONTRIBUTORS:
        raise RuntimeError('KEYMASTER_8_OF_8_REQUIRED')
    if manifest.get('required_contributor_count')!=REQUIRED_KEYMASTER_CONTRIBUTORS:
        raise RuntimeError('KEYMASTER_REQUIRED_COUNT_MISMATCH')
    contributors=manifest.get('contributors')
    if not isinstance(contributors,list) or len(contributors)!=REQUIRED_KEYMASTER_CONTRIBUTORS or any(not isinstance(row,dict) for row in contributors):
        raise RuntimeError('KEYMASTER_CONTRIBUTORS_REJECTED')
    if len({row.get('repository') for row in contributors})!=REQUIRED_KEYMASTER_CONTRIBUTORS:
        raise RuntimeError('KEYMASTER_REPOSITORY_UNIQUENESS_REJECTED')
    if sum(1 for row in contributors if row.get('cohort')=='CORE_5')!=5 or sum(1 for row in contributors if row.get('cohort')=='EXTENDED_3')!=3:
        raise RuntimeError('KEYMASTER_COHORT_PARTITION_REJECTED')
    if any(int(row.get('contributed_bytes',0))<=0 for row in contributors):
        raise RuntimeError('KEYMASTER_ZERO_BYTE_CONTRIBUTOR_REJECTED')
    if manifest.get('training_only') is not True:
        raise RuntimeError('KEYMASTER_TRAIN_ONLY_REQUIRED')
    if manifest.get('adaptive_holdout_inclusion') is not False or manifest.get('frozen_anchor_inclusion') is not False:
        raise RuntimeError('KEYMASTER_EVALUATION_LEAKAGE_REJECTED')
    if manifest.get('training_material_is_truth') is not False or manifest.get('contribution_grants_authority') is not False:
        raise RuntimeError('KEYMASTER_EPISTEMIC_FIREWALL_REJECTED')
    if manifest.get('source_execution') is not False or manifest.get('cross_repository_write') is not False:
        raise RuntimeError('KEYMASTER_EXECUTION_AUTHORITY_REJECTED')
    if manifest.get('authority_delta')!=0:
        raise RuntimeError('KEYMASTER_AUTHORITY_DELTA_REJECTED')
    if manifest.get('training_pack_sha256')!=sha256_bytes(pack):
        raise RuntimeError('KEYMASTER_TRAINING_PACK_HASH_MISMATCH')
    if manifest.get('training_bytes')!=len(pack) or len(pack)<=0:
        raise RuntimeError('KEYMASTER_TRAINING_BYTES_MISMATCH')
    return pack.decode('utf-8',errors='replace'),manifest

def _load_frontier_memory(training_path:Path,manifest_path:Path):
    pack=training_path.read_bytes()
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema')!=FRONTIER_MEMORY_SCHEMA:
        raise RuntimeError('FRONTIER_MEMORY_MANIFEST_SCHEMA_REJECTED')
    if manifest.get('status')!='READY_READ_ONLY_TRAINING_MEMORY':
        raise RuntimeError('FRONTIER_MEMORY_STATUS_REJECTED')
    if manifest.get('source_repository')!='Hawkar-usls/Janus-Fundamentum':
        raise RuntimeError('FRONTIER_MEMORY_SOURCE_REPOSITORY_REJECTED')
    if manifest.get('P_VS_NP')!='OPEN':
        raise RuntimeError('FRONTIER_MEMORY_P_VS_NP_MUST_REMAIN_OPEN')
    if manifest.get('training_only') is not True:
        raise RuntimeError('FRONTIER_MEMORY_TRAIN_ONLY_REQUIRED')
    if manifest.get('adaptive_holdout_inclusion') is not False or manifest.get('frozen_anchor_inclusion') is not False:
        raise RuntimeError('FRONTIER_MEMORY_EVALUATION_LEAKAGE_REJECTED')
    if manifest.get('training_material_is_truth') is not False or manifest.get('contribution_grants_authority') is not False:
        raise RuntimeError('FRONTIER_MEMORY_EPISTEMIC_FIREWALL_REJECTED')
    if manifest.get('source_execution') is not False or manifest.get('cross_repository_write') is not False:
        raise RuntimeError('FRONTIER_MEMORY_EXECUTION_AUTHORITY_REJECTED')
    authority=manifest.get('authority') or {}
    if authority.get('read_only_source') is not True or authority.get('authority_delta')!=0:
        raise RuntimeError('FRONTIER_MEMORY_AUTHORITY_REJECTED')
    for key in ('may_mutate_source_repository','may_change_active_lineage','may_change_proof_ladder','may_promote_theorem','may_promote_runtime'):
        if authority.get(key) is not False:
            raise RuntimeError(f'FRONTIER_MEMORY_AUTHORITY_REJECTED:{key}')
    if manifest.get('training_pack_sha256')!=sha256_bytes(pack):
        raise RuntimeError('FRONTIER_MEMORY_TRAINING_PACK_HASH_MISMATCH')
    if manifest.get('training_bytes')!=len(pack) or len(pack)<=0:
        raise RuntimeError('FRONTIER_MEMORY_TRAINING_BYTES_MISMATCH')
    return pack.decode('utf-8',errors='replace'),manifest

def _learning_cycle_digest(registry_digest:str,keymaster_digest:str,frontier_digest:str,evaluation_contract_sha256:str)->str:
    raw=(
        'JANUS_LEARNING_CYCLE_V4_FRONTIER_MEMORY\n'
        f'registry={registry_digest}\n'
        f'keymaster={keymaster_digest}\n'
        f'frontier_memory={frontier_digest}\n'
        f'evaluation_contract={evaluation_contract_sha256}\n'
    ).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()

def build_corpus(registry:Path,out_dir:Path,max_train_bytes=None,max_holdout_bytes=300_000,keymaster_training_path:Path|None=None,keymaster_manifest_path:Path|None=None,keymaster_config_path:Path|None=None,frontier_training_path:Path|None=None,frontier_manifest_path:Path|None=None,history_manifest_path:Path|None=None,training_state_path:Path|None=None,arxiv_spine_path:Path|None=None):
    out_dir.mkdir(parents=True,exist_ok=True)
    train=[]; holdout=[]; records=[]; tb=hb=0
    train_sources=[]; adaptive_curriculum=None
    ocean_refused=[]
    registry_digest_hasher=hashlib.sha256(); source_file_count=0; source_total_bytes=0

    inventory,held_ocean_sha256=scan_ocean_source_holds(registry,iter_source_files(registry))
    for path,file_sha in inventory:
        rel=path.relative_to(registry).as_posix()
        # Both splits and any exact-byte alias inherit the existing OCEAN refusal.
        if file_sha in held_ocean_sha256:
            ocean_refused.append({'path':rel,'sha256':file_sha,'reason':'OCEAN_TRAINING_AUTHORITY_NOT_PROVEN'})
            continue
        raw=path.read_bytes()
        if sha256_bytes(raw)!=file_sha:
            raise RuntimeError('REGISTRY_SOURCE_BYTES_CHANGED_AFTER_AUTHORITY_SCAN')
        registry_digest_hasher.update(f'{rel}\0{file_sha}\0{len(raw)}\n'.encode())
        source_file_count += 1
        source_total_bytes += len(raw)
        split='holdout' if int(file_sha[:8],16)%10==0 else 'train'
        if split=='train' and max_train_bytes is None:
            train_sources.append({'path':rel,'sha256':file_sha,'bytes':len(raw)})
            continue
        text=scrub(raw.decode('utf-8',errors='replace'))
        envelope=f'\n<JANUS_REGISTRY_RECORD path={json.dumps(rel)} sha256={file_sha} authority="REGISTRY_SOURCE_REQUIRES_VERIFICATION">\n{text}\n</JANUS_REGISTRY_RECORD>\n'
        enc=envelope.encode('utf-8')
        if split=='holdout':
            remain=max_holdout_bytes-hb
            if remain<=0: continue
            enc=enc[:remain]; holdout.append(enc.decode('utf-8',errors='ignore')); hb+=len(enc)
        else:
            remain=max_train_bytes-tb
            if remain<=0: continue
            enc=enc[:remain]; train.append(enc.decode('utf-8',errors='ignore')); tb+=len(enc)
        records.append({'path':rel,'sha256':file_sha,'bytes':len(raw),'split':split})

    if max_train_bytes is None:
        previous, receipt=load_feedback(history_manifest_path,training_state_path)
        selected, selected_records, adaptive_curriculum=select_sources(registry,train_sources,out_dir,scrub,previous,receipt)
        if not selected:
            raise RuntimeError('ADAPTIVE_REGISTRY_WORKING_SET_EMPTY')
        train.append(selected)
        records.extend(selected_records)
    registry_train_text=''.join(train)
    (out_dir/'registry_train.txt').write_text(registry_train_text,encoding='utf-8')

    if (keymaster_training_path is None)!=(keymaster_manifest_path is None):
        raise RuntimeError('KEYMASTER_TRAINING_AND_MANIFEST_MUST_BE_PAIRED')
    if keymaster_training_path is None:
        keymaster_dir=out_dir.parent/'keymaster'
        collect_keymaster(keymaster_config_path or DEFAULT_KEYMASTER_CONFIG,keymaster_dir)
        keymaster_training_path=keymaster_dir/'training.txt'
        keymaster_manifest_path=keymaster_dir/'manifest.json'
    keymaster_text,keymaster_manifest=_load_keymaster(keymaster_training_path,keymaster_manifest_path)
    keymaster_bytes=len(keymaster_text.encode('utf-8'))
    train.append(keymaster_text)

    if (frontier_training_path is None)!=(frontier_manifest_path is None):
        raise RuntimeError('FRONTIER_MEMORY_TRAINING_AND_MANIFEST_MUST_BE_PAIRED')
    if frontier_training_path is None:
        default_train_exists=DEFAULT_FRONTIER_MEMORY_TRAINING.is_file()
        default_manifest_exists=DEFAULT_FRONTIER_MEMORY_MANIFEST.is_file()
        if default_train_exists != default_manifest_exists:
            raise RuntimeError('FRONTIER_MEMORY_DEFAULT_PAIR_INCOMPLETE')
        if default_train_exists:
            frontier_training_path=DEFAULT_FRONTIER_MEMORY_TRAINING
            frontier_manifest_path=DEFAULT_FRONTIER_MEMORY_MANIFEST

    frontier_text=''
    frontier_manifest=None
    if frontier_training_path is not None:
        frontier_text,frontier_manifest=_load_frontier_memory(frontier_training_path,frontier_manifest_path)
        train.append(frontier_text)

    holdout_text=''.join(holdout)
    arxiv_summary=None
    if arxiv_spine_path is not None:
        from janus_model.extensions import arxiv_learning_memory
        from janus_model.eval_contract import DEFAULT_ANCHOR
        arxiv_source=out_dir/'arxiv-primary-source.json'
        acquisition=arxiv_learning_memory.prepare_primary_snapshot(
            arxiv_spine_path,arxiv_source,allow_direct=(
                os.getenv('GITHUB_ACTIONS')=='true'
                and os.getenv('GITHUB_REPOSITORY')=='Hawkar-usls/Janus-Demiurge'
                and os.getenv('GITHUB_REF')=='refs/heads/main'))
        literature,arxiv_summary=arxiv_learning_memory.load(
            arxiv_source,holdout_text=holdout_text,
            anchor_text=DEFAULT_ANCHOR.read_text(encoding='utf-8'),sanitize=scrub,
            other_training_text=''.join(train))
        arxiv_summary['capture_mode']=acquisition
        if literature:
            arxiv_summary['training_pack_offset_bytes']=len(''.join(train).encode('utf-8'))
            train.append(literature)
    train_text=''.join(train)
    if len(train_text.encode())<50_000: raise RuntimeError('TRAIN_CORPUS_TOO_SMALL')
    if len(holdout_text.encode())<10_000: raise RuntimeError('HOLDOUT_CORPUS_TOO_SMALL')
    (out_dir/'train.txt').write_text(train_text,encoding='utf-8')
    (out_dir/'holdout.txt').write_text(holdout_text,encoding='utf-8')

    registry_source_digest=registry_digest_hasher.hexdigest()
    evaluation_contract=contract_identity()
    keymaster_digest=keymaster_manifest['contribution_sha256']
    frontier_digest=frontier_manifest['training_pack_sha256'] if frontier_manifest is not None else 'NONE'
    registry_material_digest=sha256_bytes(json.dumps({'train':sha256_bytes(registry_train_text.encode()),'holdout':sha256_bytes(holdout_text.encode())},sort_keys=True).encode())
    # Inventory provenance is separate from the *actual* training/evaluation material.
    cycle_registry_digest=registry_material_digest if adaptive_curriculum is not None else registry_source_digest
    learning_cycle_digest=_learning_cycle_digest(cycle_registry_digest,keymaster_digest,frontier_digest,evaluation_contract['contract_sha256'])
    if arxiv_summary and arxiv_summary.get('training_pack_sha256'):
        # Same metadata never creates a new source digest merely because the
        # API was queried again. Preserve existing V4 identities when held.
        learning_cycle_digest=sha256_bytes(('JANUS_LEARNING_CYCLE_V5_ARXIV_PRIMARY\n'
            +learning_cycle_digest+'\n'+arxiv_summary['training_pack_sha256']+'\n').encode())
    contributor_summary=[{
        'id':row['id'],'repository':row['repository'],'ref':row['ref'],'head_sha':row['head_sha'],
        'provenance':row['provenance'],'cohort':row['cohort'],'contributed_bytes':row['contributed_bytes'],
        'contribution_sha256':row['contribution_sha256'],'training_pack_sha256':row['training_pack_sha256'],
    } for row in keymaster_manifest['contributors']]

    frontier_summary={
        'enabled':frontier_manifest is not None,
        'schema':frontier_manifest.get('schema') if frontier_manifest else None,
        'source_repository':frontier_manifest.get('source_repository') if frontier_manifest else None,
        'source_commit':frontier_manifest.get('source_commit') if frontier_manifest else None,
        'selected_ref':frontier_manifest.get('selected_ref') if frontier_manifest else None,
        'intake_sha256':frontier_manifest.get('intake_sha256') if frontier_manifest else None,
        'training_pack_sha256':frontier_manifest.get('training_pack_sha256') if frontier_manifest else None,
        'training_bytes':len(frontier_text.encode('utf-8')) if frontier_manifest else 0,
        'included_file_count':frontier_manifest.get('included_file_count',0) if frontier_manifest else 0,
        'training_only':True if frontier_manifest else None,
        'adaptive_holdout_inclusion':False if frontier_manifest else None,
        'frozen_anchor_inclusion':False if frontier_manifest else None,
        'contribution_grants_authority':False if frontier_manifest else None,
    }

    manifest={
        'schema':'janus.model.registry_corpus.v5.keymaster8_frontier_memory',
        'source_repository':'Hawkar-usls/janus-meta-registry',
        'source_commit':_git_head(registry),
        'source_digest':learning_cycle_digest,
        'source_digest_scope':('SELECTED_REGISTRY_TRAIN_AND_HOLDOUT_PLUS_KEYMASTER8_FRONTIER_EVAL_CONTRACT' if adaptive_curriculum is not None else 'REGISTRY_MEMORY_PLUS_KEYMASTER_8_REPOS_PLUS_OPTIONAL_READ_ONLY_FRONTIER_MEMORY_PLUS_EVALUATION_CONTRACT_V4'),
        'registry_selected_material_sha256':registry_material_digest,
        'adaptive_registry_curriculum':adaptive_curriculum,
        'registry_source_digest':registry_source_digest,
        'registry_source_digest_scope':'ALL_ELIGIBLE_SOURCE_BEARING_FILES_BEFORE_WORKING_SET_SELECTION',
        'keymaster_contribution_sha256':keymaster_digest,
        'keymaster_training_pack_sha256':keymaster_manifest['training_pack_sha256'],
        'keymaster_contributor_count':REQUIRED_KEYMASTER_CONTRIBUTORS,
        'keymaster_contributors':contributor_summary,
        'keymaster_training_bytes':keymaster_bytes,
        'keymaster_training_only':True,
        'keymaster_adaptive_holdout_inclusion':False,
        'keymaster_frozen_anchor_inclusion':False,
        'keymaster_contribution_grants_authority':False,
        'keymaster_attribution_enabled':True,
        'frontier_memory':frontier_summary,
        'evaluation_contract':evaluation_contract,
        'evaluation_contract_sha256':evaluation_contract['contract_sha256'],
        'anchor_is_training_source':False,
        'source_file_count':source_file_count,
        'source_total_bytes':source_total_bytes,
        'record_count':len(records),
        'selected_record_count':len(records),
        'registry_train_bytes':len(registry_train_text.encode()),
        'train_bytes':len(train_text.encode()),
        'holdout_bytes':len(holdout_text.encode()),
        'split':'REGISTRY_HASH_HOLDOUT_PLUS_KEYMASTER8_TRAIN_ONLY_PLUS_OPTIONAL_FRONTIER_TRAIN_ONLY',
        'authority':'TRAINING_TEXT_IS_MEMORY_MATERIAL_NOT_AUTOMATIC_TRUTH',
        'eye_exclusions_enforced':True,
        'ocean_training_refused':ocean_refused,
        'records':records
    }
    if arxiv_summary is not None:
        manifest['arxiv_primary_learning']=arxiv_summary
        if arxiv_summary.get('training_pack_sha256'):
            manifest['source_digest_scope']+='__DIRECT_ARXIV_PRIMARY_TRAIN_ONLY_V5'
            manifest['split']+='__ARXIV_PRIMARY_TRAIN_ONLY'
    (out_dir/'corpus_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,sort_keys=True),encoding='utf-8')
    return manifest

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--registry',required=True); ap.add_argument('--out',required=True); ap.add_argument('--max-train-bytes',type=int,default=None,help='Explicit fixed cap only for controlled historical replay; default is adaptive'); ap.add_argument('--max-holdout-bytes',type=int,default=300_000); ap.add_argument('--keymaster-training'); ap.add_argument('--keymaster-manifest'); ap.add_argument('--keymaster-config'); ap.add_argument('--frontier-training'); ap.add_argument('--frontier-manifest'); ap.add_argument('--history-manifest'); ap.add_argument('--training-state'); ap.add_argument('--arxiv-spine')
    a=ap.parse_args(); m=build_corpus(Path(a.registry),Path(a.out),a.max_train_bytes,a.max_holdout_bytes,Path(a.keymaster_training) if a.keymaster_training else None,Path(a.keymaster_manifest) if a.keymaster_manifest else None,Path(a.keymaster_config) if a.keymaster_config else None,Path(a.frontier_training) if a.frontier_training else None,Path(a.frontier_manifest) if a.frontier_manifest else None,Path(a.history_manifest) if a.history_manifest else None,Path(a.training_state) if a.training_state else None,Path(a.arxiv_spine) if a.arxiv_spine else None)
    keys=('source_commit','source_digest','registry_source_digest','keymaster_contribution_sha256','keymaster_contributor_count','keymaster_training_bytes','evaluation_contract_sha256','source_file_count','source_total_bytes','selected_record_count','registry_train_bytes','train_bytes','holdout_bytes')
    summary={k:m[k] for k in keys}; summary['frontier_memory']=m['frontier_memory']; summary['arxiv_primary_learning']=m.get('arxiv_primary_learning'); policy=m.get('adaptive_registry_curriculum'); summary['adaptive_registry_curriculum']={k:v for k,v in policy.items() if k not in ('known_sha256','coverage')} if policy else None; print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
