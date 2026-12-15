"""Research-only read-only reconstruction from an independently supplied event and Git history.

The caller must obtain the event, run context and artifact from trusted platform
records. This module checks consistency, not signatures or platform attestation.
Never invokes push, checkout, learning, or changes a ref.
"""
import json
import subprocess
from tools.beacon_atomic_cas import DIR, FILES, hashes, git
from tools.beacon_causal_trace import identity, build, confirm
from tools.beacon_external_receiver import check, seal

def committed_bundle(repo, commit):
    return {k: subprocess.check_output(["git","-C",str(repo),"show",
                                        commit+":"+DIR+k]) for k in FILES}

def recover(repo, ref, trace, manifest, *, event, payload, repository,
            branch_ref, flags, ctx):
    """Recover against a pinned trusted ref; refuse missing or mismatched proof."""
    t=check(trace)
    wake=identity(event,payload,repository,branch_ref,flags,ctx)
    if wake["child"]["event"]!="workflow_run":
        raise ValueError("NOT_AUTONOMOUS_EVENT")
    if t["wake"]!=wake:
        raise ValueError("FALSE_PROVENANCE")
    parent=t["state_parent"]
    if set(manifest)!={"schema","parent","before","after","run"} or manifest["schema"]!="janus.beacon.cas.v1":
        raise ValueError("MANIFEST")
    # Select only the immediate first-parent child on the supplied history.
    chain=git(repo,"rev-list","--first-parent",ref).splitlines()
    if parent not in chain:
        raise ValueError("PARENT_NOT_REACHABLE")
    idx=chain.index(parent)
    if idx==0:
        raise ValueError("PUBLISH_NOT_FOUND")
    child=chain[idx-1]
    parents=git(repo,"rev-list","--parents","-n","1",child).split()[1:]
    if parents!=[parent]:
        raise ValueError("COMMIT_PARENT")
    changed=set(git(repo,"diff-tree","--no-commit-id","--name-only","-r",child).splitlines())
    if not changed or not changed <= {DIR+k for k in FILES}:
        raise ValueError("PATH_SCOPE")
    before=committed_bundle(repo,parent)
    after=committed_bundle(repo,child)
    if hashes(before)!=manifest["before"] or hashes(after)!=manifest["after"]:
        raise ValueError("BUNDLE_HASH")
    rebuilt=build(wake,before,after,manifest,parent,ctx)
    if rebuilt!=trace or rebuilt["decision"]!="CANDIDATE":
        raise ValueError("TRACE_MISMATCH")
    receipt=confirm(trace,child,parents,after,manifest)
    return seal({"schema":"janus.beacon.causal.recovered.v1",
                 "decision":"RECOVERED_CONDITIONAL_ON_TRUSTED_INPUT",
                 "proof":receipt,"history_tip":chain[0],
                 "external_attestation":False,"production":False})
