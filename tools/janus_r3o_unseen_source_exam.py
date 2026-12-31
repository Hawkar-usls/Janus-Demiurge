"""R3O: post-freeze unseen-source acquisition exam for R3N7 candidates.

Uses real registry inventory rows excluded from every frozen train/heldout split.
No training, no synthetic data, no G66 mutation, no MAAT changes, no promotion.
"""
import json,torch
from tools import janus_hash_crystal_matched_r1 as h
from tools import registry_assimilation_r1 as r1
from tools import registry_assimilation_continuation_r2 as r2
from janus_model import train_registry as n
from janus_model.extensions import generation67_proof as g67


@torch.no_grad()
def token_gap(model,x,y,limit=12):
    """Read-only paired free/teacher-forced trace on a fixed answer prefix."""
    model.eval()
    prefix=x[0,:int((y[0]==-100).sum())+1].tolist()
    target=y[0][y[0]!=-100].tolist()
    h.NEED(bool(prefix) and bool(target),"R3P_NONEMPTY_SOURCE")
    free_context=list(prefix)
    teacher_context=list(prefix)
    trace=[]
    for i,truth in enumerate(target[:limit]):
        fc=torch.tensor(free_context[-model.config.context_length:],dtype=torch.long)[None,:]
        tc=torch.tensor(teacher_context[-model.config.context_length:],dtype=torch.long)[None,:]
        free_logits,_=model(fc)
        teacher_logits,_=model(tc)
        free_scores=free_logits[0,-1].float()
        teacher_scores=teacher_logits[0,-1].float()
        free_pred=int(free_scores.argmax())
        teacher_pred=int(teacher_scores.argmax())
        logp=torch.log_softmax(teacher_scores,dim=-1)
        trace.append({"position":i,"free_correct":free_pred==truth,
          "teacher_top1_correct":teacher_pred==truth,
          "teacher_truth_rank":int((teacher_scores>teacher_scores[truth]).sum())+1,
          "teacher_truth_nll":float(-logp[truth]),
          "teacher_truth_probability":float(logp[truth].exp()),
          "free_prefix_matches_truth":free_context==teacher_context})
        if i==0:
            top=torch.topk(teacher_scores,k=min(10,teacher_scores.numel()))
            trace[-1]["first_token_distribution"]={
              "truth_token_id":int(truth),
              "truth_logit":float(teacher_scores[truth]),
              "truth_probability":float(logp[truth].exp()),
              "truth_rank":int((teacher_scores>teacher_scores[truth]).sum())+1,
              "top1_margin_to_truth":float(teacher_scores.max()-teacher_scores[truth]),
              "top10":[{"token_id":int(t),"logit":float(v),
                "probability":float(logp[int(t)].exp())}
                for v,t in zip(top.values.tolist(),top.indices.tolist())]}
        free_context.append(free_pred)
        teacher_context.append(truth)
    return {"evaluated_tokens":len(trace),"answer_tokens":len(target),
      "first_divergence":next((z["position"] for z in trace if not z["free_correct"]),None),
      "teacher_top1_count":sum(z["teacher_top1_correct"] for z in trace),
      "free_top1_count":sum(z["free_correct"] for z in trace),
      "trace":trace}

@torch.no_grad()
def format_isolation(model,x,y,limit=12):
    """Read-only intervention: compare greedy suffix with first truth byte forced."""
    model.eval()
    prefix=x[0,:int((y[0]==-100).sum())+1].tolist()
    target=y[0][y[0]!=-100].tolist()
    h.NEED(bool(prefix) and len(target)>1,"R3R_NONEMPTY_SUFFIX")
    h.NEED(target[0]==34,"R3R_EXPECTED_OPENING_QUOTE")
    def rollout(seed):
        context=list(seed)
        predictions=[]
        for _ in range(min(limit,len(target))-(len(seed)-len(prefix))):
            ctx=torch.tensor(context[-model.config.context_length:],dtype=torch.long)[None,:]
            logits,_=model(ctx)
            pred=int(logits[0,-1].argmax())
            predictions.append(pred)
            context.append(pred)
        return predictions
    free=rollout(prefix)
    forced=rollout(prefix+[34])
    suffix=target[1:1+len(forced)]
    free_suffix=free[1:1+len(suffix)]
    return {"source_first_token_id":target[0],"intervention":"FORCE_GROUND_TRUTH_OPENING_QUOTE_ONLY",
      "evaluated_suffix_tokens":len(suffix),
      "free_first_token_id":free[0],
      "free_suffix_correct":sum(a==b for a,b in zip(free_suffix,suffix)),
      "forced_suffix_correct":sum(a==b for a,b in zip(forced,suffix)),
      "free_suffix_exact":free_suffix==suffix,
      "forced_suffix_exact":forced==suffix,
      "forced_first_suffix_divergence":next((i+2 for i,(a,b) in enumerate(zip(forced,suffix)) if a!=b),None),
      "forced_suffix_prediction_token_ids":forced,
      "free_suffix_prediction_token_ids":free_suffix,
      "expected_suffix_token_ids":suffix}

def main():
    h.scope()
    q=h.validate_plan()
    receipt=h.sealed(h.OUT/"r3n7-training.json")
    exam=h.sealed(h.OUT/"r3n7-exam.json")
    h.NEED(receipt["plan"]==q["sha256"] and exam["plan"]==q["sha256"],"R3O_PLAN_BIND")
    h.NEED(receipt["equal_accepted_steps"] and receipt["production_authority"] is False,"R3O_TRAIN_BIND")
    rows,_=r2.inventory()
    frozen={v["sha256"] for split in q["split"].values() if isinstance(split,list) for v in split if isinstance(v,dict) and isinstance(v.get("sha256"),str)}
    unseen=[]
    for sha,row in sorted(rows.items()):
        if sha in frozen or row.get("fact") is None:
            continue
        try:
            pair=r1.fact_pair(row)
            if pair is not None and len(pair)>=2 and all(
                (v.numel()>0 if isinstance(v,torch.Tensor) else bool(v)) for v in pair[:2]
            ):
                # A full fact must fit G66; tail-cropping can erase its prompt.
                if len(row["fact"][0]+row["fact"][1])-1 <= 128:
                    unseen.append(row)
        except (KeyError,TypeError,ValueError):
            continue
    # Keep the exam bounded and deterministic. Sources are real inventory records
    # absent from the complete frozen train/protected/semantic split.
    unseen=unseen[:32]
    if len(unseen)<8:
        result={"schema":"janus.r3o.unseen.source.exam.v1","plan":q["sha256"],
          "candidate_receipt":receipt["sha256"],"frozen_split_excluded":True,
          "unseen_source_count":len(unseen),"status":"HOLD_INSUFFICIENT_DISJOINT_REAL_SOURCES",
          "production_authority":False,"g66_unchanged":True,"formal_maat_five_axis_pass":False}
        h.save(h.OUT/"r3o-unseen-source-exam.json",result)
        print("R3O_UNSEEN_SOURCE_EXAM",json.dumps(result,sort_keys=True),flush=True)
        return
    parent,_,_=h.recover_parent()
    parent.eval()
    old=parent.config.context_length
    # Evaluate intact real prompts and answers, with identical shared context.
    batches=[r1.fact_pair(z) for z in unseen]
    h.NEED(all(x.shape[1]<=old and bool((y==-100).any()) and bool((y!=-100).any())
        for x,y,_ in batches),"R3O_INTACT_SHARED_CONTEXT")
    oldfree=[h.greedy(parent,x,y) for x,y,_ in batches]
    held=[r2.at(z,0,old) for z in h.inputs(q)[2]]
    ag=torch.Generator().manual_seed(int(g67.load_protocol()["frozen_contracts"].get("anchor_seed",1366)))
    stream=n.tokens(n.DEFAULT_ANCHOR)
    anchor=[n.batch_from(stream,8,old,ag) for _ in range(24)]
    before=r1.measure(parent,held,batches,anchor)
    outcomes={}
    for arm in ("CONTROL","COMPETITIVE"):
        info=receipt["arms"][arm]
        model,_=n.load_checkpoint(h.OUT/("R3N7_"+arm)/"candidate.pt",expected_sha256=info["sha256"])
        model.eval()
        after=r1.measure(model,held,batches,anchor)
        free=[h.greedy(model,x,y) for x,y,_ in batches]
        regress={k:after["protected_groups"][k]/v-1 for k,v in before["protected_groups"].items()}
        anchor_delta=after["anchor_nll"]/before["anchor_nll"]-1
        retained=all(v<=h.RISK for v in regress.values()) and anchor_delta<=h.RISK
        new=sum(not b and a for b,a in zip(oldfree,free))
        outcomes[arm]={"new_unseen_free_exact":new,"unseen_free_exact":sum(free),
          "baseline_unseen_free_exact":sum(oldfree),"retention_pass":retained,
          "anchor_regression":anchor_delta,"protected_regressions":regress,
          "semantic_nll_gain":1-after["semantic_nll"]/before["semantic_nll"]}
    # Predeclared fixed subset: first eight SHA-sorted disjoint sources, first 12
    # answer tokens. Diagnostic only; never select/train on closed answers.
    diagnostics=[]
    diagnostic_models={"G66":parent}
    for arm in ("CONTROL","COMPETITIVE"):
        info=receipt["arms"][arm]
        diagnostic_models[arm],_=n.load_checkpoint(
            h.OUT/("R3N7_"+arm)/"candidate.pt",expected_sha256=info["sha256"])
    for i,(x,y,_) in enumerate(batches[:8]):
        diagnostics.append({"source_sha256":unseen[i]["sha256"],
          "arms":{arm:token_gap(model,x,y) for arm,model in diagnostic_models.items()}})
    # R3R: freeze same eight sources; isolate first-byte format intervention.
    format_rows=[]
    for i,(x,y,_) in enumerate(batches[:8]):
        format_rows.append({"source_sha256":unseen[i]["sha256"],
          "arms":{arm:format_isolation(model,x,y) for arm,model in diagnostic_models.items()}})
    format_summary={}
    for arm in diagnostic_models:
        z=[row["arms"][arm] for row in format_rows]
        format_summary[arm]={"sources":len(z),
          "free_suffix_exact":sum(v["free_suffix_exact"] for v in z),
          "forced_suffix_exact":sum(v["forced_suffix_exact"] for v in z),
          "free_suffix_correct_tokens":sum(v["free_suffix_correct"] for v in z),
          "forced_suffix_correct_tokens":sum(v["forced_suffix_correct"] for v in z),
          "evaluated_suffix_tokens":sum(v["evaluated_suffix_tokens"] for v in z),
          "forced_first_suffix_divergences":[v["forced_first_suffix_divergence"] for v in z]}
    # R3Q: fixed-source first-token rank and margin shifts relative to G66.
    first_token_changes={}
    for arm in ("CONTROL","COMPETITIVE"):
        comparisons=[]
        for row in diagnostics:
            baseline=row["arms"]["G66"]["trace"][0]["first_token_distribution"]
            candidate=row["arms"][arm]["trace"][0]["first_token_distribution"]
            comparisons.append({"source_sha256":row["source_sha256"],
              "baseline_rank":baseline["truth_rank"],
              "candidate_rank":candidate["truth_rank"],
              "rank_improvement":baseline["truth_rank"]-candidate["truth_rank"],
              "truth_probability_delta":candidate["truth_probability"]-baseline["truth_probability"],
              "top1_margin_improvement":baseline["top1_margin_to_truth"]-candidate["top1_margin_to_truth"],
              "baseline_top1_token_id":baseline["top10"][0]["token_id"],
              "candidate_top1_token_id":candidate["top10"][0]["token_id"]})
        first_token_changes[arm]={"rows":comparisons,
          "rank_improved":sum(z["rank_improvement"]>0 for z in comparisons),
          "rank_worsened":sum(z["rank_improvement"]<0 for z in comparisons),
          "rank_unchanged":sum(z["rank_improvement"]==0 for z in comparisons),
          "top1_changed":sum(z["baseline_top1_token_id"]!=z["candidate_top1_token_id"] for z in comparisons),
          "mean_truth_probability_delta":sum(z["truth_probability_delta"] for z in comparisons)/len(comparisons),
          "mean_top1_margin_improvement":sum(z["top1_margin_improvement"] for z in comparisons)/len(comparisons)}
    diagnostic_summary={}
    for arm in diagnostic_models:
        samples=[row["arms"][arm] for row in diagnostics]
        diagnostic_summary[arm]={"sources":len(samples),
          "evaluated_tokens":sum(s["evaluated_tokens"] for s in samples),
          "teacher_top1_count":sum(s["teacher_top1_count"] for s in samples),
          "free_top1_count":sum(s["free_top1_count"] for s in samples),
          "first_token_correct":sum(s["trace"][0]["free_correct"] for s in samples),
          "mean_teacher_truth_nll":sum(z["teacher_truth_nll"] for s in samples
             for z in s["trace"])/sum(s["evaluated_tokens"] for s in samples)}
    valid=receipt["equal_accepted_steps"] and outcomes["COMPETITIVE"]["retention_pass"] and outcomes["COMPETITIVE"]["new_unseen_free_exact"]>0
    result={"schema":"janus.r3o.unseen.source.exam.v1","plan":q["sha256"],
      "candidate_receipt":receipt["sha256"],"r3n7_prior_exam":exam["sha256"],
      "unseen_source_count":len(unseen),"unseen_source_sha256":[z["sha256"] for z in unseen],
      "frozen_split_excluded":True,"training_modified":False,"outcomes":outcomes,
      "r3p_token_gap_diagnostic":{"scope":"FIRST_8_SHA_SORTED_UNSEEN_SOURCES_FIRST_12_ANSWER_TOKENS",
         "rows":diagnostics,"summary":diagnostic_summary,"diagnostic_only":True},
      "r3q_first_token_distribution":{"scope":"SAME_FROZEN_8_REAL_UNSEEN_SOURCES",
        "top_k":10,"comparisons_to_g66":first_token_changes,"diagnostic_only":True},
      "r3r_first_token_format_isolation":{"scope":"SAME_FROZEN_8_REAL_UNSEEN_SOURCES",
        "forced_token_id":34,"rows":format_rows,"summary":format_summary,"diagnostic_only":True},
      "formal_maat_five_axis_pass":False,"production_authority":False,"g66_unchanged":True,
      "status":"RESEARCH_ACQUISITION_CANDIDATE__FORMAL_MAAT_HOLD" if valid else "HOLD_NO_UNSEEN_ACQUISITION"}
    h.save(h.OUT/"r3o-unseen-source-exam.json",result)
    print("R3R_FIRST_TOKEN_FORMAT_ISOLATION",json.dumps(format_summary,sort_keys=True),flush=True)
    print("R3Q_FIRST_TOKEN_DISTRIBUTION",json.dumps({arm:{k:v for k,v in data.items() if k!="rows"} for arm,data in first_token_changes.items()},sort_keys=True),flush=True)
    print("R3O_UNSEEN_SOURCE_EXAM",json.dumps({"unseen_source_count":len(unseen),"outcomes":outcomes,"status":result["status"]},sort_keys=True),flush=True)
if __name__=="__main__":main()
