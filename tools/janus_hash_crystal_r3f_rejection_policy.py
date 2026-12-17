"""R3F rejection-aware bounded research intervention, training receipts only.
An intervention is scheduled for the NEXT proposal after 3 consecutive joint
rejections; no heldout data, no automatic G67 promotion.
"""
import hashlib, math
ARMS=("NO_CHAOS_R3D_BASELINE","BOUNDED_CHAOS","SHAM_PERTURBATION")
SEED="R3F-FROZEN-REJECTION-AWARE-671319"
BASE_LR=1.5e-6
def decision(history,arm,seed=SEED):
    if arm not in ARMS or not isinstance(seed,str) or len(seed)<16: raise ValueError("ARM_OR_SEED")
    streak=0;events=0;triggers=[]
    for i,row in enumerate(history,1):
        if not isinstance(row,dict) or set(row)!={"joint_committed","fit_score"}:raise ValueError("TRAIN_FIT_ONLY")
        if type(row["joint_committed"]) is not bool or not isinstance(row["fit_score"],(int,float)) or not math.isfinite(row["fit_score"]):raise ValueError("INVALID_TRAIN_RECEIPT")
        streak=0 if row["joint_committed"] else streak+1
        if streak>=3 and events<2 and arm!="NO_CHAOS_R3D_BASELINE":
            events+=1
            digest=hashlib.sha256(f"{seed}:{i+1}:{events}".encode()).digest()
            factor=1+(.25 if digest[0]&1 else -.25) if arm=="BOUNDED_CHAOS" else 1.
            triggers.append({"after_proposal":i,"next_proposal":i+1,"event":events,"rejection_streak":streak,"factor":factor})
            streak=0 # do not retrigger on same rejection streak
    factor=triggers[-1]["factor"] if triggers and triggers[-1]["next_proposal"]==len(history)+1 else 1.
    return {"next_proposal":len(history)+1,"factor":factor,"lr":BASE_LR*factor,"events":events,"triggers":triggers,"current_rejection_streak":streak}
def selftest():
    h=[{"joint_committed":False,"fit_score":1.} for _ in range(6)]
    a=decision(h[:3],ARMS[1]);b=decision(h[:3],ARMS[2]);c=decision(h[:3],ARMS[0])
    assert a["factor"] in (.75,1.25) and b["factor"]==c["factor"]==1.
    assert a["triggers"][0]["next_proposal"]==4 and b["triggers"][0]["next_proposal"]==4
    assert decision(h,ARMS[1])["events"]==2
    try:decision([{"joint_committed":False,"fit_score":1.,"heldout":0}],ARMS[1])
    except ValueError:pass
    else:raise AssertionError("HELDOUT_LEAK")
    print("R3F_REJECTION_AWARE_SELFTEST_PASS")
if __name__=="__main__":selftest()
