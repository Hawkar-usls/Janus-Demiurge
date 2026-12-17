"""R3G adaptive recovery from real training-fit transaction history only.
Precommitted research policy. SURVIVE transaction rollback remains authoritative.
No heldout access, no optimizer reset, no promotion of G66.
"""
import math
ARMS=("NO_CHAOS_R3D_BASELINE","ADAPTIVE_RECOVERY","SHAM_RECOVERY")
BASE_LR=1.5e-6
def decision(history,arm):
    if arm not in ARMS: raise ValueError("UNKNOWN_ARM")
    streak=0; events=0; triggers=[]; successful=[]
    for i,row in enumerate(history,1):
        if not isinstance(row,dict) or set(row)!={"joint_committed","fit_score"}:raise ValueError("TRAIN_FIT_ONLY")
        if type(row["joint_committed"]) is not bool or type(row["fit_score"]) not in (int,float) or not math.isfinite(row["fit_score"]):raise ValueError("INVALID_TRAIN_RECEIPT")
        if row["joint_committed"]:
            successful.append(row["fit_score"]);streak=0
        else:streak+=1
        if streak==3 and events<2 and arm!="NO_CHAOS_R3D_BASELINE":
            events+=1
            # Deterministic protective reduction. Successful training-fit
            # history controls magnitude, never held-out examination scores.
            improvement=max(0.,successful[0]-min(successful)) if successful else 0.
            factor=(0.75 if improvement<=0 else 0.875) if arm=="ADAPTIVE_RECOVERY" else 1.
            triggers.append({"after_proposal":i,"next_proposal":i+1,"event":events,"fit_improvement":improvement,"factor":factor})
            streak=0
    factor=triggers[-1]["factor"] if triggers and triggers[-1]["next_proposal"]==len(history)+1 else 1.
    return {"next_proposal":len(history)+1,"factor":factor,"lr":BASE_LR*factor,"events":events,"triggers":triggers}
def selftest():
    h=[{"joint_committed":True,"fit_score":1.},{"joint_committed":True,"fit_score":.9}]+[{"joint_committed":False,"fit_score":1.} for _ in range(3)]
    assert decision(h,ARMS[1])["factor"]==.875
    assert decision(h,ARMS[2])["factor"]==1.
    assert decision(h,ARMS[0])["events"]==0
    try:decision([{"joint_committed":False,"fit_score":1.,"heldout":0}],ARMS[1])
    except ValueError:pass
    else:raise AssertionError("HELDOUT_LEAK")
    print("R3G_ADAPTIVE_RECOVERY_SELFTEST_PASS")
if __name__=="__main__":selftest()
