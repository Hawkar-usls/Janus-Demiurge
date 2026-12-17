"""R3H prospective recovery policy, conditioned only on observed real training receipts.
Historical R3F failures are an audit reference, never injected as new training events.
"""
import math
ARMS=("NO_CHAOS_R3D_BASELINE","ADAPTIVE_RECOVERY","HEREDITARY_RECOVERY")
BASE_LR=1.5e-6
def decision(history,arm):
    if arm not in ARMS:raise ValueError("UNKNOWN_ARM")
    streak=0;events=0;success=[];triggers=[]
    for i,row in enumerate(history,1):
        if not isinstance(row,dict) or set(row)!={"joint_committed","fit_score"}:raise ValueError("TRAIN_FIT_ONLY")
        if type(row["joint_committed"]) is not bool or type(row["fit_score"]) not in (int,float) or not math.isfinite(row["fit_score"]):raise ValueError("INVALID_RECEIPT")
        if row["joint_committed"]:success.append(row["fit_score"]);streak=0
        else:streak+=1
        if streak==3 and events<2 and arm!="NO_CHAOS_R3D_BASELINE":
            events+=1
            progress=max(0.,success[0]-min(success)) if success else 0.
            # HEREDITARY uses inherited AdamW state via the existing R3D
            # transactional trainer; it does NOT reset or synthesize moments.
            factor=(.875 if progress>0 else .75) if arm=="ADAPTIVE_RECOVERY" else (.9375 if progress>0 else .875)
            triggers.append({"after_proposal":i,"next_proposal":i+1,"event":events,"prior_successes":len(success),"progress":progress,"factor":factor})
            streak=0
    factor=triggers[-1]["factor"] if triggers and triggers[-1]["next_proposal"]==len(history)+1 else 1.
    return {"next_proposal":len(history)+1,"factor":factor,"lr":BASE_LR*factor,"events":events,"triggers":triggers}
def selftest():
    h=[{"joint_committed":True,"fit_score":1.},{"joint_committed":True,"fit_score":.9}]+[{"joint_committed":False,"fit_score":1.} for _ in range(3)]
    assert decision(h,ARMS[1])["factor"]==.875
    assert decision(h,ARMS[2])["factor"]==.9375
    assert decision(h,ARMS[0])["events"]==0
    try:decision([{"joint_committed":False,"fit_score":1.,"heldout":0}],ARMS[1])
    except ValueError:pass
    else:raise AssertionError("LEAK")
    print("R3H_RECOVERY_SELFTEST_PASS")
if __name__=="__main__":selftest()
