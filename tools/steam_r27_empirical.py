"""Historical academic cohort benchmark. Aggregate evaluation only.
No model serialization, account scores, identifiers, or deployment.
"""
import csv,io,collections,math
from tools.steam_r27_schema import EXPECTED_SHA
def evaluate(z,sha):
    if sha!=EXPECTED_SHA:return {"status":"HOLD_SOURCE_DRIFT"}
    import numpy as np
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, balanced_accuracy_score,precision_score,recall_score
    from sklearn.ensemble import RandomForestClassifier
    # Predeclared low-dimensional measurement families. Exclude IP, actor,
    # account, economy, and graph features with unresolved cross-split linkage.
    columns=("Login_day_count","Logout_day_count","Playtime","Login_count","Max_level")
    tables=[f for f in z.infolist() if f.filename.endswith("/(after) Player information features.csv")]
    if len(tables)!=1:return {"status":"HOLD_TABLE"}
    with z.open(tables[0]) as f:
        reader=csv.DictReader(io.TextIOWrapper(f,encoding="utf-8-sig"))
        if not set(("Actor","A_Acc","Type",*columns))<=set(reader.fieldnames or []):return {"status":"HOLD_SCHEMA"}
        rows=list(reader)
    counts=collections.Counter(r["Type"].strip().lower() for r in rows)
    allowed={"bot","human","normal"}
    safe_counts={k:v for k,v in counts.items() if k in allowed or k in ("0","1")}
    other=sum(v for k,v in counts.items() if k not in safe_counts)
    if set(counts) not in ({"bot","human"},{"bot","normal"}) or counts.get("bot")!=7702 or len(rows)!=49739:return {"status":"HOLD_LABEL_SEMANTICS","label_counts":safe_counts,"other":other,"rows":len(rows)}
    if len({r["Actor"] for r in rows})!=len(rows) or any(not r["Actor"].strip() or not r["A_Acc"].strip() for r in rows):return {"status":"HOLD_ID_SCHEMA"}
    def number(v):
        try:
            x=float(v)
            return x if math.isfinite(x) and x>=0 else float("nan")
        except (ValueError,TypeError):return float("nan")
    X=np.asarray([[number(r[c]) for c in columns] for r in rows])
    y=np.asarray([int(r["Type"].strip().lower()=="bot") for r in rows])
    groups=np.asarray([r["A_Acc"] for r in rows])
    if np.any(np.mean(np.isfinite(X),axis=0)<.8):return {"status":"HOLD_FEATURE_COVERAGE"}
    train,test=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=271206).split(X,y,groups))
    if set(groups[train])&set(groups[test]) or len(set(y[train]))<2 or len(set(y[test]))<2:return {"status":"HOLD_SPLIT"}
    def metrics(pred):
        tn,fp,fn,tp=confusion_matrix(y[test],pred,labels=[0,1]).ravel()
        return {"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),"balanced_accuracy":round(float(balanced_accuracy_score(y[test],pred)),5),"precision":round(float(precision_score(y[test],pred,zero_division=0)),5),"recall":round(float(recall_score(y[test],pred,zero_division=0)),5)}
    models={"logistic":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(max_iter=1000,random_state=27)),"random_forest":make_pipeline(SimpleImputer(strategy="median"),RandomForestClassifier(n_estimators=80,max_depth=10,min_samples_leaf=10,n_jobs=2,random_state=27))}
    result={"all_unflagged_baseline":metrics(np.zeros(len(test),dtype=int))}
    for name,m in models.items():
        m.fit(X[train],y[train]);result[name]=metrics(m.predict(X[test]))
    return {"status":"HISTORICAL_GROUPED_BENCHMARK_PASS","rows":len(rows),"accounts":len(set(groups)),"label_counts":safe_counts,"train_n":len(train),"test_n":len(test),"train_accounts":len(set(groups[train])),"test_accounts":len(set(groups[test])),"group_overlap":0,"metrics":result,"features":len(columns),"test_bot_count":int(y[test].sum()),"label_scope":"publisher flagged versus unflagged; not guaranteed human","transfer_validated":False,"models_exported":False,"temporal_holdout":False}
