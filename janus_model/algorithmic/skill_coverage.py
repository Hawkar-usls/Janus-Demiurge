"""Bounded skill coverage materializer template: exact DP vs greedy control."""
from janus_model.algorithmic.rashomon import resolve
def inputs(required,agents,budget):
    if type(budget) is not int or not 0<=budget<=10000 or not isinstance(required,list) or not 1<=len(required)<=12 or len(set(required))!=len(required) or not all(isinstance(x,str) and x for x in required) or not isinstance(agents,list) or len(agents)>32:raise ValueError("scope")
    ids=set();m={s:1<<i for i,s in enumerate(required)};rows=[]
    for a in agents:
        i,c,s=a["id"],a["cost"],a["skills"]
        if not isinstance(i,str) or not i or i in ids or type(c) is not int or c<1 or not isinstance(s,list) or not all(isinstance(x,str) for x in s):raise ValueError("agent")
        ids.add(i);mask=0
        for skill in s:mask|=m.get(skill,0)
        rows.append((i,c,mask))
    return (1<<len(required))-1,sorted(rows)
def exact(required,agents,budget):
    target,rows=inputs(required,agents,budget);dp={0:(0,())}
    for i,c,mask in rows:
        for old,(cost,team) in list(dp.items()):
            new=old|mask;candidate=(cost+c,team+(i,))
            if candidate[0]<=budget and (new not in dp or candidate<dp[new]):dp[new]=candidate
    if target not in dp:return {"status":"HOLD","team":[],"cost":0}
    cost,team=dp[target];return {"status":"COVERED","team":list(team),"cost":cost}
def greedy(required,agents,budget):
    target,rows=inputs(required,agents,budget);covered=cost=0;team=[]
    while covered!=target:
        choices=[(i,c,m) for i,c,m in rows if i not in team and c+cost<=budget and m&~covered]
        if not choices:return {"status":"HOLD","team":[],"cost":0}
        i,c,m=min(choices,key=lambda x:(-((x[2]&~covered).bit_count()/x[1]),x[0]));team.append(i);cost+=c;covered|=m
    return {"status":"COVERED","team":team,"cost":cost}
def synthesize(required,agents,budget,reports):
    # RASHOMON verifies the decision input before the coverage solver routes a team.
    r=resolve(reports)
    if r["status"]!="SUPPORTED_CANDIDATE" or r["value"]!="dispatch":return {"status":"HOLD","reason":"RASHOMON_UNRESOLVED"}
    return exact(required,agents,budget)
