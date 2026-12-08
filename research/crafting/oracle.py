"""Integer DAG oracle for synthetic crafting. Never imported by inference runtime."""
from collections import defaultdict
from itertools import product
from math import prod
def integer(n,minimum=0):
    if type(n) is not int or n<minimum:raise ValueError("invalid integer")
    return n
def validate(recipes,roots,stock,prices):
    ids=set()
    for r in recipes:
        if not r["name"] or r["id"] in ids or not r["ingredients"]:raise ValueError("recipe identity")
        ids.add(r["id"]);integer(r["yield"],1);integer(r["mp"])
        for q in r["ingredients"].values():integer(q,1)
    for mapping in (roots,stock,prices):
        for k,v in mapping.items():
            if not k:raise ValueError("empty name")
            integer(v)
    if not roots or not any(roots.values()):raise ValueError("empty goal")
def solve_fixed(chosen,roots,stock,prices):
    order=[];seen=set();active=set()
    def dfs(name):
        if name in active:raise ValueError("cycle")
        if name in seen:return
        active.add(name)
        if name in chosen:
            for child in sorted(chosen[name]["ingredients"]):dfs(child)
        active.remove(name);seen.add(name);order.append(name)
    for name in sorted(roots):dfs(name)
    demand=defaultdict(int,roots);clicks={};buy={};used={};surplus={};mp=0
    for name in reversed(order):
        raw=demand[name];have=min(raw,stock.get(name,0));need=raw-have;used[name]=have
        if name in chosen:
            r=chosen[name];count=(need+r["yield"]-1)//r["yield"]
            clicks[name]=count;surplus[name]=count*r["yield"]-need;mp+=count*r["mp"]
            for ing,q in r["ingredients"].items():demand[ing]+=count*q
        else:
            buy[name]=need
    unknown=sorted(k for k,v in buy.items() if v and k not in prices)
    return {"demand":dict(demand),"clicks":clicks,"buy":buy,"stock_used":used,"surplus":surplus,
            "mp":mp,"operations":sum(clicks.values()),"cost":None if unknown else sum(v*prices.get(k,0) for k,v in buy.items()),
            "unknown_prices":unknown,"execution_order":order,"recipe_ids":{k:chosen[k]["id"] for k in clicks}}
def solve(recipes,roots,stock,prices,max_combinations=4096):
    validate(recipes,roots,stock,prices)
    options=defaultdict(list)
    for r in recipes:options[r["name"]].append(r)
    # Only alternatives reachable from goals; one recipe per output for entire plan.
    reachable=set();todo=list(roots)
    while todo:
        k=todo.pop()
        if k in reachable:continue
        reachable.add(k)
        for r in options.get(k,[]):todo.extend(r["ingredients"])
    names=sorted(k for k in reachable if k in options)
    if prod(len(options[k]) for k in names)>max_combinations:raise ValueError("alternative budget exceeded")
    best=None;key=None
    for picks in product(*(options[k] for k in names)):
        try:plan=solve_fixed(dict(zip(names,picks)),roots,stock,prices)
        except ValueError as ex:
            if str(ex)=="cycle":continue
            raise
        score=(plan["cost"] is None,plan["cost"] or 0,plan["mp"],plan["operations"],tuple(r["id"] for r in picks))
        if key is None or score<key:best,key=plan,score
    if best is None:raise ValueError("no acyclic plan")
    return best
def replay(recipes,roots,stock,plan):
    # Independent execution accounting: consume inputs before producing outputs.
    balance=defaultdict(int,stock);byid={r["id"]:r for r in recipes}
    for k,q in plan["buy"].items():balance[k]+=integer(q)
    for k in plan["execution_order"]:
        if k not in plan["clicks"]:continue
        r=byid[plan["recipe_ids"][k]];c=integer(plan["clicks"][k])
        for child,q in r["ingredients"].items():
            balance[child]-=c*q
            if balance[child]<0:return False
        balance[k]+=c*r["yield"]
    return all(balance[k]>=q for k,q in roots.items())
def tests(catalog):
    recipes=catalog["recipes"];prices=catalog["prices"]
    p=solve(recipes,{"Crafted Leather":5},{},prices)
    assert p["buy"]=={"Coal":20,"Thread":25,"Varnish":10,"Iron Ore":10,"Animal Skin":120}
    assert (p["cost"],p["mp"],p["operations"])==(51500,440,28)
    assert replay(recipes,{"Crafted Leather":5},{},p)
    q=solve(recipes,{"Crafted Leather":5},{"Cord":20},prices)
    assert (q["cost"],q["mp"],q["operations"])==(40000,400,25)
    assert replay(recipes,{"Crafted Leather":5},{"Cord":20},q)
    # Shared ingredient inventory is used once across roots.
    p=solve(recipes,{"Cord":20,"Crafted Leather":5},{"Cord":20},prices)
    assert p["clicks"]["Cord"]==1 and p["stock_used"]["Cord"]==20
    assert replay(recipes,{"Cord":20,"Crafted Leather":5},{"Cord":20},p)
    def r(name,i,ings,y=1,mp=1):return {"name":name,"id":i,"ingredients":ings,"yield":y,"mp":mp}
    alt=[r("X","x1",{"Y":1}),r("X","x2",{"Z":2}),r("Y","y",{"X":1})]
    assert solve(alt,{"X":1},{},{"Z":4})["cost"]==8
    try:solve(alt[:1]+alt[2:],{"X":1},{},{})
    except ValueError as ex:assert str(ex)=="no acyclic plan"
    else:raise AssertionError("cycle accepted")
    alt=[r("X","x1",{"A":3}),r("X","x2",{"B":1})]
    assert solve(alt,{"X":2},{},{"A":1,"B":2})["recipe_ids"]["X"]=="x2"
    assert solve(alt,{"X":1},{},{"A":1})["recipe_ids"]["X"]=="x1"
    assert solve(alt[:1],{"X":1},{},{})["cost"] is None
    for name in [r["name"] for r in recipes]:
        goal={name:3};plan=solve(recipes,goal,{},prices);assert replay(recipes,goal,{},plan)
    return {"catalog_recipes":len(recipes),"default_example":{"cost":51500,"mp":440,"operations":28},
            "stock_example":{"cost":40000,"mp":400,"operations":25},"catalog_replay":len(recipes),
            "cycle_rejected":True,"acyclic_alternative":True,"shared_stock":True,"unknown_price_not_zero":True,
            "scope":"exact enumeration within one recipe per item; no mixed batches, real game verification or market execution"}
