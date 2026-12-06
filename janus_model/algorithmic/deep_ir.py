"""R2.2 data-only bounded interpreter. Never compile or import source code."""
import ast,itertools
from janus_model.algorithmic.static_ir import OPS,digest
VERSION="R22_BOUNDED_IR"
def extract(raw):
    if len(raw)>180000:return []
    tree=ast.parse(raw.decode("utf8"));out=[]
    for fn in tree.body:
        if not isinstance(fn,ast.FunctionDef) or fn.decorator_list:continue
        a=fn.args
        if a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or a.defaults or not 1<=len(a.args)<=4:continue
        names=[x.arg for x in a.args]
        if "range" in names:continue
        body=fn.body
        if body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str):body=body[1:]
        def slot(name):
            if name=="range" or name.startswith("__"):raise ValueError("name")
            if name not in names:names.append(name)
            if len(names)>16:raise ValueError("locals")
            return names.index(name)
        def expr(n,depth=0):
            if depth>8:raise ValueError("depth")
            e=lambda x:expr(x,depth+1)
            if isinstance(n,ast.Constant) and type(n.value) in (int,bool) and abs(n.value)<=10000:return ["const",n.value]
            if isinstance(n,ast.Name) and n.id in names:return ["local",names.index(n.id)]
            if isinstance(n,ast.BinOp) and type(n.op) in OPS:return [OPS[type(n.op)],e(n.left),e(n.right)]
            if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub,ast.Not)):return ["not" if isinstance(n.op,ast.Not) else "neg" if isinstance(n.op,ast.USub) else "pos",e(n.operand)]
            if isinstance(n,ast.Compare) and len(n.ops)==1 and type(n.ops[0]) in OPS:return [OPS[type(n.ops[0])],e(n.left),e(n.comparators[0])]
            if isinstance(n,ast.IfExp):return ["ifexpr",e(n.test),e(n.body),e(n.orelse)]
            raise ValueError("expression")
        def block(stmts,depth=0):
            if depth>5 or len(stmts)>32:raise ValueError("block")
            out=[]
            for n in stmts:
                if isinstance(n,ast.Return):out.append(["return",expr(n.value)])
                elif isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
                    v=expr(n.value);out.append(["set",slot(n.targets[0].id),v])
                elif isinstance(n,ast.AugAssign) and isinstance(n.target,ast.Name) and n.target.id in names and type(n.op) in OPS:
                    i=names.index(n.target.id);out.append(["set",i,[OPS[type(n.op)],["local",i],expr(n.value)]])
                elif isinstance(n,ast.If):out.append(["if",expr(n.test),block(n.body,depth+1),block(n.orelse,depth+1)])
                elif isinstance(n,ast.For) and isinstance(n.target,ast.Name) and isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and n.iter.func.id=="range" and 1<=len(n.iter.args)<=3 and not n.iter.keywords and not n.orelse:
                    args=[expr(x) for x in n.iter.args];out.append(["for",slot(n.target.id),args,block(n.body,depth+1)])
                else:raise ValueError("statement")
            return out
        try:
            code=block(body);ir={"schema":"janus.bounded.ir.v2","arity":len(a.args),"locals":len(names),"body":code}
            if len(str(ir))>18000:continue
            out.append({"function":fn.name,"line":fn.lineno,"ir":ir,"ir_sha256":digest(ir),"status":"STATIC_CANDIDATE_NOT_ADMITTED"})
        except ValueError:continue
        if len(out)>=16:break
    return out
def execute(ir,args):
    if ir["schema"]!="janus.bounded.ir.v2" or not 1<=ir["arity"]<=4 or not ir["arity"]<=ir["locals"]<=16 or len(args)!=ir["arity"] or any(type(x) is not int or abs(x)>10000 for x in args):raise ValueError("input")
    env=list(args)+[None]*(ir["locals"]-len(args));gas=2048
    def tick():
        nonlocal gas
        gas-=1
        if gas<0:raise ValueError("gas")
    def bounded(v):
        if type(v) not in (int,bool) or abs(v)>10**12:raise ValueError("magnitude")
        return v
    def expr(n,depth=0):
        tick()
        if depth>8:raise ValueError("depth")
        e=lambda x:expr(x,depth+1);op=n[0]
        if op=="const":return bounded(n[1])
        if op=="local":
            if type(n[1]) is not int or not 0<=n[1]<len(env) or env[n[1]] is None:raise ValueError("unbound")
            return env[n[1]]
        if op=="ifexpr":return e(n[2] if e(n[1]) else n[3])
        if op in ("neg","pos","not"):
            v=e(n[1]);return bounded(-v if op=="neg" else +v if op=="pos" else not v)
        a,b=e(n[1]),e(n[2])
        if op=="add":v=a+b
        elif op=="sub":v=a-b
        elif op=="mul":v=a*b
        elif op=="div":v=a//b
        elif op=="mod":v=a%b
        elif op=="lt":v=a<b
        elif op=="le":v=a<=b
        elif op=="gt":v=a>b
        elif op=="ge":v=a>=b
        elif op=="eq":v=a==b
        elif op=="ne":v=a!=b
        else:raise ValueError("op")
        return bounded(v)
    def block(code,depth=0):
        if depth>5 or len(code)>32:raise ValueError("block")
        for n in code:
            tick();op=n[0]
            if op=="return":return True,expr(n[1])
            if op=="set":
                if type(n[1]) is not int or not 0<=n[1]<len(env):raise ValueError("slot")
                env[n[1]]=expr(n[2])
            elif op=="if":
                done,v=block(n[2] if expr(n[1]) else n[3],depth+1)
                if done:return done,v
            elif op=="for":
                if type(n[1]) is not int or not 0<=n[1]<len(env):raise ValueError("slot")
                r=range(*[expr(x) for x in n[2]])
                if len(r)>64:raise ValueError("loop bound")
                for v in r:
                    tick();env[n[1]]=bounded(v);done,res=block(n[3],depth+1)
                    if done:return done,res
            else:raise ValueError("statement")
        return False,None
    done,v=block(ir["body"])
    if not done:raise ValueError("missing return")
    return v
def smoke(ir):
    good=bad=0
    for a in itertools.product((-2,0,3),repeat=ir["arity"]):
        try:execute(ir,list(a));good+=1
        except (ValueError,ZeroDivisionError,OverflowError):bad+=1
    return {"bounded_executions":good,"domain_rejections":bad,"independent_semantic_oracle":False}
