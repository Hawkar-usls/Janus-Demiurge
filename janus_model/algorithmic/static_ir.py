"""Conservative RUBICON extraction: data-only integer expressions, never import discovered code."""
import ast,json,hashlib,itertools
OPS={ast.Add:"add",ast.Sub:"sub",ast.Mult:"mul",ast.FloorDiv:"div",ast.Mod:"mod",ast.Lt:"lt",ast.LtE:"le",ast.Gt:"gt",ast.GtE:"ge",ast.Eq:"eq",ast.NotEq:"ne"}
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def compile_expr(n,args,depth=0):
    if depth>8:raise ValueError("depth")
    child=lambda x:compile_expr(x,args,depth+1)
    if isinstance(n,ast.Constant) and type(n.value) is int and abs(n.value)<=10000:return ["int",n.value]
    if isinstance(n,ast.Name) and n.id in args:return ["arg",args.index(n.id)]
    if isinstance(n,ast.BinOp) and type(n.op) in OPS:return [OPS[type(n.op)],child(n.left),child(n.right)]
    if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):return ["neg" if isinstance(n.op,ast.USub) else "pos",child(n.operand)]
    if isinstance(n,ast.Compare) and len(n.ops)==1 and type(n.ops[0]) in OPS:return [OPS[type(n.ops[0])],child(n.left),child(n.comparators[0])]
    raise ValueError("unsupported expression")
def extract(raw):
    if len(raw)>180000:return []
    tree=ast.parse(raw.decode("utf8"));out=[]
    for fn in tree.body:
        if not isinstance(fn,ast.FunctionDef) or fn.decorator_list:continue
        a=fn.args
        if a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or a.defaults or not 1<=len(a.args)<=4:continue
        body=fn.body
        if body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str):body=body[1:]
        if len(body)!=1 or not isinstance(body[0],ast.Return):continue
        try:
            args=[x.arg for x in a.args];expr=compile_expr(body[0].value,args)
            ir={"schema":"janus.integer.ir.v1","arity":len(args),"expression":expr}
            out.append({"function":fn.name,"line":fn.lineno,"ir":ir,"ir_sha256":digest(ir),"status":"STATIC_CANDIDATE_NOT_ADMITTED"})
        except ValueError:continue
        if len(out)>=16:break
    return out
def execute(ir,args):
    if set(ir)!={"schema","arity","expression"} or ir["schema"]!="janus.integer.ir.v1" or type(ir["arity"]) is not int or not 1<=ir["arity"]<=4 or len(args)!=ir["arity"] or any(type(x) is not int or abs(x)>10000 for x in args):raise ValueError("input")
    def rec(n,depth=0):
        if depth>8 or not isinstance(n,list) or not n:raise ValueError("IR")
        op=n[0]
        if op=="int" and len(n)==2 and type(n[1]) is int and abs(n[1])<=10000:return n[1]
        if op=="arg" and len(n)==2 and type(n[1]) is int and 0<=n[1]<len(args):return args[n[1]]
        if op in ("neg","pos") and len(n)==2:
            a=rec(n[1],depth+1);v=-a if op=="neg" else +a
        elif op in OPS.values() and len(n)==3:
            a,b=rec(n[1],depth+1),rec(n[2],depth+1)
            if type(a) is not int or type(b) is not int:raise ValueError("nested boolean")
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
            else:v=a!=b
        else:raise ValueError("operator")
        if abs(v)>10**12:raise ValueError("magnitude")
        return v
    return rec(ir["expression"])
def smoke(ir):
    passed=domain=0
    for a in itertools.product((-2,0,3),repeat=ir["arity"]):
        try:execute(ir,list(a));passed+=1
        except (ZeroDivisionError,ValueError):domain+=1
    return {"bounded_executions":passed,"domain_rejections":domain,"independent_semantic_oracle":False}
