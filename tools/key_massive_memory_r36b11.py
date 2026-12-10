"""Bounded local streaming adapters; no network, no training admission."""
import bz2,gzip,hashlib,json
from pathlib import Path
from xml.sax.handler import ContentHandler

MAX_LINE=8*1024*1024
def canonical(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def open_dump(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file():raise ValueError("SOURCE")
    return gzip.open(p,"rb") if p.suffix==".gz" else bz2.open(p,"rb") if p.suffix==".bz2" else p.open("rb")
def unique(pairs):
    d={}
    for k,v in pairs:
        if k in d:raise ValueError("DUPLICATE_KEY")
        d[k]=v
    return d
def parse(b):
    def invalid(x):raise ValueError("NONFINITE")
    d=json.loads(b,object_pairs_hook=unique,parse_constant=invalid)
    if type(d) is not dict:raise ValueError("OBJECT_REQUIRED")
    return d
def records(path,mode="jsonl",max_bytes=256*1024*1024,max_line=MAX_LINE):
    """Uncompressed byte offsets, one record in memory, fail closed on truncation.
    Wikidata mode accepts official line-formatted array, not arbitrary JSON arrays.
    Cirrus mode accepts index/create action and following document only.
    """
    if mode not in ("jsonl","wikidata","cirrus"):raise ValueError("MODE")
    if type(max_bytes) is not int or max_bytes<=0 or type(max_line) is not int or not 1<=max_line<=MAX_LINE:raise ValueError("BUDGET")
    pos=0;opened=False;closed=False;last=False;pending=None
    with open_dump(path) as f:
        while True:
            raw=f.readline(max_line+1)
            if not raw:break
            start=pos;pos+=len(raw)
            if len(raw)>max_line or pos>max_bytes:raise ValueError("DECOMPRESSED_LIMIT")
            b=raw.strip()
            if not b:continue
            if mode=="wikidata":
                if not opened:
                    if b!=b"[":raise ValueError("ARRAY_START")
                    opened=True;continue
                if closed:raise ValueError("TRAILING_DATA")
                if b==b"]":
                    if last:raise ValueError("TRAILING_COMMA")
                    closed=True;continue
                if pending is not None and not last:raise ValueError("MISSING_COMMA")
                last=b.endswith(b",");obj=parse(b[:-1] if last else b);pending=True
                yield {"offset":start,"next_offset":pos,"raw_sha256":sha(b),"record":obj}
            elif mode=="cirrus":
                if pending is None:
                    action=parse(b)
                    if len(action)!=1 or next(iter(action)) not in ("index","create") or type(next(iter(action.values()))) is not dict:raise ValueError("CIRRUS_ACTION")
                    pending=(start,b,action)
                else:
                    a,ab,action=pending;pending=None
                    yield {"offset":a,"next_offset":pos,"raw_sha256":sha(ab+b"\n"+b),"record":parse(b),"action":action}
            else:
                yield {"offset":start,"next_offset":pos,"raw_sha256":sha(b),"record":parse(b)}
    if mode=="wikidata" and not closed:raise ValueError("TRUNCATED_ARRAY")
    if mode=="cirrus" and pending is not None:raise ValueError("TRUNCATED_PAIR")
class BoundedRead:
    def __init__(self,f,limit):self.f=f;self.limit=limit;self.n=0
    def read(self,n=-1):
        n=min(65536 if n<0 else n,self.limit-self.n+1)
        b=self.f.read(n);self.n+=len(b)
        if self.n>self.limit:raise ValueError("XML_DECOMPRESSED_LIMIT")
        return b
    def close(self):pass
class Pages(ContentHandler):
    def __init__(self,sink,max_chars):
        self.sink=sink;self.limit=max_chars;self.stack=[];self.page=None;self.field=None;self.parts=[];self.n=0;self.revisions=0;self.count=0
    def startElement(self,name,attrs):
        self.stack.append(name.split(":")[-1])
        if len(self.stack)>64:raise ValueError("XML_DEPTH")
        s=self.stack
        if s==["mediawiki","page"]:
            self.page={};self.revisions=0
        if self.page is None:return
        if s==["mediawiki","page","revision"]:
            self.revisions+=1
            if self.revisions!=1:raise ValueError("CURRENT_REVISION_ONLY")
        if s in (["mediawiki","page","title"],["mediawiki","page","id"],["mediawiki","page","revision","id"],["mediawiki","page","revision","text"]):
            self.field="revision_id" if s[-2:]==["revision","id"] else s[-1];self.parts=[];self.n=0
    def characters(self,content):
        if self.field is not None:
            self.n+=len(content)
            if self.n>self.limit:raise ValueError("XML_FIELD_LIMIT")
            self.parts.append(content)
    def endElement(self,name):
        s=self.stack
        if self.field is not None and s in (["mediawiki","page","title"],["mediawiki","page","id"],["mediawiki","page","revision","id"],["mediawiki","page","revision","text"]):
            self.page[self.field]="".join(self.parts);self.field=None;self.parts=[]
        if s==["mediawiki","page"]:
            if set(self.page)!={"title","id","revision_id","text"} or self.revisions!=1:raise ValueError("XML_PAGE")
            self.sink(self.page);self.count+=1;self.page=None
        self.stack.pop()
def xml_pages(path,sink,max_bytes=256*1024*1024,max_chars=2*1024*1024):
    from defusedxml.sax import parse as safe_parse
    handler=Pages(sink,max_chars)
    with open_dump(path) as f:safe_parse(BoundedRead(f,max_bytes),handler,forbid_dtd=True,forbid_entities=True,forbid_external=True)
    return handler.count
