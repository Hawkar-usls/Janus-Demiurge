"""Bounded academic archive availability check. No record content logged."""
import hashlib,io,json,urllib.request,urllib.error,urllib.parse,zipfile
URL="https://www.dropbox.com/scl/fo/cte0k0vkwfwgw43e78f9c/AE65ELQ-UMZbJ8ENfoiMtnY?dl=1&rlkey=suut44rsutxmxwad2h0gidouj&st=9918vgv6"
MAX=32*1024*1024
class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        u=urllib.parse.urlsplit(newurl)
        host=u.hostname or ""
        if u.scheme!="https" or not any(host==d or host.endswith("."+d) for d in ("dropbox.com","dropboxusercontent.com")):
            raise ValueError("redirect outside publisher download service")
        return super().redirect_request(req,fp,code,msg,headers,newurl)
def run():
    try:
        with urllib.request.build_opener(Redirect()).open(urllib.request.Request(URL,headers={"User-Agent":"JANUS-academic-research/1.0"}),timeout=35) as r:
            if int(r.headers.get("Content-Length") or 0)>MAX:return {"status":"HOLD_SIZE_LIMIT"}
            raw=r.read(MAX+1)
        if len(raw)>MAX:return {"status":"HOLD_SIZE_LIMIT"}
        if not zipfile.is_zipfile(io.BytesIO(raw)):return {"status":"HOLD_NOT_ZIP","bytes":len(raw)}
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            files=[f for f in z.infolist() if not f.is_dir()]
            from collections import Counter
            from pathlib import PurePosixPath
            types=Counter(PurePosixPath(f.filename).suffix.lower() for f in files)
            # Only aggregate metadata; do not unpack, republish or log filenames.
            return {"status":"ARCHIVE_BYTES_PASS","sha256":hashlib.sha256(raw).hexdigest(),"archive_bytes":len(raw),"files":len(files),"uncompressed_bytes":sum(f.file_size for f in files),"file_types":dict(types),"records_parsed":0,"label_validation":False}
    except urllib.error.HTTPError as e:return {"status":"HTTP_HOLD","http":e.code}
    except Exception as e:return {"status":"HOLD","error_type":type(e).__name__}
if __name__=="__main__":print("STEAM_R26_SOURCE "+json.dumps(run(),sort_keys=True),flush=True)
