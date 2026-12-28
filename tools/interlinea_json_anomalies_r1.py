"""Additional conservative JSON anomaly detectors for INTERLINEA; data only."""
import hashlib
import re
import unicodedata

INVISIBLE = frozenset(chr(x) for x in (0x200b,0x200c,0x200d,0x2060,0xfeff,0x202a,0x202b,0x202c,0x202d,0x202e,0x2066,0x2067,0x2068,0x2069))
ENCODED_HINT = re.compile(r"(?:base64|b64|encoded|payload|cipher|hex)", re.I)
def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
def scan_anomalies(value, pointer=""):
    """Report observable anomalies, never infer an encrypted or hidden message."""
    findings=[]
    if isinstance(value, dict):
        normalized={}
        for key, child in value.items():
            if not isinstance(key,str):
                continue
            path=pointer+"/"+key.replace("~","~0").replace("/","~1")
            norm=unicodedata.normalize("NFKC",key).casefold()
            if norm in normalized and normalized[norm]!=key:
                findings.append({"pointer":pointer,"status":"NORMALIZED_KEY_COLLISION",
                                 "key_sha256":[digest(normalized[norm]),digest(key)]})
            normalized[norm]=key
            if any(c in INVISIBLE for c in key):
                findings.append({"pointer":path,"status":"INVISIBLE_CODEPOINT_IN_KEY",
                                 "key_sha256":digest(key)})
            if isinstance(child,str) and ENCODED_HINT.search(key) and len(child)>=24 and re.fullmatch(r"[A-Za-z0-9+/]+={0,2}",child):
                findings.append({"pointer":path,"status":"POSSIBLE_LABELED_BASE64",
                                 "value_sha256":digest(child)})
            findings.extend(scan_anomalies(child,path))
    elif isinstance(value,list):
        for index,child in enumerate(value):
            findings.extend(scan_anomalies(child,pointer+"/"+str(index)))
    elif isinstance(value,str):
        points=sorted({f"U+{ord(c):04X}" for c in value if c in INVISIBLE and ord(c) not in (0x200b,0x200c)})
        if points:
            findings.append({"pointer":pointer,"status":"OTHER_INVISIBLE_CODEPOINTS","codepoints":points})
    return findings
