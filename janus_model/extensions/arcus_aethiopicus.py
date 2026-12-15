"""ARCUS AETHIOPICUS R1: exact calendar and clock projections, not learned skill.

Civil dates use midnight in EAT. Traditional clock labels are a separate
projection. No physical clock, scheduler, model or promotion authority.
"""
from datetime import date, datetime, timedelta, timezone
import argparse
import json

EPOCH = 1724221
ORDINAL_OFFSET = 1721425
EAT = timezone(timedelta(hours=3))
REFERENCE = "https://github.com/Hawkar-usls/janus-meta-registry/blob/92115176b6de91671484cc19eced9b09d0dca1dd/data/JANUS-ARCUS-AETHIOPICUS-R1-2026-12-15.json"
MONTHS = ("Meskerem","Tikimt","Hidar","Tahsas","Tir","Yekatit","Megabit",
          "Miyazia","Ginbot","Sene","Hamle","Nehase","Pagume")
GEEZ = ("መስከረም","ጥቅምት","ኅዳር","ታኅሣሥ","ጥር","የካቲት","መጋቢት",
        "ሚያዝያ","ግንቦት","ሰኔ","ሐምሌ","ነሐሴ","ጳጉሜን")
EVANGELISTS = ("John","Matthew","Mark","Luke")
OFFSETS = {"nineveh":-69,"great_lent":-55,"debre_zeit":-28,"hosanna":-7,
           "siklet":-2,"fasika":0,"rikbe_kahnat":24,"ascension":39,"pentecost":49}

def integer(x,lo,hi):
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError("CALENDAR_RANGE")
    return x

def leap(y):
    integer(y,1,9999)
    return y % 4 == 3

def start(y):
    return EPOCH + 365*(y-1) + y//4

def to_jdn(y,m,d):
    integer(y,1,9999); integer(m,1,13)
    integer(d,1,30 if m < 13 else 5+int(leap(y)))
    return start(y)+30*(m-1)+d-1

def from_jdn(j):
    integer(j,EPOCH,start(10000)-1)
    y=1+4*((j-EPOCH)//1461)
    while j >= start(y+1):
        y+=1
    n=j-start(y)
    return y,n//30+1,n%30+1

def from_gregorian(d):
    if type(d) is not date:
        raise ValueError("CIVIL_DATE")
    return from_jdn(d.toordinal()+ORDINAL_OFFSET)

def to_gregorian(y,m,d):
    return date.fromordinal(to_jdn(y,m,d)-ORDINAL_OFFSET)

def clock(h,minute=0,second=0):
    integer(h,0,23); integer(minute,0,59); integer(second,0,59)
    return {"hour":(h-6)%12 or 12,"minute":minute,"second":second,
            "period":"day" if 6<=h<18 else "night"}

def local_hour(h,period):
    integer(h,1,12)
    if period not in ("day","night"):
        raise ValueError("CLOCK_PERIOD")
    return (h%12+(12 if period=="night" else 0)+6)%24

def julian_jdn(y,m,d):
    a=(14-m)//12; yy=y+4800-a; mm=m+12*a-3
    return d+(153*mm+2)//5+365*yy+yy//4-32083

def bahire_hasab(y):
    integer(y,1,9991)
    world=y+5500; w=(world-1)%19
    # Julian computus, equivalent date method; intermediate traditional
    # epact values retained explicitly. Not an observed lunar phase.
    k=y+8; a,b,c=k%4,k%7,k%19
    d=(19*c+15)%30; e=(2*a+4*b-d+34)%7
    n=d+e+114
    easter=julian_jdn(k,n//31,n%31+1)
    def formatted(j):
        return {"ethiopic":list(from_jdn(j)),
                "gregorian":date.fromordinal(j-ORDINAL_OFFSET).isoformat(),"jdn":j}
    return {"amete_alem":world,"metene_rabiet":world//4,"medeb":world%19,
            "wenber":w,"abekte":11*w%30,"metqi":19*w%30 or 30,
            "tinte_qemer_monday_zero":(world+world//4)%7,
            "evangelist":EVANGELISTS[y%4],
            "movable":{name:formatted(easter+offset) for name,offset in OFFSETS.items()},
            "fixed":{"enkutatash":formatted(to_jdn(y,1,1)),
                     "meskel":formatted(to_jdn(y,1,17)),
                     "timket":formatted(to_jdn(y,5,11)),
                     "genna":formatted(julian_jdn(y+7,12,25))},
            "scope":"ARITHMETIC_COMPUTUS_NOT_EPHEMERIS"}

def project(timestamp):
    if not isinstance(timestamp,str) or len(timestamp)>64:
        raise ValueError("TIMESTAMP")
    utc=datetime.fromisoformat(timestamp.replace("Z","+00:00"))
    if utc.tzinfo is None:
        raise ValueError("TIMEZONE_REQUIRED")
    utc=utc.astimezone(timezone.utc); local=utc.astimezone(EAT)
    j=local.date().toordinal()+ORDINAL_OFFSET
    y,m,d=from_jdn(j)
    day_seconds=local.hour*3600+local.minute*60+local.second
    # Exact rational phase coordinates, no model-dependent interpretation.
    phases={"civil_day":[day_seconds,86400],
            "ethiopic_year":[j-start(y),365+int(leap(y))],
            "four_year":[(j-EPOCH)%1461,1461],
            "solar_weekday":[(j-EPOCH)%10227,10227],
            "computus_19_year":[(y+5500-1)%19,19],
            "computus_532_year":[(y+5500-1)%532,532]}
    return {"schema":"janus.arcus.aethiopicus.projection.r1","utc":utc.isoformat(),
            "source_timestamp":timestamp,"eat":local.isoformat(),
            "civil_date":local.date().isoformat(),"jdn":j,
            "ethiopic":[y,m,d],"month_name":MONTHS[m-1],"month_geez":GEEZ[m-1],
            "leap":leap(y),"pagume":m==13,"amete_alem":y+5500,
            "traditional_clock":clock(local.hour,local.minute,local.second),
            "weekday_sunday_zero":(j+1)%7,"phases":phases,
            "scope":"DETERMINISTIC_PROVENANCE_ONLY","reference":REFERENCE,
            "authority":False,"training_admitted":False}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="op",required=True)
    s=sub.add_parser("gregorian");s.add_argument("date")
    s=sub.add_parser("ethiopic");s.add_argument("year",type=int);s.add_argument("month",type=int);s.add_argument("day",type=int)
    s=sub.add_parser("project");s.add_argument("timestamp")
    s=sub.add_parser("computus");s.add_argument("year",type=int)
    x=p.parse_args()
    if x.op=="gregorian": out=list(from_gregorian(date.fromisoformat(x.date)))
    elif x.op=="ethiopic": out=to_gregorian(x.year,x.month,x.day).isoformat()
    elif x.op=="computus": out=bahire_hasab(x.year)
    else: out=project(x.timestamp)
    print(json.dumps(out,ensure_ascii=False,sort_keys=True))

if __name__=="__main__":
    main()
