"""BEACON v4.3C BrainWave -> SWARM control candidate.
Source: JANUS_BEACON_ADV_v4_3C_FULL_PRESERVE_RAMANUJAN_BEATMAKER.ino
lines 1753-2010 and 742-810. Physical sensor inputs are replaced with explicitly
defined computational proxies. No audio, no physical theta or entropy claim."""
import math,statistics,hashlib,json
SCALES={"minor":(0,2,3,5,7,8,10,12),"dorian":(0,2,3,5,7,9,10,12),"major":(0,2,4,5,7,9,11,12)}
DURS=(42,82,64,34,52,74,96,38)
def clip(x,a=0.,b=1.):return min(b,max(a,x))
class BrainWave:
    def __init__(self,theta_enabled=True):
        self.step=0;self.pattern=0;self.arp=[];self.memory={};self.mem_head=0
        self.q=.3;self.theta=0;self.energy=.25;self.tension=0.;self.mood=.25;self.trend=0.
        self.prev_e=0.;self.prev_l=0.;self.last={};self.theta_enabled=theta_enabled
    def state(self,*,entropy,loss,fit,sync,activity,attention,drift):
        # Source coefficient structure preserved; inputs are computational proxies.
        e=clip(entropy,0,12);l=clip(loss,0,5);sync=clip(sync,0,1.5)
        self.trend=.92*self.trend+.08*(.45*(e-self.prev_e)+.55*(l-self.prev_l))
        self.prev_e=e;self.prev_l=l
        energy=clip(.25+.06*e+.52*activity+.10*drift+.18*attention,0,2)
        tension=clip(.38*l+1.2*abs(self.trend)+.30*(1-min(sync,1)),0,2)
        mood=clip(.72*sync+.10*fit+.35*attention-.22*tension,-.5,1.8)
        self.energy=.86*self.energy+.14*energy;self.tension=.88*self.tension+.12*tension;self.mood=.91*self.mood+.09*mood
        self.q=clip(self.q+.15*(.06+clip(e/12,0,.82)-self.q),.05,.90)
        q=self.q
        theta3=1+2*sum(q**(n*n) for n in range(1,13))
        den=1.;mock=0.
        for n in range(1,13):den*=1+q**n;mock+=q**(n*n)/max(.0001,den*den)
        pent=sum((-1 if n%2 else 1)*q**abs(n*(3*n-1)//2) for n in range(-12,13) if n)
        # Hardware tauLike uses device hash; omitted, not fabricated. Renormalized.
        raw=(.42*clip((theta3-1)/4)+.22*clip(mock*2)+.18*clip(abs(pent)/10))/.82
        self.theta=(3*self.theta+int(255*clip(raw)))//4 if self.theta_enabled else 0
        self.last={"entropy":e,"loss":l,"fit":fit,"sync":sync,"activity":activity,"attention":attention,"drift":drift}
    def remember(self,semi,reward):
        # Source 16 slots / EMA .85; score now settled utility, not predicted fitness.
        reward=clip(reward)
        if semi in self.memory:
            old,hits=self.memory[semi];self.memory[semi]=(.85*old+.15*reward,min(255,hits+1))
        else:
            if len(self.memory)>=16:del self.memory[next(iter(self.memory))]
            self.memory[semi]=(reward,1)
    def note(self):
        t=self.theta;step=self.step
        if self.arp:
            semi=self.arp.pop(0)
            return {"step":step-1,"kind":"arp","semi":semi,"tick_ms":24 if self.arp else 65,"duration_ms":22,"theta":t,"pattern":self.pattern}
        scale_name="minor" if self.mood<.20 or self.tension>.90 else "major" if self.mood>1.05 and self.tension<.75 else "dorian"
        scale=SCALES[scale_name];self.step+=1
        tick=int(clip(122-int(clip(self.energy*17,0,32))-(t>>4),72,132))+14*(step&1)
        dur=DURS[(step+(t>>3)+self.pattern)&7]
        bass=(step&15) in (0,8) or (step&3)==3
        if bass:
            semi=scale[((step>>1)+self.pattern)&7]+(7 if t>170 and (step&7)==3 else 0)-12
            event={"step":step,"kind":"bass","semi":semi,"tick_ms":tick,"duration_ms":max(dur,60),"theta":t,"pattern":self.pattern,"scale":scale_name}
        else:
            semi=scale[((step>>1)+(t>>5)+self.pattern)&7]
            if (step+t+self.pattern)&3==0 and self.memory:
                semi=max(self.memory,key=lambda k:self.memory[k][0]+.01*min(self.memory[k][1],16))
            self.arp=[semi+(4 if t>150 else 3),semi+(10 if t>210 and (step&7)==5 else 7)]
            event={"step":step,"kind":"arp","semi":semi,"tick_ms":24,"duration_ms":22,"theta":t,"pattern":self.pattern,"scale":scale_name}
        if step&7==0:self.pattern=(self.pattern+1+(t>>6)+int(clip(self.last.get("activity",0))*2))&7
        return event
def pick(pool,eligible,note,turn,counts,policy="beatmaker"):
    if not eligible:raise ValueError("empty eligible")
    if policy=="round_robin":return min(eligible,key=lambda i:(counts.get(i,0),i))
    def score(i):
        a=pool[i];experience=a["settlements"]
        skill=clip(a["advantage_sum"]/(experience+5),-1,1)
        novelty=(a.get("novelty",0)+1)/(a.get("observations",0)+2)
        fairness=1/math.sqrt(1+counts.get(i,0))
        if policy=="rank":return (.5*skill+.25*novelty+.25*fairness,-i)
        pitch=(i-1)%12;target=note["semi"]%12
        dist=min((pitch-target)%12,(target-pitch)%12)
        harmonic=1-dist/6
        # Bass favours evidence-rich stable experts; arp favours complementary pitches.
        role=experience/(experience+5) if note["kind"]=="bass" else fairness
        return (.30*harmonic+.25*skill+.20*novelty+.15*fairness+.10*role,-i)
    return max(eligible,key=score)
def control_test():
    b=BrainWave();p={i:{"settlements":i,"advantage_sum":0,"observations":0} for i in range(1,32)}
    b.state(entropy=3,loss=.3,fit=.7,sync=.8,activity=.4,attention=.3,drift=.1)
    first=b.note();assert first["kind"]=="bass"
    notes=[b.note() for _ in range(32)];assert any(x["kind"]=="arp" for x in notes)
    assert all(24<=x["tick_ms"]<=146 for x in notes+[first])
    eligible=set(p);counts={};order=[]
    for note in notes[:23]:
        i=pick(p,eligible,note,0,counts);eligible.remove(i);order.append(i);counts[i]=1
    assert len(set(order))==23 and set(order)<=set(p)
    for k in range(30):b.remember(k,.5)
    assert len(b.memory)==16
    assert BrainWave(False).theta==0
    print("BEATMAKER_UNIT_PASS")
