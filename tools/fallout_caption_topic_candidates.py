#!/usr/bin/env python3
"""Traceable topic and game-event candidates from archived real caption evidence.

Candidates are NOT verified game states, player actions, or Native Model learning.
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

TOPICS = {
 "SURVIVAL_AND_RESOURCES": r"\\b(?:патрон|оружи|аптеч|крышк|брон|здоровь|выжив|ресурс|ammo|health)\\w*",
 "CHOICE_AND_CONSEQUENCE": r"\\b(?:выбрать|выбор|решил|решение|последств|если|потому|иначе|choice|decid)\\w*",
 "GAME_LORE_AND_WORLD_BUILDING": r"\\b(?:убежищ|пустош|братств|анклав|мутант|рейдер|vault|wasteland|fallout)\\w*",
 "CHARACTER_MOTIVATIONS": r"\\b(?:персонаж|герой|почему он|хочет|мотив|character)\\w*",
 "HUMOR_AND_SATIRE": r"\\b(?:шутк|смешн|ржач|юмор|угар|joke)\\w*",
 "SOCIAL_RELATIONSHIPS": r"\\b(?:друг|довер|помог|отношен|предал|любов|friend)\\w*",
 "TECHNOLOGY_AND_POST_APOCALYPSE": r"\\b(?:робот|радиац|ядерн|технолог|терминал|компьютер|robot)\\w*",
}
DECISION = re.compile(r"\\b(?:решил|выбрал|выбираю|пойду|убью|помогу|откажусь|возьму|не буду)\\b", re.I)
OUTCOME = re.compile(r"\\b(?:поэтому|в итоге|получилось|после этого|теперь|из-за этого|результат)\\b", re.I)

def main():
    src = Path(sys.argv[1] if len(sys.argv)>1 else "runtime/youtube-fallout/caption-evidence.json")
    out = Path(sys.argv[2] if len(sys.argv)>2 else "runtime/youtube-fallout/topic-candidates.json")
    raw = src.read_bytes()
    data = json.loads(raw)
    results=[]
    for v in data["videos"]:
        segments=v.get("segments",[])
        if not segments:
            continue
        topics=[]
        events=[]
        for i,s in enumerate(segments):
            sentence=s["text"]
            for topic,pattern in TOPICS.items():
                if re.search(pattern,sentence,re.I):
                    topics.append({"topic":topic,"video_id":v["video_id"],"start_seconds":s["start_seconds"],"quote":sentence,"segment_index":i,"status":"LEXICAL_CANDIDATE_NOT_SEMANTICALLY_VERIFIED"})
            if DECISION.search(sentence):
                nearby=segments[i:min(i+12,len(segments))]
                consequence=next((t for t in nearby if OUTCOME.search(t["text"])),None)
                if consequence:
                    events.append({"video_id":v["video_id"],"decision_segment_index":i,"decision_time_seconds":s["start_seconds"],"decision_quote":sentence,"possible_consequence_time_seconds":consequence["start_seconds"],"possible_consequence_quote":consequence["text"],"before_state":None,"after_state":None,"status":"UNVERIFIED_LANGUAGE_CO_OCCURRENCE_NOT_GAME_EVENT"})
        results.append({"video_id":v["video_id"],"source_url":v["source_url"],"transcript_sha256":v.get("transcript_sha256"),"segments":len(segments),"topic_candidates":topics,"event_candidates":events})
    output={"schema":"janus.fallout.caption_topic_candidates.v1","source_sha256":hashlib.sha256(raw).hexdigest(),"source_video_count":data["total_unique_videos"],"source_caption_retrieved":data["caption_retrieved"],"topic_candidates":sum(len(v["topic_candidates"]) for v in results),"event_candidates":sum(len(v["event_candidates"]) for v in results),"verified_game_events":0,"verified_conversation_topics":0,"ocean_admission":"HOLD","native_learning":"HOLD","survive_maat":"UNCHANGED","results":results}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\\n",encoding="utf-8")
    print(json.dumps({k:output[k] for k in ("source_video_count","source_caption_retrieved","topic_candidates","event_candidates","verified_game_events")}))
if __name__=="__main__":
    main()
