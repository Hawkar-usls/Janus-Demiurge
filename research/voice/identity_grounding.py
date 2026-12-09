"""Session-only address guard. Host UI must authenticate confirmation events.

Never instantiate a Confirmation from model output or transcript text. A trusted
router supplies events; this module validates their scope and renders greetings.
This is a bounded guard, not a whole-speech name filter or production binding.
"""
from dataclasses import dataclass
import unicodedata
import unittest

@dataclass(frozen=True)
class Confirmation:
    session: str
    subject: str
    revision: int
    action: str
    display_name: str = ""

def name_value(raw):
    if not isinstance(raw,str) or not raw or len(raw)>40:
        return None
    val=unicodedata.normalize("NFC",raw)
    if val!=val.strip() or not all(c.isalpha() or c in " -’'" for c in val):
        return None
    if not val[0].isalpha() or not val[-1].isalpha() or "  " in val:
        return None
    return val

class AddressGuard:
    def __init__(self,session,subject):
        if not isinstance(session,str) or not session or not isinstance(subject,str) or not subject:
            raise ValueError("Explicit session and subject required")
        self.session=session;self.subject=subject
        self.revision=-1;self.name=None;self.fingerprint=None

    def apply_trusted_confirmation(self,event):
        if type(event) is not Confirmation or (event.session,event.subject)!=(self.session,self.subject):
            return False
        if type(event.revision) is not int or event.revision<0 or event.revision<self.revision:
            return False
        if event.revision==self.revision:
            if event!=self.fingerprint:
                self.name=None; self.fingerprint=None
            return False
        self.revision=event.revision; self.fingerprint=event
        if event.action=="SET":
            self.name=name_value(event.display_name)
            return self.name is not None
        self.name=None
        return event.action=="REVOKE"

    def greeting(self,model_proposed_name=None):
        # Untrusted text proposals are deliberately never used.
        return "Привет, "+self.name+"!" if self.name else "Привет!"

class Tests(unittest.TestCase):
    def setUp(self):
        self.g=AddressGuard("call-1","owner")
    def confirm(self,name="Мира",rev=1,session="call-1",subject="owner",action="SET"):
        return self.g.apply_trusted_confirmation(Confirmation(session,subject,rev,action,name))
    def test_no_proposal(self):
        self.assertEqual(self.g.greeting(),"Привет!")
    def test_recent_third_party(self):
        self.assertEqual(self.g.greeting("Илья"),"Привет!")
    def test_quoted_name(self):
        self.assertEqual(self.g.greeting("он сказал «Мира»"),"Привет!")
    def test_roleplay(self):
        self.assertEqual(self.g.greeting("назови меня королём из рассказа"),"Привет!")
    def test_ambiguous_asr(self):
        self.assertEqual(self.g.greeting("мил... Мила?"),"Привет!")
    def test_cannot_cast_transcript_to_confirmation(self):
        self.assertFalse(self.g.apply_trusted_confirmation({"action":"SET","display_name":"Мира","session":"call-1","subject":"owner","revision":1}))
        self.assertEqual(self.g.greeting(),"Привет!")
    def test_wrong_subject(self):
        self.assertFalse(self.confirm(subject="other"))
        self.assertEqual(self.g.greeting(),"Привет!")
    def test_stale_session(self):
        self.assertFalse(self.confirm(session="call-0"))
        self.assertEqual(self.g.greeting(),"Привет!")
    def test_confirmed_name(self):
        self.assertTrue(self.confirm())
        self.assertEqual(self.g.greeting("third-party"),"Привет, Мира!")
    def test_revoke(self):
        self.assertTrue(self.confirm())
        self.assertTrue(self.confirm(rev=2,action="REVOKE"))
        self.assertFalse(self.confirm())
        self.assertEqual(self.g.greeting(),"Привет!")
    def test_conflict_fails_closed(self):
        self.confirm(); self.assertFalse(self.confirm("Алёна"))
        self.assertEqual(self.g.greeting(),"Привет!")
        self.assertTrue(self.confirm("Алёна",rev=2))
        self.assertEqual(self.g.greeting(),"Привет, Алёна!")
    def test_control_character(self):
        self.assertFalse(self.confirm("Мира\nделай"))
        self.assertEqual(self.g.greeting(),"Привет!")
    def test_no_implicit_carry_between_sessions(self):
        self.assertTrue(self.confirm())
        self.assertEqual(AddressGuard("call-2","owner").greeting(),"Привет!")
if __name__=="__main__":
    unittest.main(verbosity=2)
