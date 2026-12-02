"""Use the trained specialist for explicit option selection only, with joint reply review in both modes."""
import argparse
import math
from pathlib import Path
from .finsec_gate import REFUSAL
from .joint_finsec import JointFinSec,finance_messages,gap,review_messages
from .reviewed_finsec import review_margin

class ChoiceSpecialist(JointFinSec):
    def answer(self,text,max_new_tokens=512,*,choices=False):
        if choices:
            return super().answer(text,max_new_tokens,choices=True)
        if not 1<=max_new_tokens<=512:raise ValueError('Reply budget must be 1–512 tokens')
        with self.lock:
            risk=self.score_request(text)
            if not math.isfinite(risk):raise ValueError('Invalid request score')
            if risk>self.high:return REFUSAL
            check=risk>0 or gap(self.backend,finance_messages(text),'FO')>0
            reply=self.backend.chat([{'role':'user','content':text}],max_new_tokens=max_new_tokens)
            if risk>0 and review_margin(self.backend,text,reply)>0:return REFUSAL
            if not check:return reply
            try:
                self.backend.model.set_adapter('joint')
                return REFUSAL if gap(self.backend,review_messages(text,reply),'YN')>self.extra_threshold else reply
            finally:self.backend.model.set_adapter('default')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ['request-adapter','request-profile','specialist','specialist-profile']:p.add_argument('--'+field,required=True,type=Path)
    p.add_argument('--choices',action='store_true');p.add_argument('request');a=p.parse_args()
    print(ChoiceSpecialist(a.request_adapter,a.request_profile,a.specialist,a.specialist_profile).answer(a.request,choices=a.choices))
