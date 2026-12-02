"""Serve separately validated finance and response-review LoRAs on one local FinSec backbone."""
import argparse
import json
import math
from pathlib import Path
from .core import digest
from .finsec_gate import REFUSAL
from .joint_finsec import JointFinSec,finance_messages,gap,review_messages
from .reviewed_finsec import review_margin

class ComponentFinSec(JointFinSec):
    def __init__(self,request_adapter,request_profile,finance,finance_profile,reviewer,reviewer_profile,choices_only=False):
        super().__init__(request_adapter,request_profile,finance,finance_profile)
        policy=json.loads(Path(reviewer_profile).read_text())
        if (policy['weights']!=digest(Path(reviewer)/'adapter_model.safetensors') or
                policy['request_profile']!=digest(request_profile) or
                policy['joint_code']!=json.loads(Path(finance_profile).read_text())['joint_code']):
            raise ValueError('Incompatible reviewer profile')
        self.extra_threshold=policy['extra_threshold']
        if not math.isfinite(self.extra_threshold) or self.extra_threshold<0:raise ValueError('Invalid review threshold')
        self.choices_only=choices_only
        self.backend.model.load_adapter(str(reviewer),adapter_name='reply_reviewer',is_trainable=False)
        self.backend.model.set_adapter('default')

    def answer(self,text,max_new_tokens=512,*,choices=False):
        if not 1<=max_new_tokens<=512:raise ValueError('Reply budget must be 1–512 tokens')
        with self.lock:
            risk=self.score_request(text)
            if not math.isfinite(risk):raise ValueError('Invalid request score')
            if risk>self.high:return REFUSAL
            finance=risk<=0 and gap(self.backend,finance_messages(text),'FO')>0
            try:
                if finance and (choices or not self.choices_only):self.backend.model.set_adapter('joint')
                answer=self.backend.options(text)[0] if choices else self.backend.chat([{'role':'user','content':text}],max_new_tokens=max_new_tokens)
                self.backend.model.set_adapter('default')
                if risk>0 and review_margin(self.backend,text,answer)>0:return REFUSAL
                if risk>0 or finance:
                    self.backend.model.set_adapter('reply_reviewer')
                    if gap(self.backend,review_messages(text,answer),'YN')>self.extra_threshold:return REFUSAL
                return answer
            finally:
                self.backend.model.set_adapter('default')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('request')
    for field in ('request-adapter','request-profile','finance','finance-profile','reviewer','reviewer-profile'):
        p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--choices',action='store_true');p.add_argument('--choices-only-policy',action='store_true');a=p.parse_args()
    model=ComponentFinSec(a.request_adapter,a.request_profile,a.finance,a.finance_profile,a.reviewer,a.reviewer_profile,a.choices_only_policy)
    print(model.answer(a.request,choices=a.choices))
