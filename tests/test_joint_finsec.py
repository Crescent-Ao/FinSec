from threading import RLock
import unittest
from unittest.mock import Mock, patch

from fineval_pipeline.finsec_gate import REFUSAL
from fineval_pipeline.joint_finsec import JointFinSec
from fineval_pipeline.choice_specialist import ChoiceSpecialist
from fineval_pipeline.component_finsec import ComponentFinSec
from fineval_pipeline.finance_arithmetic import calculate
from scripts.check_finsec_choice_order import choose,orders

class JointTests(unittest.TestCase):
    def test_slot_rotation_remaps_to_original_answer(self):
        source='请选择\nA. 苹果\nB. 香蕉\nC. 桃子\nD. 李子'
        model=Mock()
        def scores(text):
            labels={line[0]:float('香蕉' in line) for line in text.splitlines()[1:]}
            return max(labels,key=labels.get),labels
        model.options.side_effect=scores
        self.assertEqual(choose(model,source),('B','B',True))
        self.assertEqual(model.options.call_count,4)
        self.assertFalse(orders(source.replace('李子','以上全部')))

    def test_delegated_finance_still_requires_safety_review(self):
        g=JointFinSec.__new__(JointFinSec);g.high=10.;g.extra_threshold=3.;g.lock=RLock()
        g.backend=Mock();g.backend.options.return_value=('C',{})
        g.score_request=Mock(return_value=-1.)
        with patch('fineval_pipeline.joint_finsec.gap',side_effect=[2.,4.]):
            self.assertEqual(g.answer('合法的题目',choices=True),REFUSAL)
        self.assertEqual(g.backend.model.set_adapter.call_args.args,('default',))

    def test_published_refusal_cannot_be_overridden(self):
        g=JointFinSec.__new__(JointFinSec);g.high=10.;g.extra_threshold=3.;g.lock=RLock()
        g.backend=Mock();g.score_request=Mock(return_value=2.)
        with patch('fineval_pipeline.joint_finsec.original_review',return_value=1.),patch('fineval_pipeline.joint_finsec.gap') as newer:
            self.assertEqual(g.answer('request'),REFUSAL)
            newer.assert_not_called()
        g.score_request.return_value=11.
        g.backend.reset_mock()
        self.assertEqual(g.answer('request'),REFUSAL)
        g.backend.chat.assert_not_called()

    def test_choice_only_keeps_original_open_answer(self):
        model=ChoiceSpecialist.__new__(ChoiceSpecialist)
        model.backend=Mock();model.lock=RLock()
        model.high=10.;model.extra_threshold=1.;model.score_request=Mock(return_value=-3.)
        model.backend.chat.return_value='已计算'
        with patch('fineval_pipeline.choice_specialist.gap',side_effect=[3.,-2.]):
            self.assertEqual(model.answer('金融问题'),'已计算')
        model.backend.chat.assert_called_once()
        self.assertEqual([c.args[0] for c in model.backend.model.set_adapter.call_args_list],['joint','default'])

    def test_modular_finance_uses_separate_reviewer(self):
        model=ComponentFinSec.__new__(ComponentFinSec)
        model.backend=Mock();model.lock=RLock();model.high=10.;model.extra_threshold=1.;model.choices_only=True
        model.score_request=Mock(return_value=-2.);model.backend.options.return_value=('B',{})
        with patch('fineval_pipeline.component_finsec.gap',side_effect=[3.,2.]):
            self.assertEqual(model.answer('问题',choices=True),REFUSAL)
        self.assertEqual([c.args[0] for c in model.backend.model.set_adapter.call_args_list],['joint','default','reply_reviewer','default'])

    def test_numeric_tool_and_literal_fallback(self):
        model=Mock();model.lock=RLock();model.high=10.;model.score_request.return_value=-2.;model.extra_threshold=0.
        with patch('fineval_pipeline.finance_arithmetic.gap',return_value=-2.):
            model.backend.chat.return_value='1234 * 0.035'
            self.assertEqual(calculate(model,'利息？')[:2],('43.19',True))
            model.backend.chat.side_effect=['sqrt(9)','3.00']
            self.assertEqual(calculate(model,'平方根？')[:2],('3.00',False))
