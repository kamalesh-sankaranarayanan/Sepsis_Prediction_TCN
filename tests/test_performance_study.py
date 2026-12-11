import copy

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from src.performance_study import BASE, Cohort, infer, loss_value, make_loader, operating_points, winner
from src.models import TCN
from src.study import metrics


class Tiny(Dataset):
    def __init__(self):
        self.ids = ['negative', 'positive']
        self.items = [(torch.randn(3,120),torch.zeros(3)),
                      (torch.randn(7,120),torch.tensor([0.,0.,0.,0.,0.,1.,1.]))]
        self.hours = 10
    def __len__(self): return len(self.items)
    def __getitem__(self,i): return self.items[i]


def test_prefix_views_do_not_change_labels_or_patient_boundaries():
    source = Tiny()
    view = Cohort(source=source,cap=6)
    assert view.ids == source.ids and view.hours == 9
    assert torch.equal(view[1][1],source[1][1][:6])
    assert len(source[1][1]) == 7


def test_prediction_alignment_padding_and_causality():
    torch.manual_seed(1)
    source = Tiny()
    model = TCN(120,[4,4],dropout=0).eval()
    y, score = infer(model,source,BASE)
    assert np.array_equal(y,[0,0,0,0,0,0,0,0,1,1])
    assert len(score) == source.hours
    with torch.inference_mode():
        single = model(source[0][0][None]).sigmoid().numpy().ravel()
        prefix = model(source[1][0][None,:4]).sigmoid().numpy().ravel()
    np.testing.assert_allclose(score[:3],single,atol=1e-6)
    np.testing.assert_allclose(score[3:7],prefix,atol=1e-6)


@pytest.mark.parametrize('kind',['bce','weighted_bce','focal'])
def test_loss_controls_have_finite_gradients(kind):
    x = torch.tensor([-100.,0.,100.],requires_grad=True)
    cfg = {**BASE,'loss':kind,'weight':.25,'alpha':.5,'gamma':1.}
    value = loss_value(x,torch.tensor([0.,1.,1.]),cfg,72.)
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(x.grad).all()


def test_threshold_points_match_bruteforce_and_leave_ap_unchanged():
    y = np.array([0,1,0,1,1,0])
    score = np.array([.1,.2,.2,.7,.8,.9])
    points,_ = operating_points(y,score)
    expected = max(metrics(y,score,t)['f1'] for t in np.unique(score))
    assert points[0]['f1'] == expected
    assert len({p['auprc'] for p in points}) == 1
    for row,target in zip(points[1:],[.3,.5,.7,.9]):
        assert row['recall'] >= target
        assert sum(row[k] for k in ['tn','fp','fn','tp']) == len(y)


def test_balanced_sampler_is_deterministic_and_never_used_for_validation():
    cfg = {**copy.deepcopy(BASE),'sampling':'balanced_patients'}
    a,b = make_loader(Tiny(),cfg,42),make_loader(Tiny(),cfg,42)
    assert list(a.sampler) == list(b.sampler)
    assert list(make_loader(Tiny(),cfg).sampler) == [0,1]


def test_selection_ignores_test_and_f1():
    a = dict(validation=dict(auprc=.1,f1=.9),test=dict(auprc=.99))
    b = dict(validation=dict(auprc=.2,f1=.1),test=dict(auprc=.01))
    assert winner([a,b]) is b
