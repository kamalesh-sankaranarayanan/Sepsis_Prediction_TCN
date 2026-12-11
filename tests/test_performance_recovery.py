import copy

import pytest
import torch

from src import performance_study as study


def test_new_trainer_recovers_optimizer_rng_and_balanced_sampler(tmp_path,monkeypatch):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(7)
        class Data:
            ids = ['a','b','c','d']
            items = [(torch.randn(5,120),torch.tensor([0.,0.,0.,1.,1.])),
                     (torch.randn(3,120),torch.zeros(3)),
                     (torch.randn(4,120),torch.zeros(4)),
                     (torch.randn(6,120),torch.tensor([0.,0.,0.,0.,0.,1.]))]
        full = study.Cohort(source=Data(),cap=None)
        cfg = {**copy.deepcopy(study.BASE),'epochs':2,'patience':3,'batch_size':2,
               'sampling':'balanced_patients','model_cfg':dict(num_channels=[4],kernel_size=3,dropout=.2)}
        monkeypatch.setattr(study,'ROOT',tmp_path)
        study.fit_candidate(tmp_path,'uninterrupted',cfg,full,full,42,'cpu')
        original_dump = study.dump
        def interrupt(path,value):
            original_dump(path,value)
            if path.name == 'history.json': raise InterruptedError('simulated interruption after durable epoch')
        monkeypatch.setattr(study,'dump',interrupt)
        with pytest.raises(InterruptedError):
            study.fit_candidate(tmp_path,'recovered',cfg,full,full,42,'cpu')
        monkeypatch.setattr(study,'dump',original_dump)
        study.fit_candidate(tmp_path,'recovered',cfg,full,full,42,'cpu')
        a = torch.load(tmp_path/'uninterrupted/best.pt',weights_only=True)
        b = torch.load(tmp_path/'recovered/best.pt',weights_only=True)
        assert all(torch.equal(a[key],b[key]) for key in a)
        assert study.read(tmp_path/'uninterrupted/result.json')['validation'] == study.read(tmp_path/'recovered/result.json')['validation']
    finally:
        torch.set_num_threads(previous_threads)
