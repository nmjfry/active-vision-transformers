"""Adapter.set_passes finds avit's passes per look through the entry and the benchmark's token cut."""
from __future__ import annotations

from bench.job.adapter import passes_holder


class Glimpser:
    fov = encoder = None


class Model:                 # avit inference.Model: passes read at each look, beside its glimpser
    def __init__(self):
        self.glimpser, self.passes = Glimpser(), 3


class Entry:                 # the folder's avit_bench.AViT
    def __init__(self):
        self.model = Model()


class Cut:                   # tokens.TokenCut: keeps the entry as inner and a glimpser of its own
    def __init__(self, inner):
        self.inner, self.glimpser = inner, Glimpser()


def test_the_passes_are_found_through_the_entry_and_the_cut():
    entry = Entry()
    assert passes_holder(getattr(Cut(entry), "inner")) is entry.model
    assert passes_holder(entry) is entry.model


def test_a_model_without_passes_has_no_holder():
    class Other:
        def __init__(self):
            self.glimpser, self.passes = Glimpser(), True       # not an int count
    assert passes_holder(Other()) is None and passes_holder(object()) is None


FAKE_PASSES_ENTRY = '''
import torch

class Glimpser:
    fov = encoder = None

class Inner:
    def __init__(self):
        self.glimpser, self.passes = Glimpser(), 3

class Entry:
    def __init__(self):
        self.model = Inner()

    def run(self, scenes, fixations, counts, state=None, return_canvas=True, standardised=False):
        value = float(self.model.passes)
        return {"features": torch.full((len(scenes), len(counts), 32, 32, 768), value), "state": state}

def load(path, device="cuda"):
    return Entry()
'''


def test_every_adapter_of_a_job_applies_its_passes(tmp_path):
    """bench/job/run.py puts --passes in the record as job_passes: an Adapter built from it (the main process's or a tracking
    worker's own) runs that number, and one built from the record alone the checkpoint's."""
    from bench.job.adapter import Adapter

    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "fake_passes_entry.py").write_text(FAKE_PASSES_ENTRY)
    record = {"scene_px": 512, "output_grid": 32, "entry": "fake_passes_entry"}
    assert Adapter(tmp_path, record, "cpu").model.model.passes == 3
    assert Adapter(tmp_path, {**record, "job_passes": 1}, "cpu").model.model.passes == 1
