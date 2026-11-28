"""The MSE graph's value (bench/job/mse.py): the avit package's validation loss (validate.py) on outputs standardised with statistics fitted as
fit_stats.py fits them, kept once per task view and teacher, and the series the table page draws from it."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from bench.job import mse

G, D = 4, 6


def stats(seed: int = 0) -> mse.Stats:
    g = torch.Generator().manual_seed(seed)
    return mse.Stats(torch.randn(G * G, D, generator=g), torch.rand(G * G, D, generator=g) + 0.5, 10)


def test_the_value_is_validate_mse_of_the_standardised_pair():
    """validate.py: mse(std(prediction), std(teacher)) = mean over cells and channels of the squared difference; per sample here."""
    s = stats()
    out, target = torch.randn(3, G, G, D), torch.randn(3, G, G, D)
    flat = lambda x: (x.reshape(3, G * G, D) - s.mean) / s.std  # noqa: E731
    expected = (flat(out) - flat(target)).pow(2).mean((1, 2))
    assert torch.allclose(s.per_sample(out, target), expected, atol=1e-6)
    assert torch.allclose(s.per_sample(target, target), torch.zeros(3))
    # predicting each position's mean scores the teacher's own standardised variance: 1.0 when the statistics are the target's
    teacher = torch.randn(4000, G, G, D) * 3 + 1
    fitted = mse.Stats(teacher.reshape(-1, G * G, D).mean(0), teacher.reshape(-1, G * G, D).std(0, unbiased=False), 4000)
    assert float(fitted.per_sample(fitted.mean.reshape(1, G, G, D).expand(4000, G, G, D), teacher).mean()) == pytest.approx(1.0, abs=1e-4)


def test_a_video_is_the_mean_of_its_frames():
    s = stats(1)
    features, teacher = np.random.default_rng(0).normal(size=(2, 5, G, G, D)).astype(np.float32)
    frames = s.per_sample(torch.from_numpy(features), torch.from_numpy(teacher))
    assert s.video(features, teacher) == pytest.approx(float(frames.mean()), rel=1e-5)


def test_the_statistics_follow_fit_stats():
    """2,048 scenes in the order seed 777 gives (all when fewer), mean and std per position and channel in double, variance floored."""
    data = torch.randn(3000, G, G, D, dtype=torch.float64) * 2 + 5
    asked = []

    def features_of(chosen):
        asked.extend(chosen)
        return data[chosen]

    mean, std, n = mse.fit(3000, features_of)
    chosen = mse.drawn(3000)
    assert n == mse.SCENES == len(chosen) and sorted(asked) == chosen and chosen == mse.drawn(3000)
    picked = data[chosen].reshape(n, G * G, D)
    assert torch.allclose(mean.double(), picked.mean(0), atol=1e-5) and torch.allclose(std.double(), picked.std(0, unbiased=False), atol=1e-5)
    assert mse.drawn(7) == list(range(7))
    _, flat_std, _ = mse.fit(5, lambda chosen: torch.ones(len(chosen), G, G, D))
    assert torch.allclose(flat_std, torch.full((G * G, D), 1e-4))      # fit_stats.py's clamp(min=1e-8) before the square root


def test_the_statistics_are_kept_once_per_task(tmp_path):
    """Fitted once and kept: a later job reads the file, and a second writer never replaces the first one's."""
    first = mse.load_or_fit(tmp_path, "davis", 20, lambda chosen: torch.randn(len(chosen), G, G, D))
    path = tmp_path / "mse_stats" / "davis.pt"
    assert path.exists() and first.path == path and first.record()["scenes"] == 20

    def never(chosen):
        raise AssertionError("refitted although the file is there")

    again = mse.load_or_fit(tmp_path, "davis", 20, never)
    assert torch.equal(again.std, first.std)
    other = mse.load_or_fit(tmp_path, "davis_whole", 20, lambda chosen: torch.zeros(len(chosen), G, G, D))      # each view its own file
    assert not torch.equal(other.std, first.std)
    loose = mse.load_or_fit(None, "davis", 20, lambda chosen: torch.randn(len(chosen), G, G, D))      # no store: fitted, not kept
    assert loose.path is None
    assert not list((tmp_path / "mse_stats").glob("*.tmp*"))


def test_the_mse_graph_follows_the_shown_rows(monkeypatch):
    """The MSE graph is drawn as the cosine graph: the shown rows along the GFLOPs of their own look policy, named alike."""
    from bench import site

    model = "m@1~0"
    monkeypatch.setattr(site.record, "flops_of", lambda found, policy=None, task=None: {"per_look": 10.0 if policy != "C2F" else 20.0, "read": 2.0} if found == model else None)
    costs = {"glimpse_models": {}, "one_pass": {}}
    rows = [{"model_id": model, "label": "m", "policy": "R-IID", "state": "keep", "head": "own", "budget": f"K={k}", "value": 40.0, "roles": ["best"] if k == 4 else [],
             "cosine": 0.9, "mse": 0.5 - k / 100} for k in (1, 4)]
    assert site.cosine_series("davis", rows, costs, field="mse") == [{"name": "m, R-IID keep", "group": "model", "model_id": model, "points": [[12.0, 0.49, "K=1"], [42.0, 0.46, "K=4"]]}]
    still = [{"model_id": model, "label": "m", "policy": "C2F", "state": None, "head": "probe", "budget": "21", "value": 45.0, "roles": ["best"],
              "mse_curve": [[1, 0.6], [2, 0.4]]}]
    assert site.cosine_series("ade_square", still, costs, field="mse")[0]["points"] == [[22.0, 0.6, "glimpse 1"], [42.0, 0.4, "glimpse 2"]]
    assert site.cosine_series("ade_square", still, costs) == []      # no cosine recorded: no cosine series
