"""bench latency --device nano: the export's replacements give the same values as what they replace, and the runner's record charges
each look policy as the RTX 5090's latency.json does."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from bench.nano import export, run


def test_the_gathered_grid_sample_is_grid_sample():
    g = torch.Generator().manual_seed(0)
    table = torch.randn(1, 64, 32, 32, generator=g)
    for padding in ("border", "zeros"):
        for corners in (False, True):
            places = torch.rand(1, 1, 172, 2, generator=g) * 2.6 - 1.3        # inside, across the edges and outside
            expected = F.grid_sample(table, places, mode="bilinear", padding_mode=padding, align_corners=corners)
            assert torch.allclose(export.grid_sample_gathers(table, places, "bilinear", padding, corners), expected, atol=1e-5)


def test_the_topk_order_is_the_stable_argsort_of_the_mask():
    g = torch.Generator().manual_seed(1)
    for _ in range(20):
        invalid = (torch.rand(1, 172, generator=g) < 0.6).to(torch.uint8)
        assert torch.equal(export.stable_order(invalid), torch.argsort(invalid, dim=-1, stable=True))


def test_the_tiled_integral_image_is_the_int32_cumsum():
    g = torch.Generator().manual_seed(2)
    for fill in ("random", "white"):
        win = torch.randint(0, 256, (1, 3, 1280, 1280), generator=g) if fill == "random" else torch.full((1, 3, 1280, 1280), 255)
        padded = F.pad(win, (1, 0, 1, 0))
        expected = padded.cumsum(-1, dtype=torch.int32).cumsum(-2, dtype=torch.int32).flatten(2)
        assert torch.equal(export.integral_tiled(padded.float()), expected)


def test_the_field_window_is_the_padded_scene_about_the_fixation():
    g = torch.Generator().manual_seed(3)
    scene = torch.randint(0, 256, (1, 3, 512, 720), generator=g, dtype=torch.int32)
    field = export.Field(1280, 640)
    for fix in ([0, 0], [719, 511], [360, 256], [5, 500]):
        fx = torch.tensor([fix])
        pad = F.pad(scene, (640, 640, 640, 640))
        win = pad[:, :, fix[1]:fix[1] + 1280, fix[0]:fix[0] + 1280]
        expected = F.pad(win, (1, 0, 1, 0)).cumsum(-1, dtype=torch.int32).cumsum(-2, dtype=torch.int32).flatten(2)
        assert torch.equal(field(scene, fx), expected)


def test_the_pooling_by_products_is_adaptive_average_pooling():
    x = torch.randn(1, 768, 45, 45, generator=torch.Generator().manual_seed(4))
    assert torch.allclose(export.adaptive_pool_mm(x, 32), F.adaptive_avg_pool2d(x, 32), atol=1e-6)


def timing(ms, clock=921.6, temp=45.0):
    return {"median_ms": ms, "gpu_clock_mhz": {"min": clock}, "gpu_temp_c_max": temp}


DEVICE = {"l4t": "R32.7.5", "tensorrt": "8.2.1.8"}


def test_a_policy_is_charged_the_mean_of_its_looks_times():
    plan = {"model_id": "m", "policies": {"R-IID": [[51, 60], [60, 60]], "C2F": [[51, 51], [51, 51]], "Obj": [[60, 60], [60, 60]]},
            "accuracy": {}, "cut": None, "tokens": None, "passes": 1, "scene_wh": [512, 512]}
    progress = {"looks": {"51": timing(100.0), "60": timing(120.0)}, "fixed": {}, "read": timing(20.0), "accuracy": {}}
    found = run.latency_record(plan, progress, DEVICE, tracker_ms=None)
    assert found["policies"]["R-IID"]["per_sequence_ms"] == [110.0, 120.0]
    assert found["per_look_ms"] == pytest.approx(115.0)
    assert found["policies"]["C2F"]["per_look_ms"] == pytest.approx(100.0)
    assert found["read_ms"] == 20.0
    assert "Obj" not in found["policies"] and found["box_policies_waiting_for_the_tracker"] == ["Obj"]
    with_tracker = run.latency_record(plan, progress, DEVICE, tracker_ms=30.0)
    assert with_tracker["policies"]["Obj"]["read_ms"] == pytest.approx(50.0)
    assert with_tracker["policies"]["Obj"]["per_look_ms"] == pytest.approx(120.0)


def test_a_canvit_look_adds_its_scene_preparation_over_a_sequence_and_the_guided_policy_its_probe():
    plan = {"model_id": "c", "policies": {"C2F": [[0] * 17] * 8, "R-IID": [[0] * 17] * 8}, "guided": {"policy": "EG-C2F", "base": "C2F"},
            "accuracy": {}, "cut": None, "tokens": None, "passes": 1, "scene_wh": [512, 512]}
    progress = {"looks": {}, "fixed": {"look": timing(170.0), "prepare": timing(3.4), "probe": timing(5.0)}, "read": timing(16.0), "accuracy": {}}
    found = run.latency_record(plan, progress, DEVICE, tracker_ms=None)
    assert found["per_look_ms"] == pytest.approx(170.2)
    assert found["policies"]["EG-C2F"]["per_look_ms"] == pytest.approx(175.2)
    assert found["policies"]["EG-C2F"]["read_ms"] == pytest.approx(11.0)
