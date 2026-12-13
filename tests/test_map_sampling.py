from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from backend.simulation import map_sampling
from backend.simulation.map_sampling import (
    HOME,
    classify_patch,
    geo_point,
    ground_down,
    next_stratum,
)
from backend.simulation.nearfield import NearfieldScene, intended_detection


def test_hard_environment_quota_ignores_reset_retries():
    weights = {"forest": 0.7, "open": 0.2, "rough": 0.1}
    rows = []
    for index in range(10):
        kind = next_stratum(weights, rows, "aotai")
        row = dict(
            run_id=str(index),
            episode_id=str(index),
            group_id="aotai",
            sampling_stratum=kind,
        )
        rows += [row, {**row, "run_id": f"reset-{index}"}]
    assert Counter(row["sampling_stratum"] for row in rows[::2]) == Counter(
        forest=7, open=2, rough=1
    )


def test_grass_and_rough_slope_are_not_called_forest():
    assert classify_patch(0, 0) == "open"
    assert classify_patch(0, 25) == "rough"
    assert classify_patch(0.4, 0) == "forest"


def test_ground_below_canopy_is_used_without_adding_ue_origin_twice():
    api = SimpleNamespace(GeoPoint=SimpleNamespace)
    a = geo_point(api, (0, 0, 0), (0, 0, -16000))
    assert a.latitude == pytest.approx(HOME[0], abs=1e-7)
    assert a.altitude == pytest.approx(HOME[2], abs=0.001)
    client = Mock()
    client.simTestLineOfSightBetweenPoints.side_effect = lambda a, b: (
        b.altitude < HOME[2]
    )
    down = ground_down(client, api, (0, 0), -20, (0, 0, -16000))
    assert down == pytest.approx(0, abs=0.02)
    client.simTestLineOfSightBetweenPoints.return_value = True
    client.simTestLineOfSightBetweenPoints.side_effect = None
    with pytest.raises(ValueError, match="ground collision"):
        ground_down(client, api, (0, 0), -20, (0, 0, 0))


def test_first_hit_confidence_default_is_unified_with_optional_legacy_pose_check():
    hit = dict(confidence=0.5, pose_supported=True, ned_m=(1, 2, 3))
    assert intended_detection({"detections": [hit]}, (1, 2, 3)) == hit
    assert (
        intended_detection({"detections": [hit]}, (1, 2, 3), min_confidence=0.55)
        is None
    )
    assert (
        intended_detection({"detections": [hit]}, (1, 2, 3), min_confidence=0.45) == hit
    )
    assert (
        intended_detection(
            {"detections": [{**hit, "pose_supported": False}]},
            (1, 2, 3),
            min_confidence=0.45,
        )
        is None
    )
    assert (
        intended_detection(
            {"detections": [{**hit, "pose_supported": False}]},
            (1, 2, 3),
            min_confidence=0.4,
            require_pose=False,
        )
        is not None
    )


def test_stratum_weights_are_validated():
    with pytest.raises(ValueError):
        NearfieldScene(center_ned_m=(0, 0, 0), strata={"forest": float("nan")})


def test_checkpoint_scene_fingerprint_survives_json_numeric_normalization():
    import json

    scene = NearfieldScene(center_ned_m=(0, 0, 0)).model_copy(
        update={
            "center_ned_m": (360, -360, 50),
            "fixed_person_ned_m": (356.2, -359.5, 50),
        }
    )
    restored = NearfieldScene.model_validate(json.loads(scene.model_dump_json()))
    assert scene.fingerprint("aotai2800") == restored.fingerprint("aotai2800")


def test_failed_acquisitions_do_not_satisfy_the_forest_training_quota():
    rows = [dict(run_id="1", group_id="a", sampling_stratum="forest", status="failed")]
    assert next_stratum({"forest": 0.7, "open": 0.3}, rows, "a") == "forest"


@pytest.mark.parametrize("recovers", [True, False])
def test_atlas_waits_for_real_render_after_camera_reset(monkeypatch, recovers):
    black = SimpleNamespace(
        width=4, height=4, image_data_uint8=b"png", pixels=np.zeros((4, 4, 3))
    )
    ready = SimpleNamespace(**{**vars(black), "pixels": np.full((4, 4, 3), 89)})
    client = Mock()
    client.simGetImages.side_effect = [[black], [black], [ready]] if recovers else None
    client.simGetImages.return_value = [black]
    monkeypatch.setattr(map_sampling, "image_array", lambda response: response.pixels)
    monkeypatch.setattr(map_sampling.time, "sleep", lambda _: None)
    api = SimpleNamespace(
        ImageRequest=Mock(), ImageType=SimpleNamespace(Segmentation=5)
    )
    if recovers:
        assert np.array_equal(
            map_sampling.atlas_segmentation(client, api), ready.pixels
        )
        assert client.simGetImages.call_count == 3
    else:
        with pytest.raises(map_sampling.SceneStateError, match="black segmentation"):
            map_sampling.atlas_segmentation(client, api)
        assert client.simGetImages.call_count == 12


def test_reused_atlas_still_selects_different_sites_without_mutating_pools(monkeypatch):
    import random

    pools = {"open": [(0, 0, 0), (300, 0, 0), (600, 0, 0)]}
    build = Mock(
        return_value=dict(
            low=np.array([-900, -900, 0]),
            high=np.array([900, 900, 10]),
            width=1800,
            pools=pools,
        )
    )
    monkeypatch.setattr(map_sampling, "build_atlas", build)
    monkeypatch.setattr(map_sampling, "ground_down", lambda *a: 0)
    cache = {}
    first = map_sampling.select_region(
        None,
        None,
        (0, 0, 0),
        {"open": 1},
        previous=(0, 0, 0),
        rng=random.Random(0),
        atlas_cache=cache,
    )
    second = map_sampling.select_region(
        None,
        None,
        (0, 0, 0),
        {"open": 1},
        previous=first[1],
        rng=random.Random(0),
        atlas_cache=cache,
    )
    assert build.call_count == 1
    assert first[1] != (0, 0, 0) and first[1] != second[1]
    assert len(pools["open"]) == 3
