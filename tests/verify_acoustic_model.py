"""OptiX and C ABI v2 integration. No captures, datasets or fixture profiles."""
import ctypes
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings/python"))
import acoustic_sim as ac
from acoustic_sim.scenes import make_box_mesh


def check_label_flow():
    # Exhaustive allowlist for label transport in device code. In particular
    # a hash seeded with the label would also violate invariance.
    allowed = {
        "uint32_t semantic_id;",
        "res.semantic_id = p11;",
        "optixSetPayload_11(hg->semantic_id);",
        "{apparent_range_m,n_w.x,n_w.y,n_w.z,tr.semantic_id,tr.instance_id,",
    }
    src = ROOT / "core/src"
    for folder in ("optix_pipeline", "physics", "cuda_kernels"):
        for path in (src / folder).iterdir():
            for line in path.read_text().splitlines():
                line = " ".join(line.split("//")[0].split())
                if "semantic_id" in line:
                    assert line in allowed, (path, line)


def visibility():
    # A horizontal launch at depth 4 m climbs 33.3 mm at x=10 m.
    # Rx rises ~200 mm before reception. Halfway back, the connecting
    # arc dips ~8.3 mm below its chord. Only the lower 4 mm plate blocks it.
    scene = ac.AcousticScene()
    scene.set_environment(ac.AcousticSSPProfile([0, 8], [1496, 1504], turbidity_backscatter=0))
    cfg = ac.AcousticSonarConfig(mode=ac.AcousticMode.CUSTOM, num_elements=16,
                                num_beams=1, num_range_bins=256, rays_per_beam=1, max_bounces=1,
                                azimuth_fov_deg=.00001, elevation_fov_deg=20,
                                range_min_m=0, range_max_m=12, output_mask=29)
    sensor = ac.AcousticSensor(scene, cfg)
    scene.upsert_mesh(make_box_mesh((10.125, 0, -4), (.25, 2, 2), 1, 1, 13, 1))
    pose = ac.AcousticPoseMotion(ac.make_pose_matrix(0, 0, -4), linear_vel_mps=(0, 0, 15))
    for height in [None, -3.8833, -3.89166]:
        if height is not None:
            scene.upsert_mesh(make_box_mesh((5, 0, height), (.01, 1, .004), 2, 1, 14, 2))
        ping = sensor.render_ping(pose, clean=True)
        peak = abs(ping["clean_iq"]).max()
        if height is None:
            reference = peak
            assert reference > 0
        else:
            assert peak == (reference if height == -3.8833 else 0)
        assert ping["gt_semantic_instance"][..., 0].max() == (13 if peak else 0)
    print("OptiX moving return: chord blocker transparent, arc blocker suppressed IQ and GT")
    sensor.close()
    scene.close()


def multipath():
    # A 45 degree plate sends the ray down to a diffuse floor. The
    # receiver is connected to that second hit through a stratified column.
    scene = ac.AcousticScene()
    scene.set_environment(ac.AcousticSSPProfile([0, 8], [1496, 1504], turbidity_backscatter=0))
    cfg = ac.AcousticSonarConfig(mode=ac.AcousticMode.CUSTOM, num_elements=16, num_beams=1,
                                random_seed=3, num_range_bins=512, rays_per_beam=1,
                                max_bounces=2, azimuth_fov_deg=10, elevation_fov_deg=70,
                                range_min_m=0, range_max_m=4, output_mask=29)
    sensor = ac.AcousticSensor(scene, cfg)
    scene.register_materials([ac.AcousticMaterial(8, 9e6, .95, .05, .0001),
                              ac.AcousticMaterial(9, 9e6, 0, 1, .0001)])
    plate = np.array([[1.8, -4, -3.8], [1.8, 4, -3.8], [2.2, 4, -4.2], [2.2, -4, -4.2]])
    scene.upsert_mesh(ac.AcousticMesh(1, plate, np.array([[0, 1, 2], [0, 2, 3]]), np.array([8, 8])))
    scene.upsert_mesh(make_box_mesh((2, 0, -5.125), (4, 6, .25), 2, 9, 14, 2))
    pose = ac.AcousticPoseMotion(ac.make_pose_matrix(0, 0, -4))
    open_iq = sensor.render_ping(pose, clean=True)["clean_iq"]
    scene.upsert_mesh(make_box_mesh((1, 0, -4.5), (.1, 1, .2), 3, 1, 15, 3))
    blocked = sensor.render_ping(pose, clean=True)["clean_iq"]
    sensor.update_config(replace(cfg, max_bounces=1))
    direct = sensor.render_ping(pose, clean=True)["clean_iq"]
    assert abs(open_iq[300:]).max() > 0 and abs(direct).max() > 0
    assert np.array_equal(blocked, direct) and not direct[300:].any()
    print("OptiX stationary two-bounce return suppressed by a return-leg blocker")
    sensor.close()
    scene.close()


def main():
    check_label_flow()
    visibility()
    multipath()
    scene = ac.AcousticScene()
    scene.set_environment(ac.AcousticSSPProfile([0, 3], [1499, 1502], turbidity_backscatter=0))
    cfg = ac.AcousticSonarConfig(mode=ac.AcousticMode.CUSTOM, num_elements=16, num_beams=1,
                                num_range_bins=128, rays_per_beam=1, max_bounces=2,
                                center_freq_hz=2.1e6, azimuth_fov_deg=.00001,
                                element_pitch_m=1e-9, range_min_m=0, range_max_m=2,
                                output_mask=29, self_noise_level=0)
    sensor = ac.AcousticSensor(scene, cfg)
    # Reject both an old layout and an unavailable backend, including updates.
    for field, value in (("api_version", 1), ("struct_size", 4), ("backend", 0), ("receiver", 1)):
        bad = cfg.to_c()
        setattr(bad, field, value)
        assert scene._lib.acoustic_update_sensor_config(sensor._handle, ctypes.byref(bad)) != 0
    pose = ac.AcousticPoseMotion(ac.make_pose_matrix(0, 0, -1, pitch_deg=90))
    pose.transform_4x4[:3, 0] = [0, 0, -1]
    pose.transform_4x4[:3, 2] = [1, 0, 0]
    scene.upsert_mesh(make_box_mesh((0, 0, -2.125), (2, 2, .25), mesh_id=1,
                                    material_id=8, semantic_id=160, instance_id=1))
    physics = ac.AcousticAdvancedPhysicsConfig(elem_phase_mismatch_rad=0, phase_aberration_rad=0,
                                                ambient_noise_pressure=0, range_sidelobe_level=0)
    sensor.set_advanced_physics(physics)
    scene.register_materials([ac.AcousticMaterial(8, 9e6, 1., 0., 0., longitudinal_speed_mps=4000.)])
    ping = sensor.render_ping(pose, clean=True)
    iq = ping["clean_iq"]
    assert np.isfinite(iq).all() and abs(iq).max() > 0
    assert np.array_equal(iq, ping["beam_iq"])
    assert np.array_equal(ping["clean_polar"], ping["polar_intensity"])
    assert np.count_nonzero(ping["gt_range_normal"][..., 0]) == 1
    phase = np.angle(complex(iq.flat[abs(iq).argmax()]) *
                     np.exp(-2j*np.pi*2.1e6*2*np.log1p(1/1500)), deg=True)
    print(f"OptiX vertical 2.1 MHz error {phase:.7f} deg")
    assert abs(phase) < .1
    # Exercise stationary rough scattering as well as the mirror and paired fork.
    scene.register_materials([ac.AcousticMaterial(8, 9e6, .5, .5, .001)])
    physics.ambient_noise_pressure = .001
    sensor.set_advanced_physics(physics)
    baseline = sensor.render_ping(pose, clean=True, noise_seed=11)
    assert not np.array_equal(iq, baseline["clean_iq"])
    for label in (1, 161, 162, 166, 999):
        scene.upsert_instance(1, 1, label)
        test = sensor.render_ping(pose, clean=True, noise_seed=11)
        assert test["gt_semantic_instance"][..., 0].max() == label
        assert np.array_equal(test["clean_iq"], baseline["clean_iq"])
        assert np.array_equal(test["beam_iq"], baseline["beam_iq"])
    test = sensor.render_ping(pose, clean=True, noise_seed=12)
    assert np.array_equal(test["clean_iq"], baseline["clean_iq"])
    assert not np.array_equal(test["beam_iq"], baseline["beam_iq"])
    layer = ac.AcousticStructure(model=ac.AcousticReflectionModel.ELASTIC_LAYER,
                                 shear_speed_mps=1100, thickness_m=.001, backing=ac.AcousticBacking.AIR)
    scene.register_materials([ac.AcousticMaterial(8, 9e6, .5, .5, .001,
                                                  longitudinal_speed_mps=4000, structure=layer)])
    changed = sensor.render_ping(pose, clean=True)
    assert not np.array_equal(changed["clean_iq"], baseline["clean_iq"])
    print("6 labels, identical clean and noisy IQ. Material and receiver seed controls passed")
    sensor.close()
    # First request the fork after shrinking the shared device pool.
    large = replace(cfg, num_beams=32)
    sensor = ac.AcousticSensor(scene, large)
    sensor.render_ping(pose)
    for beams in (4, 32):
        sensor.update_config(replace(cfg, num_beams=beams))
        resized = sensor.render_ping(pose, clean=True)
        assert resized["clean_iq"].shape == (128, beams)
        assert np.isfinite(resized["clean_iq"]).all()
    try:
        sensor.set_advanced_physics(ac.AcousticAdvancedPhysicsConfig(pulse_length_m=0))
    except RuntimeError:
        pass
    else:
        raise AssertionError("zero pulse accepted")
    sensor.close()
    scene.close()


if __name__ == "__main__":
    main()
