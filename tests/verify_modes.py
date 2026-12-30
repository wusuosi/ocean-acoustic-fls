"""Real GPU pings, with no host project or recordings required."""
from contextlib import closing
from dataclasses import replace
import json
import sys

import numpy as np

import acoustic_sim as ac
from acoustic_sim.agc import GainTrace
from acoustic_sim.scenes import make_box_mesh


def config(hf):
    rx = ac.AcousticReceiverCalibration(
        range_m=[0, 4], gain=[1, 1], noise_rms=.00188 if hf else .00012,
        negative_tail_probability=.02, tail_scale_db=6, attack_s=.04, release_s=.12,
        display_floor_db=-124, display_ceiling_db=-46 if hf else -42,
        max_gain_db=.55 if hf else 6, headroom_db=3, gamma=2, lna_knee=.1 if hf else 0)
    return ac.AcousticSonarConfig(
        mode=ac.AcousticMode.M1200D_HF_2100KHZ if hf else ac.AcousticMode.M1200D_LF_1200KHZ,
        num_elements=160 if hf else 256, element_pitch_m=1500/(4.2e6 if hf else 2.4e6),
        pulse_length_m=.00225 if hf else .0045, num_beams=64, num_range_bins=128,
        rays_per_beam=64, max_bounces=1, range_max_m=4, receiver=rx,
        output_mask=29 | ac.AcousticOutputFlags.CHANNEL_IQ, self_noise_level=.95 if hf else 0)


def pose(x, time=0):
    transform = np.eye(4)
    transform[0, 3] = x
    return ac.AcousticPoseMotion(transform, timestamp_sec=time)


def weak(scene):
    cfg = config(False)
    with closing(ac.AcousticSensor(scene, cfg)) as device:
        device.set_advanced_physics(ac.AcousticAdvancedPhysicsConfig(
            ambient_noise_pressure=0, kaiser_beta=2.1, elevation_sidelobe_strength=1))
        # Keep the original target: its peak now enters the soft knee.
        knee = device.render_ping(pose(-1), clean=True)
        # Quarter reflected power = half pressure, without changing the PDF.
        scene.register_materials([ac.AcousticMaterial(8, 1.5001e6, .5, .5, .0001,
                                                      transmission_loss=.75)])
        lifted = device.render_ping(pose(-1), clean=True, reset=True)
        np.testing.assert_allclose(lifted["clean_iq"], .5*knee["clean_iq"], atol=2.e-8)
        strong = device.render_ping(pose(-.1), clean=True, reset=True)
        device.update_config(replace(cfg, receiver=replace(cfg.receiver, max_gain_db=0)))
        control = device.render_ping(pose(-1), clean=True)
        for key in ("clean_iq", "beam_iq"):
            assert lifted[key].tobytes() == control[key].tobytes()
        # Test the actual echo peak, never an empty gate at the boost cap.
        def peak(p):
            return np.unravel_index(abs(p["clean_iq"]).argmax(), p["clean_iq"].shape)
        row, beam = peak(lifted)
        assert abs(lifted["clean_iq"][row, beam]) > 0
        for name in ("noisy_gain", "free_gain"):
            def db(p):
                return 20*np.log10(float(getattr(p["receiver_state"], name)[peak(p)[0]]))
            print(name, "LF weak control/boost, strong dB", db(control), db(lifted), db(strong))
            print(name, "original LF soft knee dB", db(knee))
            assert 0 < db(knee) < 6
            assert db(control) == 0 and abs(db(lifted)-6) < 5e-5 and db(strong) < 0
        for name in ("clean_fixed", "clean_free", "noisy_display"):
            assert 0 < control[name][row, beam] < lifted[name][row, beam] < 255


def stats(scene):
    cfg = config(True)
    trace = GainTrace(cfg.receiver.max_gain_db)
    snapshots = []
    with closing(ac.AcousticSensor(scene, cfg)) as device:
        ids = [0, 1, 2, 8, 9]
        for i, x in zip(ids, (0, -1, -.1, -2, 0)):
            state = device.render_ping(pose(x, .05*i), clean=True, reset=i == 8)["receiver_state"]
            trace.append(i, state)
            snapshots.append(state)
        report = json.loads(json.dumps(trace.report(), allow_nan=False))
        assert [p["raw_id"] for p in report["pings"]] == ids
        for name in ("noisy", "free"):
            db = 20*np.log10(np.array([getattr(s, name+"_gain") for s in snapshots], float))
            results = report["summary"][name]
            print(name, results)
            for i, ping in enumerate(report["pings"]):
                row = ping[name]
                np.testing.assert_allclose([row[k+"_db"] for k in ("min", "p5", "p50", "p95", "max")],
                                           np.percentile(db[i], [0, 5, 50, 95, 100]))
                assert row["lower_fraction"] == 0
                assert row["upper_fraction"] == np.mean(abs(db[i]-.55) <= 5e-5)
                if i in (0, 3):
                    assert row["delta_n"] == 0 and row["mean_abs_delta_db"] is None
                else:
                    delta = abs(db[i]-db[i-1])
                    np.testing.assert_allclose([row["max_abs_delta_db"], row["mean_abs_delta_db"]],
                                               [delta.max(), delta.mean()])
            delta = abs(np.diff(db, axis=0)[[0, 1, 3]])
            assert delta.max() > .1 and delta.mean() > 0 and results["delta_n"] == delta.size
            np.testing.assert_allclose([results["max_abs_delta_db"], results["mean_abs_delta_db"]],
                                       [delta.max(), delta.mean()])
        # Exercise the numerical attenuation floor on an extreme overload.
        device.update_config(replace(cfg, receiver=replace(cfg.receiver,
                              display_floor_db=-400, display_ceiling_db=-300)))
        floor = GainTrace(cfg.receiver.max_gain_db)
        floor.append(0, device.render_ping(pose(0), clean=True)["receiver_state"])
        for row in floor.report()["summary"].values():
            assert row["lower_fraction"] > 0 and abs(row["min_db"]+120) < 5.e-5


def window_cache(scene):
    # The Kaiser table is shared across sensors on a GPU. Capture a cold
    # reference *before* poisoning the cache with an almost identical taper.
    new = config(True)
    old = replace(config(False), num_elements=new.num_elements)
    target = ac.AcousticAdvancedPhysicsConfig(kaiser_beta=1.35, pulse_length_m=new.pulse_length_m)
    with closing(ac.AcousticSensor(scene, new)) as cold, closing(ac.AcousticSensor(scene, old)) as hot:
        cold.set_advanced_physics(target)
        reference = cold.render_ping(pose(0), clean=True)
        for beta in (3., 1.3500009):
            hot.set_advanced_physics(ac.AcousticAdvancedPhysicsConfig(kaiser_beta=beta))
            hot.render_ping(pose(0), clean=True)
        hot.update_config(new)
        hot.set_advanced_physics(target)
        actual = hot.render_ping(pose(0), clean=True)
        for key in ("clean_iq", "beam_iq", "clean_fixed", "clean_free", "noisy_display"):
            assert actual[key].tobytes() == reference[key].tobytes(), key
        print("same element count, sub-micro beta change: cold reference exact")


def switch(scene):
    window_cache(scene)
    for hf in (True, False):
        old, new = config(not hf), config(hf)
        for custom in (False, True):
            if custom:
                old = replace(old, mode=ac.AcousticMode.CUSTOM, center_freq_hz=1.2e6 if hf else 2.1e6)
                new = replace(new, mode=ac.AcousticMode.CUSTOM, center_freq_hz=2.1e6 if hf else 1.2e6)
            with closing(ac.AcousticSensor(scene, old)) as hot, closing(ac.AcousticSensor(scene, new)) as cold:
                hot.set_advanced_physics(ac.AcousticAdvancedPhysicsConfig(
                    pulse_length_m=.021, kaiser_beta=8, phase_aberration_rad=.9,
                    noise_fir_tap=.85, num_subbands=3, fractional_bandwidth=.42))
                for j in range(3):
                    hot.render_ping(pose(-.1, 1+j), clean=True, noise_seed=73)
                hot.update_config(new)
                for j in range(3):
                    # No caller-side reset, seed override or profile reapply.
                    a, b = [s.render_ping(pose(-.1*j, j*.05), clean=True) for s in (hot, cold)]
                    assert np.count_nonzero(b["clean_iq"]) and np.count_nonzero(b["noisy_display"])
                    for k, v in b.items():
                        if isinstance(v, np.ndarray):
                            assert v.shape == a[k].shape and v.dtype == a[k].dtype and v.tobytes() == a[k].tobytes(), k
                    for k in ("noisy_gain", "free_gain"):
                        assert getattr(a["receiver_state"], k).tobytes() == getattr(b["receiver_state"], k).tobytes()
                    for p in (a, b):
                        state = p["receiver_state"]
                        assert state.seed == new.random_seed and state.next_ping == j+1
                print("custom" if custom else "preset", "LF->HF" if hf else "HF->LF", "3 bitwise pings")


if __name__ == "__main__":
    case = sys.argv[1]
    with closing(ac.AcousticScene()) as scene:
        scene.set_environment(ac.AcousticSSPProfile([0], [1500], turbidity_backscatter=0, sea_state=0))
        impedance = 1.5001e6 if case == "weak" else 9e6
        scene.register_materials([ac.AcousticMaterial(8, impedance, .5, .5, .0001)])
        scene.upsert_mesh(make_box_mesh((.61, 0, 0), (.08, .4, .4), 1, 8, 13, 1))
        {"weak": weak, "stats": stats, "switch": switch}[case](scene)
