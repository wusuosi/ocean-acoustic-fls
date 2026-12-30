"""Native R1/R2/R3 and nonlinear fork. No recorded data or Python detector."""
from contextlib import closing
from dataclasses import replace
import numpy as np

import acoustic_sim as ac
from acoustic_sim.scenes import make_box_mesh


def exact(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def check_baseband_fir():
    # With a vanishing aperture the centre beam has no steering delay.
    # The normalized lag must therefore be a/(1+a^2) after wideband focus.
    rx = ac.AcousticReceiverCalibration(
        range_m=[0, 3], gain=[1, 1], noise_rms=.002, negative_tail_probability=0,
        tail_scale_db=0, attack_s=.025, release_s=.15, display_floor_db=-160,
        display_ceiling_db=-48, max_gain_db=0, headroom_db=4, gamma=9, lna_knee=0)
    cfg = ac.AcousticSonarConfig(mode=ac.AcousticMode.CUSTOM, num_elements=16, num_beams=1,
        element_pitch_m=1.e-9, center_freq_hz=2100000, num_range_bins=352, rays_per_beam=1,
        range_min_m=0, range_max_m=1.02, max_bounces=1, self_noise_level=0, output_mask=5, receiver=rx)
    with closing(ac.AcousticScene()) as scene:
        scene.set_environment(ac.AcousticSSPProfile([0], [1500], turbidity_backscatter=0, sea_state=0))
        scene.register_materials([ac.AcousticMaterial(8, 9e6, .5, .5, .0001)])
        scene.upsert_mesh(make_box_mesh((2, 0, 0), (.01, .1, .1), 1, 8, 13, 1))
        with closing(ac.AcousticSensor(scene, cfg)) as sensor:
            for tap in (0., .5):
                sensor.set_advanced_physics(ac.AcousticAdvancedPhysicsConfig(
                    ambient_noise_pressure=0, noise_fir_tap=tap, fractional_bandwidth=.3, num_subbands=5))
                pings = [sensor.render_ping(ac.AcousticPoseMotion(np.eye(4), timestamp_sec=.1*i),
                         clean=True, reset=i==0) for i in range(48)]
                assert not any(p['clean_iq'].any() for p in pings)
                x = np.stack([p['beam_iq'][:, 0] for p in pings])[:, 1:]
                power = np.mean(abs(x)**2)
                lag = np.mean(x[:, 1:] * x[:, :-1].conj()) / power
                print(f"R1 tap {tap}, focused IQ lag {lag}, power {power}")
                assert abs(lag - tap/(1 + tap*tap)) < .025
                if tap == 0:
                    reference = power
                else:
                    assert abs(power / reference - 1) < .03


            # An independent platform component shares slow time across
            # pings. Compare focused IQ, before any AGC or DN mapping.
            def covariance(level):
                sensor.update_config(replace(cfg, self_noise_level=level))
                seq = [sensor.render_ping(ac.AcousticPoseMotion(np.eye(4), timestamp_sec=.1*j),
                       clean=True, reset=j == 0) for j in range(32)]
                assert not any(p["clean_iq"].any() for p in seq)
                z = np.stack([p["beam_iq"][:, 0] for p in seq])
                return [float((z[k:]*z[:-k].conj()).real.mean()/np.mean(abs(z)**2)) for k in (1, 24)]

            independent, coupled = covariance(0.), covariance(.8)
            print("R1 IQ lag 1/24 independent", independent, "with pickup", coupled)
            assert max(map(abs, independent)) < .05 and coupled[0] > .3 and abs(coupled[1]) < .1


def check_detector(rx, result, cfg):
    # Verify the first ping in physical pressure units, including both
    # sides of the knee. No detector excursions on this realization.
    p = abs(result["beam_iq"].astype(np.complex128))*result["response"][:, None]
    upper = rx.display_ceiling_db
    detector = (np.sum(p**4, axis=1)/min(4, p.shape[1]))**.25
    over = 20*np.log10(detector)+rx.max_gain_db+rx.headroom_db-upper
    reduction = np.where(over >= 3, over, np.maximum(over+3, 0)**2/12)
    # Independent delayed side-chain reference with clipped gate support.
    dr = (cfg.range_max_m-cfg.range_min_m)/cfg.num_range_bins
    before, after = (int(d/dr + .5) for d in (.035, .029))
    peak = np.array([reduction[max(0, i-before):i+after+1].max() for i in range(len(p))])
    assert np.any(peak/2 > reduction + 1)
    local, shared = (2/3)*reduction, (2/3)*peak
    coupled = np.maximum(shared/2, shared-5)
    assert np.any(coupled > np.maximum(local, shared/2))
    gain = rx.max_gain_db-np.maximum(local, coupled)
    assert np.ptp(gain) > 1.
    np.testing.assert_allclose(gain, 20*np.log10(result["receiver_state"].noisy_gain), atol=5e-5)
    drive = p*10**(gain[:, None]/20)
    limited = drive/(1+(drive/10**(upper/20))**4)**.25
    x = (20*np.log10(limited)-rx.display_floor_db)/(upper-rx.display_floor_db)
    dn = np.rint(255*np.clip(x, 0, 1)**rx.gamma)
    assert np.max(np.abs(dn-result["noisy_display"])) <= 1


def check_curvature(scene, cfg, pose):
    # ChannelIQ is the centre band before DAS. Compare every element with
    # zero curvature at the same pose, independently of the display and AGC.
    quiet = replace(cfg.receiver, noise_rms=0, lna_knee=0)
    cfg = replace(cfg, receiver=quiet, output_mask=5 | ac.AcousticOutputFlags.CHANNEL_IQ)
    with closing(ac.AcousticSensor(scene, cfg)) as device:
        def channel(rms):
            device.set_advanced_physics(ac.AcousticAdvancedPhysicsConfig(
                ambient_noise_pressure=0, phase_aberration_rad=rms,
                elem_phase_mismatch_rad=0, elem_gain_mismatch_std=0))
            return device.render_ping(pose, clean=True, reset=True)["channel_iq"]
        flat, bent = channel(0), channel(.15)
        assert np.all(abs(flat).max(axis=1) > 0)
        x = np.arange(cfg.num_elements) - (cfg.num_elements-1)/2
        shape = x**2 - np.mean(x**2)
        phi = .15 * shape / np.std(shape)
        np.testing.assert_allclose(bent, flat*np.exp(1j*phi[:, None]), rtol=2e-5,
                                   atol=1.e-7*abs(flat).max())
        print("ChannelIQ: centred unit-RMS curvature, no amplitude modulation")


def check_acquisition(scene, cfg, pose):
    """The optional suffix must never alter an original v2 upload."""
    import ctypes as ct
    base = ac.AcousticAdvancedPhysicsConfig
    full = ac.AcousticAdvancedAcquisitionConfig
    assert ct.sizeof(base) == 96 and full.tgc_exponent.offset == ct.sizeof(base)
    assert ct.sizeof(full) == 172 and full.layer.offset == 140
    assert full.resonance_fraction.offset == 164 and full.resonance_time_s.offset == 168
    rx = replace(cfg.receiver, negative_tail_probability=0, lna_knee=0)
    cfg = replace(cfg, receiver=rx, num_elements=160)
    opts = dict(ambient_noise_pressure=0, elevation_sidelobe_strength=1,
                fractional_bandwidth=.118, pulse_length_m=.0043)
    tgc = dict(tgc_exponent=1, tgc_start_m=.1, tgc_reference_m=.2, tgc_end_m=.4)
    with closing(ac.AcousticSensor(scene, cfg)) as sensor:
        def render(profile=None):
            if profile is not None:
                sensor.set_advanced_physics(profile)
            return sensor.render_ping(pose, clean=True, reset=True, noise_seed=11)

        original = render(base(**opts))
        zero = render(full(**opts))
        for key in ("beam_iq", "clean_iq", "clean_free", "clean_fixed", "noisy_display"):
            exact(original[key], zero[key])
        boosted = render(full(**opts, **tgc))
        # All hits are beyond 0.4 m. Acoustic pressure doubles, but R1
        # electronics stay unchanged. Check both paths before detection.
        exact(boosted["clean_iq"], 2*original["clean_iq"])
        for a in (original, boosted):
            assert np.any(a["clean_iq"])
        np.testing.assert_allclose(boosted["beam_iq"]-original["beam_iq"], original["clean_iq"], atol=1e-7)
        adc = render(full(**opts, **tgc, iq_full_scale=.25))
        q = .25/32768
        for key in ("beam_iq", "clean_iq"):
            for part in ("real", "imag"):
                x = getattr(boosted[key], part)
                # Signed zero is immaterial for integer IQ codes.
                np.testing.assert_array_equal(getattr(adc[key], part), q*np.clip(np.rint(x/q), -32768, 32767))
        profile = full(**opts, **tgc, iq_full_scale=.25, delay_step_s=1/18.5e6,
                       delay_rms_ns=7, delay_correlation_m=.0024, elevation_height_m=.00394)
        straight = render(profile)
        assert not np.array_equal(straight["clean_iq"], adc["clean_iq"])
        profile.elevation_steering_rad = .014
        steered = render(profile)
        assert not np.array_equal(steered["clean_iq"], straight["clean_iq"])
        profile.resonance_time_s = 5.8e-6
        exact(render(profile)["beam_iq"], steered["beam_iq"])
        profile.resonance_fraction = .14
        active = render(profile)
        assert not np.array_equal(active["clean_iq"], steered["clean_iq"])
        for bad in (dict(tgc_exponent=1), dict(iq_full_scale=float("nan")),
                    dict(delay_step_s=1e-15), dict(delay_rms_ns=2), dict(elevation_height_m=-1),
                    dict(elevation_steering_rad=.014),
                    dict(elevation_height_m=.003, elevation_steering_rad=float("nan")),
                    dict(elevation_height_m=.003, elevation_steering_rad=2),
                    dict(resonance_fraction=.25), dict(resonance_time_s=float("nan")),
                    dict(resonance_fraction=2, resonance_time_s=1e-5),
                    dict(resonance_fraction=.1, resonance_time_s=1e-5,
                         range_ring_strength=.2, range_ring_decay_m=.005),
                    dict(layer=ac.AcousticLayerSpectrum(grain_ratio=1))):
            try:
                sensor.set_advanced_physics(full(**opts, **bad))
            except RuntimeError:
                pass
            else:
                raise AssertionError(bad)
        exact(render()["beam_iq"], active["beam_iq"])
        # Recompute the no-noise branch through the complete nonlinear chain.
        cfg = replace(cfg, receiver=replace(rx, lna_knee=.003))
        sensor.update_config(cfg)
        paired = render(profile)
        sensor.update_config(replace(cfg, receiver=replace(cfg.receiver, noise_rms=0)))
        silent = render()
        exact(silent["beam_iq"], paired["clean_iq"])
        exact(silent["noisy_display"], paired["clean_free"])
        sensor.update_config(replace(cfg, receiver=rx))
        exact(render(base(**opts))["beam_iq"], original["beam_iq"])


def main():
    check_baseband_fir()
    rx = ac.AcousticReceiverCalibration(
        range_m=[0, .12, .39, .9, 3], gain=[.1, 2, .8, 1, 1],
        noise_rms=.002, negative_tail_probability=.3, tail_scale_db=12,
        attack_s=.025, release_s=.15, display_floor_db=-116, display_ceiling_db=-48,
        max_gain_db=24, headroom_db=4, gamma=1.2, lna_knee=.003)
    silent = replace(rx, noise_rms=0)
    cfg = ac.AcousticSonarConfig(mode=ac.AcousticMode.CUSTOM, num_elements=32, num_beams=64,
        num_range_bins=128, rays_per_beam=32, range_min_m=0, range_max_m=1, max_bounces=2,
        self_noise_level=0, output_mask=29, receiver=rx)
    adv = ac.AcousticAdvancedPhysicsConfig(ambient_noise_pressure=0, elem_crosstalk_coeff=.12)
    pose = ac.AcousticPoseMotion(np.eye(4), timestamp_sec=1.)
    with closing(ac.AcousticScene()) as scene:
        scene.set_environment(ac.AcousticSSPProfile([0], [1500], turbidity_backscatter=0, sea_state=0))
        scene.register_materials([ac.AcousticMaterial(8, 9e6, .5, .5, .0001)])
        scene.upsert_mesh(make_box_mesh((.61, 0, 0), (.08, .4, .4), 1, 8, 13, 1))
        check_curvature(scene, cfg, pose)
        check_acquisition(scene, cfg, pose)
        with closing(ac.AcousticSensor(scene, cfg)) as sensor:
            sensor.set_advanced_physics(adv)

            def render(dt=0., **kw):
                return sensor.render_ping(replace(pose, timestamp_sec=1.+dt), clean=True, **kw)

            def same(a, b):
                for k in ("beam_iq", "clean_iq", "clean_free", "clean_fixed", "noisy_display"):
                    exact(a[k], b[k])
                for k in ("noisy_gain", "free_gain"):
                    exact(getattr(a["receiver_state"], k), getattr(b["receiver_state"], k))

            a = render(reset=True, noise_seed=11)
            state = a["receiver_state"]
            assert state.next_ping == 1 and state.seed == 11
            assert (a["gt_surface"][..., 0] == 8).any()
            assert np.count_nonzero(a["clean_iq"]) and np.count_nonzero(a["clean_fixed"])
            original = a["polar_intensity"].copy()
            b = render(.02)
            exact(original, a["polar_intensity"])
            assert a["stats"] is not b["stats"]
            for field in ("gt_range_normal", "gt_semantic_instance"):
                assert not np.shares_memory(a[field], b[field])
            assert not np.array_equal(a["beam_iq"], b["beam_iq"])
            same(a, render(reset=True, noise_seed=11))
            c = render(reset=True, noise_seed=12)
            exact(a["clean_iq"], c["clean_iq"])
            exact(a["clean_free"], c["clean_free"])
            delta = np.linalg.norm(a["beam_iq"]-c["beam_iq"])/np.linalg.norm(a["beam_iq"])
            diff = int(np.count_nonzero(a["clean_fixed"] != a["clean_free"]))
            assert delta > .1 and diff
            same(b, render(.02, restore=state))
            # Verify both directions of the time-domain response against the
            # instantaneous target on the identical second RNG realization.
            instant = render(5., restore=state)
            db = lambda v: 20*np.log10(v.astype(float))
            old, target = map(db, [state.noisy_gain, instant["receiver_state"].noisy_gain])
            assert (old > target).any() and (old < target).any()
            expected = target+(old-target)*np.exp(-.02/np.where(target < old, rx.attack_s, rx.release_s))
            err = np.max(abs(expected-db(b["receiver_state"].noisy_gain)))
            assert err < 5.e-5
            sensor.update_config(replace(cfg, receiver=replace(rx, negative_tail_probability=0)))
            no_tail = render(reset=True, noise_seed=11)
            exact(no_tail["beam_iq"], a["beam_iq"])
            check_detector(rx, no_tail, cfg)
            tail = a["noisy_display"] < no_tail["noisy_display"]
            assert tail.any() and np.all(a["noisy_display"] <= no_tail["noisy_display"])
            print(f"seed delta L2 {delta:.7f}, fixed/free DN differences {diff}, "
                  f"tail drops {tail.sum()}/{tail.size}, AGC error {err:.3g} dB")
            sensor.update_config(replace(cfg, receiver=silent))
            replay = ac.AcousticSensor(scene, replace(cfg, receiver=silent))
            replay.set_advanced_physics(adv)
            for j, noisy in enumerate((a, b)):
                z = render(.02*j)
                exact(z["clean_iq"], z["beam_iq"])
                exact(z["clean_iq"], noisy["clean_iq"])
                exact(z["clean_fixed"], z["noisy_display"])
                exact(z["clean_free"], z["noisy_display"])
                exact(z["clean_free"], noisy["clean_free"])
                exact(z["clean_polar"], z["polar_intensity"])
                # Independent noise-off run with the original gain vector.
                fixed = replay.render_ping(replace(pose, timestamp_sec=1.+.02*j),
                    forced_gain=noisy["receiver_state"].noisy_gain)
                exact(fixed["noisy_display"], noisy["clean_fixed"])
            replay.close()
            print("bitwise zero-noise IQ/display, reset, resume, free and forced gain replay")
            refs = []
            for start, stop, rows in [(0, 1, 128), (0, 2, 256), (.125, 1.125, 384)]:
                sensor.update_config(replace(cfg, range_min_m=start, range_max_m=stop, num_range_bins=rows))
                r = start+(np.arange(rows)+.5)*(stop-start)/rows
                response = render()["response"]
                refs.append(response)
                error = np.max(abs(response-np.interp(r, rx.range_m, rx.gain)))
                print("R2", start, stop, rows, "max abs", error)
                assert error < 2.e-6
            exact(refs[0], refs[1][:128])
            np.testing.assert_allclose(refs[0][16:], refs[2][1::3][:112], atol=2.e-6)
            for bad in (replace(rx, attack_s=0), replace(rx, gain=[1, 1, -1, 1, 1]),
                        replace(rx, range_m=[0, .1, .1, 1, 3]), replace(rx, gamma=float("nan"))):
                try:
                    sensor.update_config(replace(cfg, receiver=bad))
                except RuntimeError:
                    continue
                raise AssertionError("invalid calibration accepted")


if __name__ == "__main__":
    main()
