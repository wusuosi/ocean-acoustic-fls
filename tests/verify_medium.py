"""S5: independent analytical paths and three-stage OptiX IQ fixtures."""
import cmath
from contextlib import closing
from dataclasses import replace
import math

import numpy as np
import acoustic_sim as ac
from acoustic_sim.scenes import make_box_mesh
from verify_surface import setup, ping


def identical(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert np.isfinite(actual).all() and actual.tobytes() == expected.tobytes()


def spectrum(radii, fractions):
    widths = [a/4 for a in radii]
    return ac.AcousticRadiusSpectrum(radii, [v/(4*math.pi*a**3/3*w)
                                      for a, v, w in zip(radii, fractions, widths)], widths)


def bubble(position, fraction=2e-8, a=3.17e-6, radius=.12, key=1):
    return ac.AcousticMediumCell(position, radius, temperature_c=0, salinity_psu=0, packet_key=key,
                                 gas_fraction=fraction, bubbles=spectrum([a], [fraction]))


def sand(position, mass):
    return ac.AcousticMediumCell(position, .12, sediment_mg_l=mass,
                                 sediment=spectrum([35e-6], [mass*.001/2650]))


def reference(freq, length, beta=2e-8):
    # One monodisperse cell at 0 C, fresh water. Independent CP solution
    # with thermal conduction. Solve for the passive propagation constant.
    w = math.tau*freq
    k = w/1500
    a, rho = 3.17e-6, 999.842594
    viscosity = 4.2844e-5 + 1/(.157*64.993**2-91.296)
    pg = 101325+.144/a
    z = cmath.sqrt(-1j*w*a*a*pg/(2.2e-5*101325))
    bulk = 4.2*pg/(1+1.2*(z/cmath.tanh(z)-1)/(z*z))
    compliance = a**3*rho*w*w/(bulk-.144/a-rho*a*a*w*w*(1+1j*k*a)-4j*w*viscosity)
    return cmath.exp(1j*length*(cmath.sqrt(k*k+3*beta*compliance/a**3)-k))


def load(scene, cells, t=0, **kwargs):
    snapshot = None if cells is None else ac.AcousticMediumSnapshot(t, cells)
    scene.set_environment(ac.AcousticSSPProfile([0], [1500], sea_state=0, medium=snapshot,
                                                turbidity_backscatter=kwargs.get("turbidity", 0)))


def plate(scene, x):
    mesh = make_box_mesh((x+.125, 0, 0), (.25, 2, 2), 1, 8, 1, 1)
    mesh.normals_xyz = np.zeros_like(mesh.vertices_xyz)
    scene.upsert_mesh(mesh)
    scene.register_materials([ac.AcousticMaterial(8, 9e6, 0, 1, .01, longitudinal_speed_mps=1500)])


def phases():
    with closing(ac.AcousticScene()) as scene:
        cfg = replace(setup(scene), range_max_m=4, num_range_bins=513, azimuth_fov_deg=.5,
                      elevation_fov_deg=35)
        plate(scene, 2.)
        with closing(ac.AcousticSensor(scene, cfg)) as sensor:
            ratios = []
            for f in [1.2e6, 2.1e6]:
                cfg.center_freq_hz = f
                load(scene, None)
                clear = ping(sensor, cfg)
                pose = np.eye(4)
                peak = abs(clear).argmax()
                assert abs(clear[peak]) > 0
                def frame(t, cells):
                    load(scene, cells, t)
                    return sensor.render_ping(ac.AcousticPoseMotion(pose, timestamp_sec=t),
                                              clean=True)["clean_iq"][:, 0]
                enter = frame(1, [bubble((1, 0, .16))])
                transit = frame(2, [bubble((1, 0, 0))])
                gone = frame(3, [])
                identical(clear, gone)
                assert abs(enter[peak]/clear[peak]-1) < 1e-5
                ratio = transit[peak]/clear[peak]
                ratios.append(ratio)
                assert .01 < abs(ratio) < 1
                power = [np.vdot(q[:200], q[:200]).real for q in (enter, transit, gone)]
                assert min(power[:2]) > 0 and power[2] == 0
                print(f"GPU {f:g} Hz cloud IQ energy {power[0]:.6g} -> {power[1]:.6g} -> 0,"
                      f" target {20*np.log10(abs(ratio)):.5g} dB, {np.angle(ratio, deg=True):.5g} deg,"
                      " restored bitwise")
                # Use a pencil beam for exact on-axis lengths.
                pencil = replace(cfg, azimuth_fov_deg=.00001)
                load(scene, None)
                dry = ping(sensor, pencil)
                load(scene, [bubble((1, 0, 0))])
                wet = ping(sensor, pencil)
                error = abs(wet[256]/dry[256] - reference(f, .48))
                print(f"GPU direct complex T error {error:.4g}")
                assert error < 3e-5
                # Exact centre gate: focus removes the extra carrier rotation.
                # Every subband sees its own CP pole and optical depth.
                wide = ping(sensor, pencil, .18, 5)
                load(scene, None)
                dry_wide = ping(sensor, pencil, .18, 5)
                u = np.linspace(-.5, .5, 5)
                expected = np.average([reference(f*(1+.18*x), .48) for x in u],
                                      weights=np.exp(-8*u*u))
                assert abs(wide[256]/dry_wide[256] - expected) < 4.e-5
                identical(ping(sensor, pencil), dry)
            assert abs(ratios[1]-ratios[0]) > .05


def multipath():
    with closing(ac.AcousticScene()) as scene:
        cfg = replace(setup(scene), max_bounces=2, beam_width_deg=.00002, num_range_bins=1024,
                      range_max_m=4, random_seed=3)
        vertices = np.array([[1.75,-2,.25], [1.75,2,.25], [2.25,2,-.25], [2.25,-2,-.25]])
        scene.upsert_mesh(ac.AcousticMesh(1, vertices, np.array([[0,1,2],[0,2,3]]), np.array([8,8])))
        floor = make_box_mesh((2, 0, -1.125), (4, 4, .25), 2, 9, 1, 2)
        floor.normals_xyz = np.zeros_like(floor.vertices_xyz)
        scene.upsert_mesh(floor)
        scene.register_materials([ac.AcousticMaterial(8, 3075000, 1, 0, 0, longitudinal_speed_mps=1500),
                                  ac.AcousticMaterial(9, 3075000, 0, 1, .01, longitudinal_speed_mps=1500)])
        with closing(ac.AcousticSensor(scene, cfg)) as sensor:
            dry = ping(sensor, cfg)
            i = abs(dry).argmax()
            assert i > 630
            cells = [bubble(p, key=n+1) for n,p in enumerate([(1,0,0),(2,0,-.5),(1,0,-.5)])]
            for group in [[c] for c in cells]+[cells]:
                load(scene, group)
                ratio = ping(sensor, cfg)[i]/dry[i]
                err = abs(ratio-reference(cfg.center_freq_hz, .24*len(group)))
                print(f"GPU two-bounce transmission {len(group)} leg(s) error {err:.5g}")
                assert err < 5e-5


def volume():
    with closing(ac.AcousticScene()) as scene:
        cfg = replace(setup(scene), azimuth_fov_deg=30, elevation_fov_deg=30, num_range_bins=257)
        with closing(ac.AcousticSensor(scene, cfg)) as sensor:
            for make, level in [(sand, .01), (bubble, 1e-14)]:
                c = make((1,0,0), level)
                load(scene, [c])
                base = ping(sensor, cfg, .18, 5)
                assert np.isfinite(base).all() and np.linalg.norm(base.imag) > 0
                load(scene, [make((1,0,0), 2*level)])
                double = ping(sensor, cfg, .18, 5)
                ratio = np.linalg.norm(double)**2 / np.linalg.norm(base)**2
                print(f"{make.__name__} 5-band GPU IQ power x2 loading = {ratio:.7f}")
                assert abs(ratio-2) < .0005
            # A separate extinction-only slab in front of a legacy population
            # attenuates the particle echo itself. Point support -> known path.
            def legacy(x, radius, sv, alpha, key):
                scene.update_volume_clouds([ac.AcousticVolumeCloud(
                    key, np.array([[x,0,0,radius]]), np.array([sv]), np.array([alpha]))])
            load(scene, None)
            legacy(1, .0001, 1, 0, 1)
            free = ping(sensor, cfg)
            legacy(.5, .1, 0, 2, 2)
            shade = ping(sensor, cfg)
            err = np.linalg.norm(shade-free*np.exp(-.8))/np.linalg.norm(free)
            print(f"particle two-way T relative error {err:.4g}")
            assert err < 1e-4
            load(scene, [c], turbidity=.1)
            assert np.allclose(ping(sensor, cfg, .18, 5), base, atol=0, rtol=2e-4)
            for invalid in [[replace(c, gas_fraction=0)], [c,c], [replace(c, pressure_pa=-1)]]:
                try:
                    load(scene, invalid)
                except RuntimeError:
                    continue
                raise AssertionError("invalid snapshot accepted")
            assert np.allclose(ping(sensor, cfg, .18, 5), base, atol=0, rtol=2e-4)
            load(scene, [c], 1)
            try:
                ping(sensor, cfg)
            except RuntimeError as exc:
                assert "Stale" in str(exc)
            else:
                raise AssertionError("stale snapshot accepted")
            load(scene, [])
            assert not ping(sensor, cfg).any()
            sensor.set_advanced_physics(ac.AcousticAdvancedPhysicsConfig(
                fractional_bandwidth=.18, num_subbands=5, ringdown_strength=.01,
                ambient_noise_pressure=0))
            def ring():
                return sensor.render_ping(ac.AcousticPoseMotion(np.eye(4)), clean=True)["clean_iq"]
            control = ring()
            assert abs(control).max() > 0
            load(scene, [bubble((-1,0,0))])
            identical(control, ring())
            load(scene, [])
            plate(scene, .5)
            occluded = ping(sensor, cfg)
            load(scene, [c])
            identical(ping(sensor, cfg), occluded)


def moving_ssp():
    # Moving return crosses a thin attenuator on the bent arrival path.
    # The straight chord and the launch both miss the same cell.
    with closing(ac.AcousticScene()) as scene:
        cfg = replace(setup(scene), range_max_m=12, num_range_bins=512,
                      center_freq_hz=1.2e6, elevation_fov_deg=20)
        scene.upsert_mesh(make_box_mesh((10.125,0,-4), (.25,2,2), 1, 1, 13, 1))
        scene.set_environment(ac.AcousticSSPProfile([0,8], [1496,1504], turbidity_backscatter=0))
        pose = ac.AcousticPoseMotion(ac.make_pose_matrix(0,0,-4), linear_vel_mps=(0,0,15))
        with closing(ac.AcousticSensor(scene, cfg)) as sensor:
            sensor.set_advanced_physics(ac.AcousticAdvancedPhysicsConfig(
                fractional_bandwidth=0, num_subbands=1, ambient_noise_pressure=0))
            def energy():
                return np.linalg.norm(sensor.render_ping(pose, clean=True)["clean_iq"])
            dry = energy()
            assert dry > 0
            def attenuator(z):
                scene.update_volume_clouds([ac.AcousticVolumeCloud(
                    1, np.array([[5,0,z,.002]]), np.array([0.]), np.array([100.]))])
                return energy()/dry
            chord, arc = attenuator(-3.8833), attenuator(-3.89166)
            print(f"moving SSP return: chord {chord:.6g}, arc {arc:.6g}")
            assert chord == 1 and .66 < arc < .69


def packet_volume():
    # Integrate an unresolved support over many independent realizations.
    # Double its radius at fixed number density: expected ensemble IQ power x8.
    with closing(ac.AcousticScene()) as scene:
        cfg = replace(setup(scene), azimuth_fov_deg=12, elevation_fov_deg=12)
        with closing(ac.AcousticSensor(scene, cfg)) as sensor:
            powers = []
            for r in (.0005, .001):
                load(scene, [bubble((1.,0,0), 1e-12, radius=r)])
                powers.append(np.mean([np.linalg.norm(ping(sensor, replace(cfg, random_seed=i)))**2
                                       for i in range(2048)]))
            ratio = powers[1]/powers[0]
            print(f"2048-seed volume x8, IQ power x{ratio:.5g}")
            assert 7.2 < ratio < 8.8


def discrete_suspension():
    # Direct, multi-size particles only. Refining surface quadrature must
    # not add or move them, including when a previous scene was clear.
    with closing(ac.AcousticScene()) as scene:
        cfg = replace(setup(scene), azimuth_fov_deg=20, elevation_fov_deg=20)
        radii = [85.e-6, 155.e-6, 250.e-6]
        fractions = [n*4*math.pi*a**3/3 for n, a in zip([500., 1500., 300.], radii)]
        water = ac.AcousticMediumCell((1., 0., 0.), .12, packet_key=3,
            sediment_mg_l=sum(fractions)*2650000, sediment=spectrum(radii, fractions))
        with closing(ac.AcousticSensor(scene, cfg)) as sensor:
            ext = ac.AcousticAdvancedAcquisitionConfig(
                volume_samples_per_packet=31, fractional_bandwidth=.11, num_subbands=5,
                ambient_noise_pressure=0, elevation_sidelobe_strength=1, elevation_height_m=.003)
            sensor.set_advanced_physics(ext)

            def shot(cells, rays):
                sensor.update_config(replace(cfg, rays_per_beam=rays))
                load(scene, cells)
                return sensor.render_ping(ac.AcousticPoseMotion(np.eye(4)), clean=True)["clean_iq"]

            test = shot([water], 512)
            assert np.isfinite(test).all() and np.linalg.norm(test)>0.
            assert np.count_nonzero(shot([], 512))==0
            for rays in (1024, 2048):
                identical(test, shot([water], rays))
            # A base upload clears the fixed-volume option.
            sensor.set_advanced_physics(ac.AcousticAdvancedPhysicsConfig(ambient_noise_pressure=0))
            assert not np.array_equal(shot([water], 512), shot([water], 1024))
            print("Three-size suspension: unchanged IQ at fixed population and 512/1024/2048 rays")


def repeatability():
    with closing(ac.AcousticScene()) as scene:
        cfg = replace(setup(scene), rays_per_beam=64, num_beams=16,
                      azimuth_fov_deg=25, elevation_fov_deg=13)
        plate(scene, 1.)
        with closing(ac.AcousticSensor(scene, cfg)) as sensor:
            sensor.set_advanced_physics(ac.AcousticAdvancedPhysicsConfig(
                fractional_bandwidth=.18, num_subbands=5, ambient_noise_pressure=.0001))
            planes = ("clean_iq", "beam_iq", "clean_polar", "polar_intensity")
            def frame(cells, seed=907):
                load(scene, cells)
                data = sensor.render_ping(ac.AcousticPoseMotion(np.eye(4)), clean=True, noise_seed=seed)
                # Native outputs may alias reusable sensor buffers.
                return {key: data[key].copy() for key in planes}
            clear = frame(None)
            cloud = [bubble((.55,0,0))]
            wet = frame(cloud)
            assert not np.array_equal(clear["clean_iq"], wet["clean_iq"])
            assert all(not np.shares_memory(clear[key], wet[key]) for key in planes)
            for state, reference in (([], clear), (cloud, wet), (None, clear)):
                test = frame(state)
                for key in planes:
                    identical(test[key], reference[key])
            changed = frame(cloud, seed=1234)
            identical(changed["clean_iq"], wet["clean_iq"])
            assert not np.array_equal(changed["beam_iq"], wet["beam_iq"])
            print("1024 rays x 5 bands: repeatable wet and restored clear IQ/display, independent noise")


if __name__ == "__main__":
    phases()
    multipath()
    volume()
    moving_ssp()
    packet_volume()
    discrete_suspension()
    repeatability()
