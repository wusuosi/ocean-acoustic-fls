"""Synthetic checks through OptiX, element deposition and DAS."""
from contextlib import closing
from dataclasses import replace

import numpy as np
import acoustic_sim as ac
from acoustic_sim.scenes import make_box_mesh


def setup(scene):
    scene.set_environment(ac.AcousticSSPProfile([0], [1500], turbidity_backscatter=0, sea_state=0))
    return ac.AcousticSonarConfig(mode=ac.AcousticMode.CUSTOM, num_beams=1, num_range_bins=129,
        num_elements=16, rays_per_beam=1, element_pitch_m=1e-9, self_noise_level=0,
        max_bounces=1, range_min_m=0, range_max_m=2, azimuth_fov_deg=.00001,
        elevation_fov_deg=80, output_mask=29)


def ping(sensor, cfg, width=0, count=1):
    sensor.update_config(cfg)
    sensor.set_advanced_physics(ac.AcousticAdvancedPhysicsConfig(
        fractional_bandwidth=width, num_subbands=count, ambient_noise_pressure=0,
        elem_phase_mismatch_rad=0, phase_aberration_rad=0, elem_gain_mismatch_std=0,
        range_sidelobe_level=0))
    return sensor.render_ping(ac.AcousticPoseMotion(np.eye(4)), clean=True)["clean_iq"][:, 0]


def bands():
    with closing(ac.AcousticScene()) as scene:
        cfg = setup(scene)
        mesh = make_box_mesh((1.125, 0, 0), (.25, 1, 1), 1, 8, 1, 1)
        mesh.normals_xyz = np.zeros_like(mesh.vertices_xyz)
        scene.upsert_mesh(mesh)
        control = ac.AcousticMaterial(8, 9e6, 1, 0, 0, longitudinal_speed_mps=1500)
        shell = ac.AcousticStructure(ac.AcousticReflectionModel.ELASTIC_LAYER, 1100, 0, 0, .001,
                                     ac.AcousticBacking.AIR)
        layer = replace(control, acoustic_impedance=2.5e6, longitudinal_speed_mps=2300, structure=shell)
        with closing(ac.AcousticSensor(scene, cfg)) as sensor:
            for center, width, count in [(1.2e6, .18, 5), (2.1e6, .30, 7)]:
                cfg.center_freq_hz = center
                def ratio(freq, bw=0, n=1, plate=layer):
                    # At exact focus, divide out common propagation and spreading.
                    def echo(mat):
                        scene.register_materials([mat])
                        return complex(ping(sensor, replace(cfg, center_freq_hz=freq), bw, n)[64])
                    return echo(plate)/echo(control)
                offsets = np.linspace(-.5, .5, count)
                mono = np.array([ratio(center*(1+width*u)) for u in offsets])
                wide = ratio(center, width, count)
                expected = np.average(mono, weights=np.exp(-8*offsets**2))
                # Independent scalar multiple-reflection sum at normal incidence.
                r = (2.5e6-1500*1025)/(2.5e6+1500*1025)
                t = (400-2.5e6)/(400+2.5e6)
                u = t*np.exp(4j*np.pi*center*(1+width*offsets)*shell.thickness_m/2300)
                phase = np.angle(mono/((r+u)/(1+r*u)), deg=True)
                print(f"{center:g} Hz x {count} plate phase err {max(abs(phase)):.6g} deg, "
                      f"wide vs weighted mono err {abs(wide-expected):.6g}")
                assert max(abs(phase)) < .01 and abs(wide-expected) < .0001
                assert abs(wide-mono[count//2]) > .01

                # At normal incidence and large k*sigma the coherent
                # term vanishes. Equal RMS increments must produce equal
                # phase increments, independent of the static short mark.
                def displacement(sigma):
                    rough = replace(layer, specular_weight=0, diffuse_weight=1,
                                    roughness_rms_m=sigma, corr_length_m=.009)
                    z = ratio(center, plate=rough)/mono[count//2]
                    return z/abs(z)
                first, twice, triple = [displacement(s) for s in (.001, .002, .003)]
                step = twice/first
                error = abs(triple/first-step**2)
                print(f"{center:g} Hz rough phase step {step}, doubling error {error:.6g}")
                assert abs(step-1) > .01 and error < .0001


def path():
    # Smooth 45-degree redirector at x=2 followed by a pure diffuse floor
    # at z=-1. In the narrow-beam limit L=2+1+sqrt(5). The only unknown
    # phase is the sign of the quadrature Lambert mark. Any 5 mm offset
    # changes the modulo-pi phase at the two detuned frequencies.
    with closing(ac.AcousticScene()) as scene:
        cfg = replace(setup(scene), max_bounces=2, beam_width_deg=.00002, num_range_bins=1024,
                      range_max_m=4, random_seed=3)
        plate = np.array([[1.75, -2, .25], [1.75, 2, .25], [2.25, 2, -.25], [2.25, -2, -.25]])
        scene.upsert_mesh(ac.AcousticMesh(1, plate, np.array([[0,1,2],[0,2,3]]), np.array([8,8])))
        mesh = make_box_mesh((2, 0, -1.125), (4, 4, .25), 2, 9, 1, 2)
        mesh.normals_xyz = np.zeros_like(mesh.vertices_xyz)
        scene.upsert_mesh(mesh)
        z = 1500*1025
        mirror = ac.AcousticMaterial(8, z*2, 1, 0, 0, longitudinal_speed_mps=1500)
        floor = ac.AcousticMaterial(9, z*2, 0, 1, .01, longitudinal_speed_mps=1500)
        with closing(ac.AcousticSensor(scene, cfg)) as sensor:
            for f in (1190000., 1200000., 2090000., 2100000.):
                cfg.center_freq_hz = f
                scene.register_materials([mirror, floor])
                a = ping(sensor, cfg)
                idx = abs(a).argmax()
                length = 3+np.sqrt(5.)
                err = np.angle((a[idx]*np.exp(-2j*np.pi*f*length/1500)/1j)**2, deg=True)/2
                print(f"two-bounce L={length:.9f} m t={length/1500:.10f} s {f:g} Hz "
                      f"peak {idx} phase error {err:.6f} deg")
                assert abs(a[idx]) > 0 and abs((idx+.5)/256-length/2) < 1/256
                assert abs(err) < .6
                scene.register_materials([replace(mirror, acoustic_impedance=z/2)])
                b = ping(sensor, cfg)
                assert abs(b[idx]/a[idx]+1) < 1e-5
                # Replace the redirector with a supercritical fluid. With
                # cp=2*cw and Z=2*Zw its oblique phase is neither 0 nor pi.
                scene.register_materials([replace(mirror, longitudinal_speed_mps=3000)])
                reflected = ping(sensor, cfg)
                expected = (np.sqrt(2)-1j)/(np.sqrt(2)+1j)
                error = np.angle(reflected[idx]/a[idx]/expected, deg=True)
                print(f"two-bounce complex first reflection phase error {error:.6f} deg")
                assert abs(reflected[idx]) > 0 and abs(error) < .6


def mapped_normal():
    with closing(ac.AcousticScene()) as scene:
        cfg = replace(setup(scene), azimuth_fov_deg=.1)
        vertices = np.array([[1,-2,-2], [1,-2,2], [1,2,2], [1,2,-2]])
        mesh = ac.AcousticMesh(1, vertices, np.array([[0,1,2], [0,2,3]]), np.array([8,8]),
                               uv0_xy=np.full((4,2),.5), tangents_xyzw=np.tile([0,1,0,1], (4,1)))
        scene.upsert_texture(1, np.array([[[230,128,204,255]]], dtype=np.uint8))
        scene.upsert_mesh(mesh)
        mat = ac.AcousticMaterial(8, 3e6, 0, 1, .01, longitudinal_speed_mps=1500)
        with closing(ac.AcousticSensor(scene, cfg)) as sensor:
            def hit(angle):
                pose = ac.make_pose_matrix(0, -np.tan(np.deg2rad(angle)), 0, yaw_deg=angle)
                data = sensor.render_ping(ac.AcousticPoseMotion(pose), clean=True)
                return abs(data["clean_iq"]).max(), data["gt_range_normal"][:,:,1:].sum(axis=(0,1))
            scene.register_materials([mat])
            assert hit(53)[0] > 0
            scene.register_materials([replace(mat, normal_tex_id=1)])
            assert hit(53)[0] == 0  # geometrically front-facing but below the mapped surface
            for angle in (0, -53):
                peak, normal = hit(angle)
                assert peak>0 and np.linalg.norm(normal-[-.6,.8,0])<.01
            print("OptiX mapped normal fixed for both valid views, masked view rejected")


def quadrature():
    """Check coherent pressure and diffuse power separately through native IQ."""
    with closing(ac.AcousticScene()) as scene:
        cfg = replace(setup(scene), azimuth_fov_deg=.02, elevation_fov_deg=.02)
        mesh = make_box_mesh((1.125, 0, 0), (.25, 3, 3), 1, 8, 1, 1)
        mesh.normals_xyz = np.zeros_like(mesh.vertices_xyz)
        scene.upsert_mesh(mesh)
        smooth = ac.AcousticMaterial(8, 3e6, 1, 0, 0, longitudinal_speed_mps=1500)
        with closing(ac.AcousticSensor(scene, cfg)) as sensor:
            scene.register_materials([smooth])
            counts = (512, 1024, 2048)
            coherent = np.array([ping(sensor, replace(cfg, rays_per_beam=n))[64] for n in counts])
            assert abs(coherent[0]) > 0 and max(abs(coherent/coherent[0]-1)) < .005
            scene.register_materials([replace(smooth, roughness_rms_m=.003, specular_weight=0,
                                              diffuse_weight=1)])
            cfg = replace(cfg, num_beams=32, num_range_bins=512, azimuth_fov_deg=64,
                          elevation_fov_deg=60, element_pitch_m=.000625)
            powers = []
            for n in counts:
                energy = []
                for seed in range(12):
                    sensor.update_config(replace(cfg, rays_per_beam=n, random_seed=seed))
                    z = sensor.render_ping(ac.AcousticPoseMotion(np.eye(4)), clean=True)["clean_iq"]
                    energy.append(np.vdot(z, z).real)
                powers.append(float(np.mean(energy)))
            print("512/1024/2048 smooth focused complex IQ", coherent, "rough mean energy", powers)
            assert min(powers)>0 and max(powers)/min(powers) < 1.15


if __name__ == "__main__":
    quadrature()
    bands()
    path()
    mapped_normal()
