"""Check native radial indexing by observing a fixed box with two different grids."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'bindings/python'))
from acoustic_sim import (AcousticScene, AcousticMode, AcousticPoseMotion, AcousticOutputFlags,
                          AcousticSensor, AcousticSonarConfig, make_pose_matrix)
from acoustic_sim.scenes import make_box_mesh


def verify():
    scene=AcousticScene(0)
    try:
        scene.upsert_mesh(make_box_mesh((.75,0.,0.),(.02,.15,.15),mesh_id=1,
                                        material_id=1,semantic_id=88,instance_id=1))
        for mode,minimum,expected in ((AcousticMode.CUSTOM,0.,0.),(AcousticMode.CUSTOM,.1,.1),
                                      (AcousticMode.M1200D_LF_1200KHZ,0.,.1)):
            cfg=AcousticSonarConfig(mode=mode,range_min_m=minimum,range_max_m=1.5,
                num_range_bins=375,num_beams=260,output_mask=int(AcousticOutputFlags.DECOMP_DIRECT))
            sensor=AcousticSensor(scene,cfg)
            try:
                ping=sensor.render_ping(AcousticPoseMotion(transform_4x4=make_pose_matrix(0.,0.,0.)))
                a=ping['decomp_direct']
                assert np.isfinite(a).all() and a.max()>0
                row=int(np.argmax(a[:,128:132].mean(1)))
                distance=expected+(row+.5)*(1.5-expected)/375
                print(mode.name, minimum, row, distance)
                assert abs(distance-.74)<.012
            finally:
                sensor.close()
    finally:
        scene.close()


if __name__=='__main__':
    verify()
