"""Build an offline viewer from one camera-only replay output directory."""
import argparse
import json
import re
from pathlib import Path

import numpy as np

import viewer_helpers as q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    src, out = args.run_dir, args.out
    met = json.loads((src/'metrics.json').read_text(encoding='utf-8'))['summary']
    with np.load(src/'camera_only_poses.npz', allow_pickle=False) as motion:
        cameras = [
            dict(name=f"Frame {int(i):04d}", C_cam_init=-R.T@t, fwd_cam_init=R[2], is_holdout=int(i)%25==12)
            for i,R,t in zip(motion['idx'],motion['R'],motion['t'])
        ]
        if not cameras:
            parser.error('No valid camera pose in this run.')
        last_pose_s=(int(motion['idx'][-1])-met['start'])/5
    if not met.get('splats'):
        parser.error('No splats in this run.')
    duration_s=(met['end']-met['start'])/5
    pack=q.pack_online_splats_zup(src/'camera_only_3dgs.ply',cameras,min_opacity=0.)
    pack['presets']['overview'].update(pitch=1.19)
    holdouts=met.get('holdouts',{})
    q.build_offline_viewer(out,pack,dict(
        flight_duration_s=duration_s, n_holdout_kf=holdouts.get('n',0),
        realtime_factor=duration_s/met['wall_s'], mean_kf_ms=(met.get('gs_update_ms') or {}).get('mean',0),
        holdout_psnr_db=(holdouts.get('psnr') or {}).get('mean'), lidar_s2l_med_m=None,
    ))
    html=out.read_text(encoding='utf-8')
    html=re.sub(r'<title>[^<]*</title>','<title>Quarry1 camera-only replay</title>',html)
    html=re.sub(r'(class="hud-title">)[^<]*',r'\g<1>Quarry1 camera-only replay',html)
    html=re.sub(r'(class="hud-sub">)[^<]*',rf'\g<1>Monocular scale &bull; last valid pose {last_pose_s:.1f}/{duration_s:.1f}s',html)
    html=html.replace('Streaming Speed','Replay Throughput').replace('LiDAR NN Err','Last Valid Pose')
    html=re.sub(r'(id="lidarVal">)[^<]*',rf'\g<1>{last_pose_s:.1f} s',html)
    html=re.sub(r'(id="rtVal">)[^<]*',rf"\g<1>{met['effective_fps']:.2f} FPS",html)
    out.write_text(html,encoding='utf-8')
    print(f'{out} | {len(cameras)} poses | {met["splats"]} splats')


if __name__ == '__main__':
    main()
