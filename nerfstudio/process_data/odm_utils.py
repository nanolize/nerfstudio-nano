import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from nerfstudio.process_data.capture_io import write_transforms, pose_summary


def rodrigues_vec_to_rotation_mat(rodrigues_vec: np.ndarray) -> np.ndarray:
    return np.eye(3) if np.linalg.norm(rodrigues_vec) < sys.float_info.epsilon else Rotation.from_rotvec(rodrigues_vec).as_matrix()


def get_reconstruction(reconstruction_file: Path):
    with reconstruction_file.open(encoding='utf-8') as stream:
        return json.load(stream)[0]


def reconstruction_to_ply(reconstruction: dict, output_ply: Path):
    points = reconstruction.get('points', {})
    lines = ['ply', 'format ascii 1.0', f'element vertex {len(points)}']
    lines += ['property float ' + key for key in ('x', 'y', 'z')]
    lines += ['property uchar ' + key for key in ('red', 'green', 'blue')]
    lines.append('end_header')
    for point in points.values():
        lines.append(' '.join(str(v) for v in point['coordinates']) + ' ' + ' '.join(str(int(v)) for v in point['color']))
    output_ply.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def cameras2nerfds(image_filename_map, cameras_file, shots_file, reconstruction_file, output_dir, verbose=False):
    with cameras_file.open(encoding='utf-8') as stream:
        cameras = json.load(stream)
    if len(cameras) > 1:
        raise ValueError('Only one camera is supported')
    camera = cameras[list(cameras)[0]]
    models = {'brown': 'OPENCV', 'perspective': 'OPENCV', 'fisheye': 'OPENCV_FISHEYE',
              'fisheye_opencv': 'OPENCV_FISHEYE', 'spherical': 'EQUIRECTANGULAR', 'equirectangular': 'EQUIRECTANGULAR'}
    document = {}
    if camera['projection_type'] not in models:
        raise ValueError('Unsupported ODM camera model: ' + document['camera_model'])
    document['camera_model'] = models[camera['projection_type']]
    width, height = int(camera['width']), int(camera['height'])
    sensor = dict(w=width, h=height, fl_x=camera.get('focal_x', camera.get('focal'))*max(width, height),
                  fl_y=camera.get('focal_y', camera.get('focal'))*max(width, height),
                  cx=camera['c_x']+(width-1)/2, cy=camera['c_y']+(height-1)/2)
    sensor.update({k: camera[k] for k in ('k1', 'k2', 'p1', 'p2', 'k3') if k in camera})
    reconstruction = get_reconstruction(reconstruction_file) if reconstruction_file.exists() else None
    poses = {}
    if reconstruction is not None:
        for filename, shot in reconstruction.get('shots', {}).items():
            pose = np.eye(4)
            pose[:3, :3] = rodrigues_vec_to_rotation_mat(np.asarray(shot['rotation']))
            pose[:3, 3] = shot['translation']
            poses[Path(filename).with_suffix('').as_posix()] = np.linalg.inv(pose) @ np.diag([1, -1, -1, 1])
    else:
        with shots_file.open(encoding='utf-8') as stream:
            shots = json.load(stream)['features']
        for shot in shots:
            props = shot['properties']
            pose = np.eye(4)
            pose[:3, :3] = rodrigues_vec_to_rotation_mat(-np.asarray(props['rotation']))
            pose[:3, 3] = props['translation']
            poses[Path(props['filename']).with_suffix('').as_posix()] = pose
    frames = [dict(file_path=image_filename_map[name].as_posix(), **sensor, transform_matrix=pose.tolist())
              for name, pose in poses.items() if name in image_filename_map]
    document['frames'] = frames
    if reconstruction is not None:
        reconstruction_to_ply(reconstruction, output_dir / 'reconstruction.ply')
        document['ply_file_path'] = 'reconstruction.ply'
    write_transforms(output_dir, document)
    return pose_summary(len(poses)-len(frames), len(frames))
