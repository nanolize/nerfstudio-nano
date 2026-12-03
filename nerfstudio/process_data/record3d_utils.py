from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from nerfstudio.utils import io
from nerfstudio.process_data.capture_io import write_transforms


def record3d_to_json(images_paths, metadata_path, output_dir, indices, ply_dirname, voxel_size):
    assert len(images_paths) == len(indices)
    metadata = io.load_from_json(metadata_path)
    raw = np.asarray(metadata['poses'])
    poses = np.tile(np.eye(4, dtype=np.float32), (len(raw), 1, 1))
    poses[:, :3, :3] = Rotation.from_quat(raw[:, :4]).as_matrix()
    poses[:, :3, 3] = raw[:, 4:]
    focal = np.asarray(metadata['K']).reshape(3, 3).T[0, 0]
    document = dict(fl_x=focal, fl_y=focal, cx=metadata['w']/2, cy=metadata['h']/2,
                    w=metadata['w'], h=metadata['h'], camera_model='OPENCV')
    document['frames'] = [dict(file_path=p.as_posix(), transform_matrix=pose.tolist()) for p, pose in zip(images_paths, poses[indices])]
    if ply_dirname is not None:
        import open3d as o3d
        assert ply_dirname.exists(), f'Directory not found: {ply_dirname}'
        assert ply_dirname.is_dir(), f'Path given is not a directory: {ply_dirname}'
        cloud = o3d.geometry.PointCloud()
        for path in ply_dirname.iterdir():
            cloud += o3d.io.read_point_cloud(str(path)).voxel_down_sample(voxel_size=voxel_size)
        cloud.points = o3d.utility.Vector3dVector(np.asarray(cloud.points))
        o3d.io.write_point_cloud(str(output_dir / 'sparse_pc.ply'), cloud, write_ascii=True)
        document['ply_file_path'] = 'sparse_pc.ply'
    write_transforms(output_dir, document)
    return len(images_paths)
