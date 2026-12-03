import csv
import shutil
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
from nerfstudio.process_data.capture_io import write_transforms
from nerfstudio.utils.rich_utils import CONSOLE


def _get_rotation_matrix(yaw, pitch, roll):
    return Rotation.from_euler('ZXY', [yaw, pitch, roll], degrees=True).as_matrix()


def realitycapture_to_json(image_filename_map, csv_filename, ply_filename, output_dir, verbose=False):
    frames, missing = [], 0
    with open(csv_filename, encoding='UTF-8') as stream:
        for row in csv.DictReader(stream):
            name = row['#name'].rpartition('.')[0]
            if name not in image_filename_map:
                missing += 1
                if verbose:
                    CONSOLE.print(f'Missing image for camera data {name}, Skipping')
                continue
            path = image_filename_map[name]
            height, width, _ = np.asarray(Image.open(output_dir / path)).shape
            scale = max(width, height)
            frame = dict(h=height, w=width, file_path=path.as_posix(), fl_x=float(row['f'])*scale/36,
                         fl_y=float(row['f'])*scale/36, cx=float(row['px'])*scale+width/2,
                         cy=float(row['py'])*scale+height/2)
            frame.update({name: float(row[name]) for name in ('k1', 'k2', 'k3', 'k4')})
            frame.update(p1=float(row['t1']), p2=float(row['t2']))
            pose = np.eye(4)
            pose[:3, :3] = _get_rotation_matrix(-float(row['heading']), float(row['pitch']), float(row['roll']))
            pose[:3, 3] = [float(row[k]) for k in ('x', 'y', 'alt')]
            frame['transform_matrix'] = pose.tolist()
            frames.append(frame)
    document = dict(camera_model='OPENCV', orientation_override='none', frames=frames)
    if ply_filename is not None:
        shutil.copy(ply_filename, output_dir / 'sparse_pc.ply')
        document['ply_file_path'] = 'sparse_pc.ply'
    write_transforms(output_dir, document)
    messages = [f'Missing image data for {missing} cameras.'] if missing else []
    if len(frames) < len(image_filename_map):
        messages.append(f'Missing camera data for {len(image_filename_map)-len(frames)} frames.')
    return messages + [f'Final dataset is {len(frames)} frames.']
