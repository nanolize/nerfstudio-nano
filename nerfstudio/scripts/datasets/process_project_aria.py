import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import numpy as np
import open3d as o3d
import tyro
from PIL import Image
try:
    from projectaria_tools.core import mps
    from projectaria_tools.core.data_provider import VrsDataProvider, create_vrs_data_provider
    from projectaria_tools.core.mps.utils import filter_points_from_confidence
    from projectaria_tools.core.sophus import SE3
except ImportError:
    print("projectaria_tools import failed, please install with pip3 install projectaria-tools'[all]'")
    raise SystemExit(1)

ARIA_CAMERA_MODEL = 'FISHEYE624'
# Aria uses forward Z and downward Y; output camera coordinates reverse both axes.
T_ARIA_NERFSTUDIO = SE3.from_matrix(np.diag([1., -1., -1., 1.]))


@dataclass
class AriaCameraCalibration:
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_params: np.ndarray
    width: int
    height: int
    t_device_camera: SE3


@dataclass
class AriaImageFrame:
    camera: AriaCameraCalibration
    file_path: str
    t_world_camera: SE3
    timestamp_ns: float


@dataclass
class TimedPoses:
    timestamps_ns: np.ndarray
    t_world_devices: List[SE3]


def get_camera_calibs(provider: VrsDataProvider, max_output_size: int) -> Dict[str, AriaCameraCalibration]:
    device = provider.get_device_calibration()
    assert device is not None, 'Could not find device calibration'
    sensor = device.get_camera_calib('camera-rgb')
    assert sensor is not None, 'Could not find sensor calibration for camera-rgb'
    width, height = (v.item() for v in sensor.get_image_size())
    if max(width, height) > max_output_size:
        sensor = sensor.rescale(np.array([max_output_size]*2, dtype=np.int64), max_output_size/width)
        width, height = (v.item() for v in sensor.get_image_size())
    params = sensor.projection_params()
    return {'camera-rgb': AriaCameraCalibration(params[0], params[0], params[1], params[2], params[3:15], width, height, sensor.get_transform_device_camera())}


def read_trajectory_csv_to_dict(file_iterable_csv: str) -> TimedPoses:
    trajectory = mps.read_closed_loop_trajectory(file_iterable_csv)
    seconds, poses = zip(*((point.tracking_timestamp.total_seconds(), point.transform_world_device) for point in trajectory))
    return TimedPoses((np.asarray(seconds)*1e9).astype(int), poses)


def to_aria_image_frame(provider: VrsDataProvider, index: int, name_to_camera: Dict[str, AriaCameraCalibration],
                       t_world_devices: TimedPoses, output_dir: Path, max_output_size: int) -> AriaImageFrame:
    calibration = name_to_camera['camera-rgb']
    stream = provider.get_stream_id_from_label('camera-rgb')
    assert stream is not None, 'Could not find stream camera-rgb'
    pixels, record = provider.get_image_data_by_index(stream, index)
    image = Image.fromarray(pixels.to_numpy_array())
    if max(image.size) > max_output_size:
        image = image.resize((max_output_size, max_output_size))
    timestamp = record.capture_timestamp_ns
    filename = f'{output_dir}/camera-rgb_{timestamp}.jpg'
    threading.Thread(target=image.save, args=(filename,)).start()
    selected = min(np.searchsorted(t_world_devices.timestamps_ns, timestamp), len(t_world_devices.timestamps_ns)-1)
    assert selected != -1, f'Could not find pose for {timestamp}'
    pose = t_world_devices.t_world_devices[selected] @ calibration.t_device_camera @ T_ARIA_NERFSTUDIO
    return AriaImageFrame(calibration, filename, pose, timestamp)


def to_nerfstudio_frame(frame: AriaImageFrame) -> Dict:
    camera = frame.camera
    return dict(fl_x=camera.fx, fl_y=camera.fy, cx=camera.cx, cy=camera.cy,
                distortion_params=camera.distortion_params.tolist(), w=camera.width, h=camera.height,
                file_path=frame.file_path, transform_matrix=frame.t_world_camera.to_matrix().tolist(), timestamp=frame.timestamp_ns)


@dataclass
class ProcessProjectAria:
    vrs_file: Path
    mps_data_dir: Path
    output_dir: Path
    max_frames: int = 350
    max_output_size: int = 1408

    def main(self) -> None:
        self.output_dir = self.output_dir.absolute()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        provider = create_vrs_data_provider(str(self.vrs_file.absolute()))
        assert provider is not None, 'Cannot open file'
        cameras = get_camera_calibs(provider, max_output_size=self.max_output_size)
        print('Getting poses from closed loop trajectory CSV...')
        poses = read_trajectory_csv_to_dict(str((self.mps_data_dir / 'closed_loop_trajectory.csv').absolute()))
        print('Creating Aria frames...')
        total = provider.get_num_data(provider.get_stream_id_from_label('camera-rgb'))
        indices = np.linspace(0, total-1, self.max_frames).astype(int).tolist() if total >= self.max_frames else range(total)
        print(f'total_images={total}, processing len(indices)={len(indices)} ')
        frames = [to_aria_image_frame(provider, i, cameras, poses, self.output_dir, max_output_size=self.max_output_size) for i in indices]
        print('Creating NerfStudio frames...')
        document = dict(camera_model=ARIA_CAMERA_MODEL, frames=[to_nerfstudio_frame(f) for f in frames],
                        fisheye_crop_radius=707.5 * (frames[0].camera.width/1408))
        points = self.mps_data_dir / 'global_points.csv.gz'
        if not points.exists():
            points = self.mps_data_dir / 'semidense_points.csv.gz'
        if points.exists():
            print('Found global points, saving to PLY...')
            selected = filter_points_from_confidence(mps.read_global_point_cloud(str(points)))
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(np.asarray([p.position_world for p in selected]))
            o3d.io.write_point_cloud(str(self.output_dir / 'global_points.ply'), cloud)
            document['ply_file_path'] = 'global_points.ply'
        else:
            print('No global points found!')
        print('Writing transforms.json')
        (self.output_dir / 'transforms.json').write_text(json.dumps(document), encoding='UTF-8')


if __name__ == '__main__':
    tyro.extras.set_accent_color('bright_yellow')
    tyro.cli(ProcessProjectAria).main()
