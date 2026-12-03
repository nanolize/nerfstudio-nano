from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Tuple
import cv2
import numpy as np
import tyro
from nuscenes.nuscenes import NuScenes as NuScenesDatabase
from nuscenes.utils.geometry_utils import BoxVisibility, view_points
from tqdm import tqdm


@dataclass
class ProcessNuScenesMasks:
    data_dir: Path
    output_dir: Path
    version: Literal['v1.0-mini', 'v1.0-trainval'] = 'v1.0-mini'
    velocity_thresh: float = .75
    cameras: Tuple[Literal['FRONT', 'FRONT_LEFT', 'FRONT_RIGHT', 'BACK', 'BACK_LEFT', 'BACK_RIGHT'], ...] = ('FRONT', 'FRONT_LEFT', 'FRONT_RIGHT', 'BACK', 'BACK_LEFT', 'BACK_RIGHT')
    verbose: bool = False

    def main(self) -> None:
        database = NuScenesDatabase(version=self.version, dataroot=str(self.data_dir.absolute()), verbose=self.verbose)
        channels = ['CAM_' + camera for camera in self.cameras]
        for channel in channels:
            (self.output_dir / 'masks' / channel).mkdir(parents=True, exist_ok=True)
        dynamic = {}
        for instance in database.instance:
            token = instance['first_annotation_token']
            moving = False
            while token:
                if not np.linalg.norm(database.box_velocity(token)) < self.velocity_thresh:
                    moving = True
                    break
                token = database.get('sample_annotation', token)['next']
            instance['is_dynamic'] = moving
            dynamic[instance['token']] = moving
        faces = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (0, 3, 7, 4), (1, 2, 6, 5))
        for sample in tqdm(sorted(database.sample, key=lambda item: (item['scene_token'], item['timestamp']))):
            preview = []
            for channel in channels:
                token = sample['data'][channel]
                image = database.get('sample_data', token)
                intrinsic = np.asarray(database.get('calibrated_sensor', image['calibrated_sensor_token'])['camera_intrinsic'])
                _, boxes, _ = database.get_sample_data(token, box_vis_level=BoxVisibility.ANY)
                mask = np.ones((900, 1600), dtype=np.uint8)
                if channel == 'CAM_BACK':
                    mask[-100:, :] = 0
                for box in boxes:
                    if dynamic[database.get('sample_annotation', box.token)['instance_token']]:
                        pixels = view_points(box.corners(), intrinsic, normalize=True)[:2].round().astype(int).T
                        for face in faces:
                            cv2.fillPoly(mask, [pixels[list(face)]], 0)
                name = Path(image['filename']).name.replace('jpg', 'png')
                cv2.imwrite(str(self.output_dir / 'masks' / channel / name), mask * 255)
                if self.verbose:
                    rgb = cv2.imread(str(self.data_dir / image['filename']))
                    excluded = ~mask.astype(bool)
                    rgb[excluded] -= np.minimum(rgb[excluded], 100)
                    preview.append(rgb)
            if self.verbose:
                if len(preview) in (3, 6):
                    rows = [np.hstack(preview[i:i+3]) for i in range(0, len(preview), 3)]
                    display = cv2.resize(np.vstack(rows), (1600, 300*len(rows)))
                elif len(preview) == 1:
                    display = preview[0]
                else:
                    raise ValueError('Only support 1 or 3 or 6 cameras for viz')
                cv2.imshow('', display)
                cv2.waitKey(1)


def entrypoint():
    tyro.extras.set_accent_color('bright_yellow')
    tyro.cli(ProcessNuScenesMasks).main()


if __name__ == '__main__':
    entrypoint()
