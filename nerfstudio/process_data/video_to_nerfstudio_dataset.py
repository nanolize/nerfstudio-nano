import shutil
from dataclasses import dataclass
from typing import Literal, Optional
from nerfstudio.process_data import equirect_utils, process_data_utils
from nerfstudio.process_data.colmap_converter_to_nerfstudio_dataset import ColmapConverterToNerfstudioDataset
from nerfstudio.utils.rich_utils import CONSOLE


@dataclass
class VideoToNerfstudioDataset(ColmapConverterToNerfstudioDataset):
    num_frames_target: int = 300
    percent_radius_crop: float = 1.0
    matching_method: Literal['exhaustive', 'sequential', 'vocab_tree'] = 'sequential'
    random_seed: Optional[int] = None
    eval_random_seed: Optional[int] = None

    def main(self) -> None:
        spherical = self.camera_type == 'equirectangular'
        extraction_dir = self.output_dir / 'temp_images' if spherical else self.image_dir
        args = dict(image_dir=extraction_dir, num_frames_target=self.num_frames_target,
                    num_downscales=0 if spherical else self.num_downscales,
                    crop_factor=(0., 0., 0., 0.) if spherical else self.crop_factor, verbose=self.verbose)
        summary, count = process_data_utils.convert_video_to_images(self.data, **args,
            image_prefix='frame_train_' if self.eval_data is not None and not spherical else 'frame_', random_seed=self.random_seed)
        if spherical:
            if self.eval_data is not None:
                raise ValueError('Cannot use eval_data with camera_type equirectangular.')
            size = equirect_utils.compute_resolution_from_equirect(extraction_dir, self.images_per_equirect)
            equirect_utils.generate_planar_projections_from_equirectangular(extraction_dir, size, self.images_per_equirect, crop_factor=self.crop_factor)
            process_data_utils.copy_images(extraction_dir / 'planar_projections', image_dir=self.image_dir, verbose=False)
            shutil.rmtree(extraction_dir, ignore_errors=True)
            self.camera_type = 'perspective'
            summary.append(process_data_utils.downscale_images(self.image_dir, self.num_downscales, verbose=self.verbose))
        elif self.eval_data is not None:
            extra, n = process_data_utils.convert_video_to_images(self.eval_data, **args,
                image_prefix='frame_eval_', keep_image_dir=True, random_seed=self.eval_random_seed)
            summary.extend(extra)
            count += n
        mask = process_data_utils.save_mask(image_dir=self.image_dir, num_downscales=self.num_downscales,
            crop_factor=(0., 0., 0., 0.), percent_radius=self.percent_radius_crop)
        if mask is not None:
            summary.append(f'Saved mask to {mask}')
        if not self.skip_colmap:
            self._run_colmap(mask)
        depths, extra = self._export_depth()
        summary.extend(extra)
        summary.extend(self._save_transforms(count, depths, mask))
        CONSOLE.log('[bold green]:tada: :tada: :tada: All DONE :tada: :tada: :tada:')
        for message in summary:
            CONSOLE.log(message)
