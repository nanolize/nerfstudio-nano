from dataclasses import dataclass
from nerfstudio.process_data import equirect_utils, process_data_utils
from nerfstudio.process_data.colmap_converter_to_nerfstudio_dataset import ColmapConverterToNerfstudioDataset
from nerfstudio.utils.rich_utils import CONSOLE


@dataclass
class ImagesToNerfstudioDataset(ColmapConverterToNerfstudioDataset):
    percent_radius_crop: float = 1.0

    def main(self) -> None:
        require_model = self.colmap_model_path != self.default_colmap_path()
        if require_model:
            if not self.skip_colmap:
                raise RuntimeError('The --colmap-model-path can only be used when --skip-colmap is not set.')
            if not self.absolute_colmap_model_path.exists():
                raise RuntimeError(f'The colmap-model-path {self.absolute_colmap_model_path} does not exist.')
        if self.camera_type == 'equirectangular':
            if self.eval_data is not None:
                raise ValueError('Cannot use eval_data with camera_type equirectangular.')
            size = equirect_utils.compute_resolution_from_equirect(self.data, self.images_per_equirect)
            CONSOLE.log(f'Generating {self.images_per_equirect} {size} sized images per equirectangular image')
            self.data = equirect_utils.generate_planar_projections_from_equirectangular(self.data, size, self.images_per_equirect, crop_factor=self.crop_factor)
            self.camera_type = 'perspective'
        rename = None
        saved_mask = False
        if self.skip_image_processing:
            count = len(process_data_utils.list_images(self.data))
            if not count:
                raise RuntimeError('No usable images in the data folder.')
        else:
            rename = {}
            datasets = [(self.data, 'frame_' if self.eval_data is None else 'frame_train_', False)]
            if self.eval_data is not None:
                datasets.append((self.eval_data, 'frame_eval_', True))
            for directory, prefix, keep in datasets:
                mapping = process_data_utils.copy_images(directory, image_dir=self.image_dir,
                    crop_factor=self.crop_factor, image_prefix=prefix, verbose=self.verbose,
                    num_downscales=self.num_downscales, same_dimensions=self.same_dimensions, keep_image_dir=keep)
                rename.update({old.relative_to(directory).as_posix(): new.name for old, new in mapping.items()})
            count = len(rename)
            saved_mask = process_data_utils.save_mask(image_dir=self.image_dir, num_downscales=self.num_downscales,
                crop_factor=(0., 0., 0., 0.), percent_radius=self.percent_radius_crop) is not None
        summary = [f'Starting with {count} images'] + (['Saved mask(s)'] if saved_mask else [])
        if not self.skip_colmap:
            self._run_colmap()
            require_model, rename = True, None
        depths, depth_summary = self._export_depth()
        summary.extend(depth_summary)
        if require_model and not (self.absolute_colmap_model_path / 'cameras.bin').exists():
            raise RuntimeError(f"Could not find existing COLMAP results ({self.colmap_model_path / 'cameras.bin'}).")
        summary.extend(self._save_transforms(count, depths, None, rename))
        CONSOLE.log('[bold green]:tada: :tada: :tada: All DONE :tada: :tada: :tada:')
        for message in summary:
            CONSOLE.log(message)
