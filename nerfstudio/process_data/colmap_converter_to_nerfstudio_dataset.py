from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Tuple
from nerfstudio.process_data import colmap_utils, hloc_utils, process_data_utils
from nerfstudio.process_data.base_converter_to_nerfstudio_dataset import BaseConverterToNerfstudioDataset
from nerfstudio.process_data.process_data_utils import CAMERA_MODELS
from nerfstudio.utils import install_checks
from nerfstudio.utils.rich_utils import CONSOLE


@dataclass
class ColmapConverterToNerfstudioDataset(BaseConverterToNerfstudioDataset):
    camera_type: Literal['perspective', 'fisheye', 'equirectangular', 'pinhole', 'simple_pinhole'] = 'perspective'
    matching_method: Literal['exhaustive', 'sequential', 'vocab_tree'] = 'vocab_tree'
    sfm_tool: Literal['any', 'colmap', 'hloc'] = 'any'
    refine_pixsfm: bool = False
    refine_intrinsics: bool = True
    feature_type: Literal['any', 'sift', 'superpoint', 'superpoint_aachen', 'superpoint_max', 'superpoint_inloc', 'r2d2', 'd2net-ss', 'sosnet', 'disk'] = 'any'
    matcher_type: Literal['any', 'NN', 'superglue', 'superglue-fast', 'NN-superpoint', 'NN-ratio', 'NN-mutual', 'adalam', 'disk+lightglue', 'superpoint+lightglue'] = 'any'
    num_downscales: int = 3
    skip_colmap: bool = False
    skip_image_processing: bool = False
    colmap_model_path: Path = Path('colmap/sparse/0')
    colmap_cmd: str = 'colmap'
    images_per_equirect: Literal[8, 14] = 8
    crop_factor: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    crop_bottom: float = 0.0
    gpu: bool = True
    use_sfm_depth: bool = False
    include_depth_debug: bool = False
    same_dimensions: bool = True
    use_single_camera_mode: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        install_checks.check_ffmpeg_installed()
        install_checks.check_colmap_installed(self.colmap_cmd)
        if self.crop_bottom < 0 or self.crop_bottom > 1:
            raise RuntimeError('crop_bottom must be set between 0 and 1.')
        if self.crop_bottom > 0:
            self.crop_factor = (0., self.crop_bottom, 0., 0.)

    @staticmethod
    def default_colmap_path() -> Path:
        return Path('colmap', 'sparse', '0')

    @property
    def absolute_colmap_model_path(self) -> Path:
        return self.output_dir.joinpath(self.colmap_model_path)

    @property
    def absolute_colmap_path(self) -> Path:
        return self.output_dir.joinpath('colmap')

    def _save_transforms(self, num_frames, image_id_to_depth_path=None, camera_mask_path=None, image_rename_map=None):
        if not (self.absolute_colmap_model_path / 'cameras.bin').exists():
            CONSOLE.log('[bold yellow]Warning: Could not find existing COLMAP results. Not generating transforms.json')
            return []
        with CONSOLE.status('[bold yellow]Saving results to transforms.json', spinner='balloon'):
            matched = colmap_utils.colmap_to_json(recon_dir=self.absolute_colmap_model_path,
                output_dir=self.output_dir, image_id_to_depth_path=image_id_to_depth_path,
                camera_mask_path=camera_mask_path, image_rename_map=image_rename_map,
                use_single_camera_mode=self.use_single_camera_mode)
        return [f'Colmap matched {matched} images', colmap_utils.get_matching_summary(num_frames, matched)]

    def _export_depth(self):
        if not self.use_sfm_depth:
            return None, []
        directory = self.output_dir / 'depth'
        directory.mkdir(parents=True, exist_ok=True)
        model = self.absolute_colmap_model_path if self.skip_colmap else self.output_dir / self.default_colmap_path()
        depths = colmap_utils.create_sfm_depth(recon_dir=model, output_dir=directory,
            include_depth_debug=self.include_depth_debug, input_images_dir=self.image_dir, verbose=self.verbose)
        summary = process_data_utils.downscale_images(directory, self.num_downscales, folder_name='depths',
                                                     nearest_neighbor=True, verbose=self.verbose)
        return depths, [summary]

    def _run_colmap(self, mask_path=None):
        self.absolute_colmap_path.mkdir(parents=True, exist_ok=True)
        tool, feature, matcher = process_data_utils.find_tool_feature_matcher_combination(self.sfm_tool, self.feature_type, self.matcher_type)
        if self.refine_pixsfm:
            assert tool == 'hloc', 'refine_pixsfm only works with sfm_tool hloc'
        if not self.use_single_camera_mode:
            assert tool == 'hloc', 'not_use_single_camera_mode only works with sfm_tool hloc'
        args = dict(image_dir=self.data if self.skip_image_processing else self.image_dir,
                    colmap_dir=self.absolute_colmap_path, camera_model=CAMERA_MODELS[self.camera_type],
                    verbose=self.verbose, matching_method=self.matching_method)
        if tool == 'colmap':
            colmap_utils.run_colmap(**args, camera_mask_path=mask_path, gpu=self.gpu,
                                   refine_intrinsics=self.refine_intrinsics, colmap_cmd=self.colmap_cmd)
        elif tool == 'hloc':
            if mask_path is not None:
                raise RuntimeError('Cannot use a mask with hloc. Please remove the cropping options and try again.')
            assert feature is not None and matcher is not None and matcher != 'NN'
            hloc_utils.run_hloc(**args, feature_type=feature, matcher_type=matcher,
                               refine_pixsfm=self.refine_pixsfm, use_single_camera_mode=self.use_single_camera_mode)
        else:
            raise RuntimeError('Invalid combination of sfm_tool, feature_type, and matcher_type, exiting')
