from pathlib import Path
from nerfstudio.process_data.process_data_utils import CameraModel
from nerfstudio.utils.rich_utils import CONSOLE


def run_hloc(image_dir: Path, colmap_dir: Path, camera_model: CameraModel, verbose=False,
             matching_method='vocab_tree', feature_type='superpoint_aachen', matcher_type='superglue',
             num_matched=50, refine_pixsfm=False, use_single_camera_mode=True):
    try:
        import pycolmap
        from hloc import extract_features, match_features, pairs_from_exhaustive, pairs_from_retrieval, reconstruction
    except ImportError:
        CONSOLE.print(f'[bold red]Error: To use this set of parameters ({feature_type}/{matcher_type}/hloc), you must install hloc toolbox!!')
        raise SystemExit(1)
    try:
        from pixsfm.refine_hloc import PixSfM
    except ImportError:
        if refine_pixsfm:
            CONSOLE.print('[bold red]Error: use refine_pixsfm, you must install pixel-perfect-sfm toolbox!!')
            raise SystemExit(1)
    pairs = colmap_dir / 'pairs-netvlad.txt'
    features, matches = colmap_dir / 'features.h5', colmap_dir / 'matches.h5'
    references = [p.relative_to(image_dir).as_posix() for p in image_dir.iterdir()]
    extract_features.main(extract_features.confs[feature_type], image_dir, image_list=references, feature_path=features)
    if matching_method == 'exhaustive':
        pairs_from_exhaustive.main(pairs, image_list=references)
    else:
        retrieval = extract_features.main(extract_features.confs['netvlad'], image_dir, colmap_dir)
        pairs_from_retrieval.main(retrieval, pairs, num_matched=min(len(references), num_matched))
    match_features.main(match_features.confs[matcher_type], pairs, features=features, matches=matches)
    options = dict(camera_mode=pycolmap.CameraMode.SINGLE if use_single_camera_mode else pycolmap.CameraMode.PER_IMAGE,
                   image_options=pycolmap.ImageReaderOptions(camera_model=camera_model.value), verbose=verbose)
    args = (colmap_dir / 'sparse/0', image_dir, pairs, features, matches)
    if refine_pixsfm:
        refiner = PixSfM(conf={'dense_features': {'use_cache': True}, 'KA': {'dense_features': {'use_cache': True}, 'max_kps_per_problem': 1000}, 'BA': {'strategy': 'costmaps'}})
        model, _ = refiner.reconstruction(*args, image_list=references, **options)
        print('Refined', model.summary())
    else:
        reconstruction.main(*args, **options)
