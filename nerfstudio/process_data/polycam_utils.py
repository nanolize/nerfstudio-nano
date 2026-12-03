import json
import numpy as np
from nerfstudio.process_data import process_data_utils
from nerfstudio.process_data.capture_io import write_transforms, sampling_summary
from nerfstudio.utils import io
from nerfstudio.utils.rich_utils import CONSOLE


def polycam_to_json(image_filenames, depth_filenames, glb_filename, cameras_dir, output_dir,
                    min_blur_score=0.0, crop_border_pixels=0):
    frames = []
    skipped = 0
    for i, path in enumerate(image_filenames, 1):
        camera = io.load_from_json(cameras_dir / (path.stem + '.json'))
        if camera.get('blur_score', min_blur_score) < min_blur_score:
            skipped += 1
            continue
        frame = dict(fl_x=camera['fx'], fl_y=camera['fy'], cx=camera['cx']-crop_border_pixels,
            cy=camera['cy']-crop_border_pixels, w=camera['width']-2*crop_border_pixels,
            h=camera['height']-2*crop_border_pixels, file_path=f'./images/frame_{i:05d}{path.suffix}')
        frame['transform_matrix'] = [[camera[f't_{row}{col}'] for col in range(4)] for row in (2, 0, 1)] + [[0., 0., 0., 1.]]
        if len(depth_filenames) == len(image_filenames):
            frame['depth_file_path'] = f'./depth/frame_{i:05d}{depth_filenames[i-1].suffix}'
        frames.append(frame)
    document = dict(camera_model='OPENCV', orientation_override='none', frames=frames)
    if glb_filename is not None:
        import open3d as o3d
        mesh = o3d.io.read_triangle_mesh(str(glb_filename), enable_post_processing=True)
        texture = np.asarray(mesh.textures[0])
        points = np.asarray(mesh.vertices)[np.asarray(mesh.triangles).ravel()]
        uv = np.asarray(mesh.triangle_uvs)
        rgb = texture[(uv[:, 1]*texture.shape[0]).astype(int), (uv[:, 0]*texture.shape[1]).astype(int)]
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        cloud.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64)/255)
        cloud = cloud.remove_duplicated_points()
        with (glb_filename.parent / 'mesh_info.json').open() as stream:
            alignment = np.asarray(json.load(stream)['alignmentTransform']).reshape(4, 4).T
        cloud = cloud.transform(np.linalg.inv(alignment))
        cloud.points = o3d.utility.Vector3dVector(np.asarray(cloud.points)[:, [2, 0, 1]])
        o3d.io.write_point_cloud(str(output_dir / 'point_cloud.ply'), cloud)
        document['ply_file_path'] = 'point_cloud.ply'
    write_transforms(output_dir, document)
    messages = [f'Skipped {skipped} frames due to low blur score.'] if skipped else []
    messages.append(f'Final dataset is {len(frames)} frames.')
    if not frames:
        CONSOLE.print('[bold red]No images remain after filtering, exiting')
        raise SystemExit(1)
    return messages


def process_images(polycam_image_dir, image_dir, crop_border_pixels=15, max_dataset_size=600,
                   num_downscales=3, verbose=True):
    sources, total = process_data_utils.get_image_filenames(polycam_image_dir, max_dataset_size)
    result = process_data_utils.copy_images_list(sources, image_dir=image_dir,
        crop_border_pixels=crop_border_pixels, verbose=verbose, num_downscales=num_downscales)
    if not result:
        CONSOLE.print('[bold red]No images found, exiting')
        raise SystemExit(1)
    return sampling_summary(len(result), total, max_dataset_size), sources


def process_depth_maps(polycam_depth_dir, depth_dir, num_processed_images, crop_border_pixels=15,
                       max_dataset_size=600, num_downscales=3, verbose=True):
    sources, total = process_data_utils.get_image_filenames(polycam_depth_dir, max_dataset_size)
    outputs = process_data_utils.copy_and_upscale_polycam_depth_maps_list(sources, depth_dir=depth_dir,
        num_downscales=num_downscales, crop_border_pixels=crop_border_pixels, verbose=verbose)
    if num_processed_images != len(outputs):
        raise ValueError(f'Expected same amount of depth maps as images. Instead got {num_processed_images} images and {len(outputs)} depth maps')
    return sampling_summary(len(outputs), total, crop_border_pixels), sources
