import xml.etree.ElementTree as ET
import numpy as np
from nerfstudio.process_data.capture_io import write_transforms, pose_summary
from nerfstudio.utils.rich_utils import CONSOLE


def _find_param(calib_xml: ET.Element, param_name: str):
    element = calib_xml.find(param_name)
    return 0.0 if element is None else float(element.text)


def metashape_to_json(image_filename_map, xml_filename, output_dir, ply_filename=None, verbose=False):
    chunk = ET.parse(xml_filename).getroot()[0]
    sensors = chunk.find('sensors')
    if sensors is None:
        raise ValueError('No sensors found')
    calibrated = [s for s in sensors.iter('sensor') if s.get('type') == 'spherical' or s.find('calibration')]
    if not calibrated:
        raise ValueError('No calibrated sensor found in Metashape XML')
    kind = calibrated[0].get('type')
    if any(s.get('type') != kind for s in calibrated):
        raise ValueError('All Metashape sensors do not have the same sensor type. nerfstudio does not support per-frame camera_model types.Only one camera type can be used: frame, fisheye or spherical (perspective, fisheye or equirectangular)')
    kinds = dict(frame='OPENCV', fisheye='OPENCV_FISHEYE', spherical='EQUIRECTANGULAR')
    if kind not in kinds:
        raise ValueError(f"Unsupported Metashape sensor type '{kind}'")
    document = {'camera_model': kinds[kind]}
    intrinsics = {}
    for sensor in calibrated:
        resolution = sensor.find('resolution')
        assert resolution is not None, 'Resolution not found in Metashape xml'
        width, height = int(resolution.get('width')), int(resolution.get('height'))
        values = dict(w=width, h=height)
        calib = sensor.find('calibration')
        if calib is None:
            assert kind == 'spherical', 'Only spherical sensors should have no intrinsics'
            values.update(fl_x=width/2, fl_y=height, cx=width/2, cy=height/2)
        else:
            focal = calib.find('f')
            assert focal is not None, 'Focal length not found in Metashape xml'
            values.update(fl_x=float(focal.text), fl_y=float(focal.text),
                          cx=width/2+_find_param(calib, 'cx'), cy=height/2+_find_param(calib, 'cy'))
            values.update({k: _find_param(calib, k) for k in ('k1', 'k2', 'k3', 'k4', 'p1', 'p2')})
        intrinsics[sensor.get('id')] = values
    components = {}
    collection = chunk.find('components')
    if collection is not None:
        for component in collection.iter('component'):
            transform = component.find('transform')
            if transform is None:
                continue
            pose = np.eye(4)
            rotation, translation, scale = [transform.find(k) for k in ('rotation', 'translation', 'scale')]
            if rotation is not None:
                pose[:3, :3] = np.fromstring(rotation.text, sep=' ').reshape(3, 3)
            if translation is not None:
                pose[:3, 3] = np.fromstring(translation.text, sep=' ') / (1 if scale is None else float(scale.text))
            components[component.get('id')] = pose
    cameras = chunk.find('cameras')
    assert cameras is not None, 'Cameras not found in Metashape xml'
    frames, skipped = [], 0
    for camera in cameras.iter('camera'):
        label = camera.get('label')
        assert isinstance(label, str)
        key = label if label in image_filename_map else label.split('.')[0]
        if key not in image_filename_map:
            if verbose:
                CONSOLE.print(f'Missing image for {label}, Skipping')
            continue
        sensor_id, transform = camera.get('sensor_id'), camera.find('transform')
        if sensor_id not in intrinsics or transform is None:
            if verbose:
                reason = 'sensor calibration' if sensor_id not in intrinsics else 'transforms data'
                CONSOLE.print(f'Missing {reason} for {label}, Skipping')
            skipped += 1
            continue
        pose = np.fromstring(transform.text, sep=' ').reshape(4, 4)
        component = components.get(camera.get('component_id'))
        if component is not None:
            pose = component @ pose
        pose = pose[[2, 0, 1, 3]] @ np.diag([1, -1, -1, 1])
        frames.append(dict(file_path=image_filename_map[key].as_posix(), **intrinsics[sensor_id], transform_matrix=pose.tolist()))
    applied = np.eye(4)[[2, 0, 1], :]
    document.update(frames=frames, applied_transform=applied.tolist())
    messages = []
    if ply_filename is not None:
        import open3d as o3d
        assert ply_filename.exists()
        cloud = o3d.io.read_point_cloud(str(ply_filename))
        cloud.points = o3d.utility.Vector3dVector(np.asarray(cloud.points) @ applied[:, :3].T + applied[:, 3])
        o3d.io.write_point_cloud(str(output_dir / 'sparse_pc.ply'), cloud)
        document['ply_file_path'] = 'sparse_pc.ply'
        messages.append(f'Imported {ply_filename} as starting points')
    write_transforms(output_dir, document)
    return messages + pose_summary(skipped, len(frames))
