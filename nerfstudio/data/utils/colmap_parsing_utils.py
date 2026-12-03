from collections import namedtuple
from pathlib import Path
import struct
import numpy as np

CameraModel = namedtuple('CameraModel', 'model_id model_name num_params')
Camera = namedtuple('Camera', 'id model width height params')
BaseImage = namedtuple('Image', 'id qvec tvec camera_id name xys point3D_ids')
Point3D = namedtuple('Point3D', 'id xyz rgb error image_ids point2D_idxs')


class Image(BaseImage):
    def qvec2rotmat(self):
        return qvec2rotmat(self.qvec)


CAMERA_MODELS = {CameraModel(i, name, count) for i, (name, count) in enumerate([
    ('SIMPLE_PINHOLE', 3), ('PINHOLE', 4), ('SIMPLE_RADIAL', 4), ('RADIAL', 5),
    ('OPENCV', 8), ('OPENCV_FISHEYE', 8), ('FULL_OPENCV', 12), ('FOV', 5),
    ('SIMPLE_RADIAL_FISHEYE', 4), ('RADIAL_FISHEYE', 5), ('THIN_PRISM_FISHEYE', 12)])}
CAMERA_MODEL_IDS = {m.model_id: m for m in CAMERA_MODELS}
CAMERA_MODEL_NAMES = {m.model_name: m for m in CAMERA_MODELS}


def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character='<'):
    return struct.unpack(endian_character + format_char_sequence, fid.read(num_bytes))


def write_next_bytes(fid, data, format_char_sequence, endian_character='<'):
    items = data if isinstance(data, (tuple, list)) else (data,)
    fid.write(struct.pack(endian_character + format_char_sequence, *items))


def _read(stream, fmt):
    return read_next_bytes(stream, struct.calcsize('<' + fmt), fmt)


def _put(stream, fmt, *values):
    stream.write(struct.pack('<' + fmt, *values))


def _records(stream):
    for line in stream:
        if line.strip() and not line.lstrip().startswith('#'):
            yield line.split()


def read_cameras_text(path):
    result = {}
    with open(path) as stream:
        for row in _records(stream):
            ident = int(row[0])
            result[ident] = Camera(ident, row[1], int(row[2]), int(row[3]), np.asarray(row[4:], float))
    return result


def read_images_text(path):
    result = {}
    with open(path) as stream:
        for row in _records(stream):
            observations = stream.readline().split()
            ident = int(row[0])
            coords = np.array([observations[::3], observations[1::3]], dtype=float).T
            result[ident] = Image(ident, np.asarray(row[1:5], float), np.asarray(row[5:8], float), int(row[8]), row[9], coords, np.array([int(x) for x in observations[2::3]]))
    return result


def read_points3D_text(path):
    result = {}
    with open(path) as stream:
        for row in _records(stream):
            ident = int(row[0])
            result[ident] = Point3D(ident, np.asarray(row[1:4], float), np.asarray(row[4:7], int), float(row[7]), np.array([int(x) for x in row[8::2]]), np.array([int(x) for x in row[9::2]]))
    return result


def read_cameras_binary(path_to_model_file):
    result = {}
    with open(path_to_model_file, 'rb') as stream:
        total, = _read(stream, 'Q')
        for _ in range(total):
            ident, model_id, w, h = _read(stream, 'iiQQ')
            model = CAMERA_MODEL_IDS[model_id]
            result[ident] = Camera(ident, model.model_name, w, h, np.array(_read(stream, 'd' * model.num_params)))
    assert len(result) == total
    return result


def read_images_binary(path_to_model_file):
    result = {}
    with open(path_to_model_file, 'rb') as stream:
        for _ in range(_read(stream, 'Q')[0]):
            header = _read(stream, 'i7di')
            name = bytearray()
            while True:
                char = _read(stream, 'c')[0]
                if char == b'\0':
                    break
                name.extend(char)
            count = _read(stream, 'Q')[0]
            observations = _read(stream, 'ddq' * count)
            coords = np.array((observations[::3], observations[1::3]), dtype=float).T
            result[header[0]] = Image(header[0], np.array(header[1:5]), np.array(header[5:8]), header[8], name.decode('utf-8'), coords, np.array(observations[2::3]))
    return result


def read_points3D_binary(path_to_model_file):
    result = {}
    with open(path_to_model_file, 'rb') as stream:
        for _ in range(_read(stream, 'Q')[0]):
            row = _read(stream, 'Q3d3Bd')
            track = _read(stream, 'ii' * _read(stream, 'Q')[0])
            result[row[0]] = Point3D(row[0], np.array(row[1:4]), np.array(row[4:7]), np.array(row[7]), np.array(track[::2]), np.array(track[1::2]))
    return result


def write_cameras_binary(cameras, path_to_model_file):
    with open(path_to_model_file, 'wb') as stream:
        _put(stream, 'Q', len(cameras))
        for camera in cameras.values():
            _put(stream, 'iiQQ', camera.id, CAMERA_MODEL_NAMES[camera.model].model_id, camera.width, camera.height)
            _put(stream, 'd' * len(camera.params), *camera.params)
    return cameras


def write_images_binary(images, path_to_model_file):
    with open(path_to_model_file, 'wb') as stream:
        _put(stream, 'Q', len(images))
        for image in images.values():
            _put(stream, 'i7di', image.id, *image.qvec, *image.tvec, image.camera_id)
            for char in image.name:
                _put(stream, 'c', char.encode('utf-8'))
            stream.write(b'\0')
            _put(stream, 'Q', len(image.point3D_ids))
            for coord, ident in zip(image.xys, image.point3D_ids):
                _put(stream, 'ddq', *coord, ident)


def write_points3D_binary(points3D, path_to_model_file):
    with open(path_to_model_file, 'wb') as stream:
        _put(stream, 'Q', len(points3D))
        for point in points3D.values():
            _put(stream, 'Q3d3BdQ', point.id, *point.xyz, *point.rgb, point.error, len(point.image_ids))
            for image, index in zip(point.image_ids, point.point2D_idxs):
                _put(stream, 'ii', image, index)


def _line(stream, items):
    stream.write(' '.join(str(x) for x in items) + '\n')


def write_cameras_text(cameras, path):
    with open(path, 'w') as stream:
        stream.write(f'# Camera list with one line of data per camera:\n#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n# Number of cameras: {len(cameras)}\n')
        for camera in cameras.values():
            _line(stream, [camera.id, camera.model, camera.width, camera.height, *camera.params])


def write_images_text(images, path):
    mean = sum(len(i.point3D_ids) for i in images.values()) / len(images) if images else 0
    with open(path, 'w') as stream:
        stream.write(f'# Image list with two lines of data per image:\n#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n#   POINTS2D[] as (X, Y, POINT3D_ID)\n# Number of images: {len(images)}, mean observations per image: {mean}\n')
        for image in images.values():
            _line(stream, [image.id, *image.qvec, *image.tvec, image.camera_id, image.name])
            _line(stream, [v for xy, point in zip(image.xys, image.point3D_ids) for v in (*xy, point)])


def write_points3D_text(points3D, path):
    mean = sum(len(p.image_ids) for p in points3D.values()) / len(points3D) if points3D else 0
    with open(path, 'w') as stream:
        stream.write(f'# 3D point list with one line of data per point:\n#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n# Number of points: {len(points3D)}, mean track length: {mean}\n')
        for point in points3D.values():
            stream.write(' '.join(map(str, [point.id, *point.xyz, *point.rgb, point.error])) + ' ')
            _line(stream, [v for pair in zip(point.image_ids, point.point2D_idxs) for v in pair])


def detect_model_format(path, ext):
    found = all((Path(path) / (name + ext)).is_file() for name in ('cameras', 'images', 'points3D'))
    if found:
        print(f"Detected model format: '{ext}'")
    return found


def read_model(path, ext=''):
    if not ext:
        ext = next((e for e in ('.bin', '.txt') if detect_model_format(path, e)), '')
        if not ext:
            print("Provide model format: '.bin' or '.txt'")
            return None
    readers = (read_cameras_text, read_images_text, read_points3D_text) if ext == '.txt' else (read_cameras_binary, read_images_binary, read_points3D_binary)
    return tuple(read(Path(path) / (name + ext)) for read, name in zip(readers, ('cameras', 'images', 'points3D')))


def write_model(cameras, images, points3D, path, ext='.bin'):
    writers = (write_cameras_text, write_images_text, write_points3D_text) if ext == '.txt' else (write_cameras_binary, write_images_binary, write_points3D_binary)
    for write, name, data in zip(writers, ('cameras', 'images', 'points3D'), (cameras, images, points3D)):
        write(data, Path(path) / (name + ext))
    return cameras, images, points3D


def qvec2rotmat(qvec):
    scalar = qvec[0]
    vector = np.asarray(qvec[1:])
    x, y, z = vector
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (np.outer(vector, vector) - vector.dot(vector) * np.eye(3) + scalar * skew)


def rotmat2qvec(R):
    symmetric = R + R.T - np.eye(3) * np.trace(R)
    cross = np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]])
    matrix = np.empty((4, 4))
    matrix[:3, :3] = symmetric
    matrix[3, :3] = matrix[:3, 3] = cross
    matrix[3, 3] = np.trace(R)
    _, vectors = np.linalg.eigh(matrix / 3)
    quat = np.roll(vectors[:, -1], 1)
    return -quat if quat[0] < 0 else quat
