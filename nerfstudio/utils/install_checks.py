import shutil
import subprocess
import sys
from nerfstudio.utils.rich_utils import CONSOLE


def check_ffmpeg_installed():
    if shutil.which('ffmpeg') is None:
        CONSOLE.print('[bold red]Could not find ffmpeg. Please install ffmpeg.')
        print('See https://ffmpeg.org/download.html for installation instructions.')
        sys.exit(1)


def check_colmap_installed(colmap_cmd: str):
    result = subprocess.run(f'{colmap_cmd} -h',shell=True,capture_output=True,check=False)
    if result.returncode:
        CONSOLE.print('[bold red]Could not find COLMAP. Please install COLMAP.')
        print('See https://colmap.github.io/install.html for installation instructions.')
        sys.exit(1)


def check_curl_installed():
    if shutil.which('curl') is None:
        CONSOLE.print('[bold red]Could not find [yellow]curl[red], Please install [yellow]curl')
        sys.exit(1)
