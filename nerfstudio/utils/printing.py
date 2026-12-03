import math
from nerfstudio.utils.rich_utils import CONSOLE


def print_tcnn_speed_warning(module_name: str):
    CONSOLE.line()
    for message in (f'[bold yellow]WARNING: Using a slow implementation for the {module_name} module. ', '[bold yellow]:person_running: :person_running: Install tcnn for speedups :person_running: :person_running:', '[yellow]pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch'):
        CONSOLE.print(message)
    CONSOLE.line()


def human_format(num):
    power = math.floor(math.log(num,1000))
    unit = ('','K','M','B','T','P')[power]
    return f'{num / 1000 ** power:.2f} {unit}'
