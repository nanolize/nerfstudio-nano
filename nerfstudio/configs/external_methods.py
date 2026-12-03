import inspect
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import tyro
from rich.prompt import Confirm
from nerfstudio.utils.rich_utils import CONSOLE


@dataclass
class ExternalMethod:
    instructions: str
    configurations: List[Tuple[str, str]]
    pip_package: Optional[str] = None


def _method(title, page, package, configurations, colon=True, enable=None, installation=None):
    instruction = installation or f'by running:\n  [grey]pip install {package}[/grey]'
    return ExternalMethod(f'[bold yellow]{title}[/bold yellow]\nFor more information visit{":" if colon else ""} https://docs.nerf.studio/{page}\n\nTo enable {enable or title}, you must install it first {instruction}', configurations, package)


external_methods = [
    _method('Instruct-NeRF2NeRF', 'nerfology/methods/in2n.html', 'git+https://github.com/ayaanzhaque/instruct-nerf2nerf', [('in2n', 'Instruct-NeRF2NeRF. Full model, used in paper'), ('in2n-small', 'Instruct-NeRF2NeRF. Half precision model'), ('in2n-tiny', 'Instruct-NeRF2NeRF. Half prevision with no LPIPS')]),
    _method('K-Planes', 'nerfology/methods/kplanes.html', 'kplanes-nerfstudio', [('kplanes', 'K-Planes model tuned to static blender scenes'), ('kplanes-dynamic', 'K-Planes model tuned to dynamic DNeRF scenes')], colon=False),
    _method('LERF', 'nerfology/methods/lerf.html', 'git+https://github.com/kerrj/lerf', [('lerf-big', 'LERF with OpenCLIP ViT-L/14'), ('lerf', 'LERF with OpenCLIP ViT-B/16, used in paper'), ('lerf-lite', 'LERF with smaller network and less LERF samples')]),
    _method('LiveScene', 'nerfology/methods/livescene.html', 'git+https://github.com/Tavish9/livescene', [('livescene', 'LiveScene with OpenCLIP ViT-B/16, used in paper')]),
    _method('Feature-Splatting', 'nerfology/methods/feature_splatting.html', 'git+https://github.com/vuer-ai/feature-splatting', [('feature-splatting', 'Feature Splatting with MaskCLIP ViT-L/14@336px, DINOv2 ViT-S/14, and MobileSAMv2')], enable='Feature Splatting'),
    ExternalMethod('[bold yellow]Tetra-NeRF[/bold yellow]\nFor more information visit: https://docs.nerf.studio/nerfology/methods/tetranerf.html\n\nTo enable Tetra-NeRF, you must install it first. Please follow the instructions here:\n  https://github.com/jkulhanek/tetra-nerf/blob/master/README.md#installation', [('tetra-nerf-original', 'Tetra-NeRF. Official implementation from the paper'), ('tetra-nerf', 'Tetra-NeRF. Different sampler - faster and better')]),
    _method('NeRFPlayer', 'nerfology/methods/nerfplayer.html', None, [('nerfplayer-nerfacto', 'NeRFPlayer with nerfacto backbone'), ('nerfplayer-ngp', 'NeRFPlayer with instang-ngp-bounded backbone')], installation='by running:\n  [grey]pip install git+https://github.com/lsongx/nerfplayer-nerfstudio[/grey]'),
    _method('Volinga', 'extensions/unreal_engine.html', 'git+https://github.com/Volinga/volinga-model', [('volinga', 'Real-time rendering model from Volinga. Directly exportable to NVOL format at https://volinga.ai/')]),
    _method('BioNeRF', 'nerfology/methods/bionerf.html', 'git+https://github.com/Leandropassosjr/ns_bionerf', [('BioNeRF', 'BioNeRF. Nerfstudio implementation')]),
    _method('Instruct-GS2GS', 'nerfology/methods/igs2gs.html', 'git+https://github.com/cvachha/instruct-gs2gs', [('igs2gs', 'Instruct-GS2GS. Full model, used in paper')]),
    _method('PyNeRF', 'nerfology/methods/pynerf.html', 'git+https://github.com/hturki/pynerf', [('pynerf', 'PyNeRF with proposal network. The default parameters are suited for outdoor scenes.'), ('pynerf-synthetic', 'PyNeRF with proposal network. The default parameters are suited for synthetic scenes.'), ('pynerf-occupancy-grid', 'PyNeRF with occupancy grid. The default parameters are suited for synthetic scenes.')], colon=False),
    _method('Seathru-NeRF', 'nerfology/methods/seathru_nerf.html', 'git+https://github.com/AkerBP/seathru_nerf', [('seathru-nerf', 'SeaThru-NeRF for underwater scenes.'), ('seathru-nerf-lite', 'SeaThru-NeRF for underwater scenes (smaller networks and batches).')], colon=False),
    _method('Zip-NeRF', 'nerfology/methods/zipnerf.html', 'pip install git+https://github.com/SuLvXiangXin/zipnerf-pytorch', [('zipnerf', "A pytorch implementation of 'Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields'")], colon=False, installation='by running:\n  [grey]pip install git+https://github.com/SuLvXiangXin/zipnerf-pytorch#subdirectory=extensions/cuda\n  and pip install git+https://github.com/SuLvXiangXin/zipnerf-pytorch[/grey]'),
    _method('SIGNeRF', 'nerfology/methods/signerf.html', 'git+https://github.com/cgtuebingen/SIGNeRF', [('signerf', 'SIGNeRF method (high quality) used in paper'), ('signerf_nerfacto', 'SIGNeRF method combined with Nerfacto (faster training less quality)')], installation='by running:\n  [grey]pip install git+https://github.com/cgtuebingen/SIGNeRF[/grey] and install Stable Diffusion Web UI see [grey]https://github.com/cgtuebingen/SIGNeRF?tab=readme-ov-file#installation[/grey]'),
    _method('NeRF-SH', 'nerfology/methods/nerf2gs2nerf.html', 'git+https://github.com/grasp-lyrl/NeRFtoGSandBack.git#subdirectory=nerfsh', [('nerfsh', 'NeRF-SH, used in paper')]),
    _method('NeRFGS', 'nerfology/methods/nerf2gs2nerf.html', 'git+https://github.com/grasp-lyrl/NeRFtoGSandBack.git#subdirectory=nerfgs', [('nerfgs', 'NeRFGS, used in paper')]),
    _method('Splatfacto-W', 'nerfology/methods/splatw.html', 'git+https://github.com/KevinXu02/splatfacto-w', [('splatfacto-w', 'Splatfacto in the wild')], installation='by running:\n  [grey]pip install git+https://github.com/KevinXu02/splatfacto-w"[/grey]'),
]


@dataclass
class ExternalMethodDummyTrainerConfig:
    method_name: tyro.conf.Suppress[str]
    method: tyro.conf.Suppress[ExternalMethod]

    def __post_init__(self):
        if inspect.stack()[2].function == 'get_external_methods':
            return
        CONSOLE.print(self.method.instructions)
        if self.method.pip_package and Confirm.ask('\nWould you like to run the install it now?', default=False, console=CONSOLE):
            command = '{} -m pip install {}'.format(sys.executable, self.method.pip_package)
            CONSOLE.print(f'Running: [cyan]{command}[/cyan]')
            if subprocess.run(command, shell=True, check=False).returncode:
                CONSOLE.print('[bold red]Error installing method.[/bold red]')
                sys.exit(1)
        sys.exit(0)


def get_external_methods() -> Tuple[Dict[str, ExternalMethodDummyTrainerConfig], Dict[str, str]]:
    configs, descriptions = {}, {}
    for method in external_methods:
        for name, description in method.configurations:
            configs[name] = ExternalMethodDummyTrainerConfig(name, method)
            descriptions[name] = f"[External, run 'ns-train {name}' to install] {description}"
    return configs, descriptions
