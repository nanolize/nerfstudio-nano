from typing import TYPE_CHECKING
import tyro
from nerfstudio.data.dataparsers.arkitscenes_dataparser import ARKitScenesDataParserConfig
from nerfstudio.data.dataparsers.base_dataparser import DataParserConfig
from nerfstudio.data.dataparsers.blender_dataparser import BlenderDataParserConfig
from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParserConfig
from nerfstudio.data.dataparsers.dnerf_dataparser import DNeRFDataParserConfig
from nerfstudio.data.dataparsers.dycheck_dataparser import DycheckDataParserConfig
from nerfstudio.data.dataparsers.instant_ngp_dataparser import InstantNGPDataParserConfig
from nerfstudio.data.dataparsers.minimal_dataparser import MinimalDataParserConfig
from nerfstudio.data.dataparsers.nerfosr_dataparser import NeRFOSRDataParserConfig
from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig
from nerfstudio.data.dataparsers.nuscenes_dataparser import NuScenesDataParserConfig
from nerfstudio.data.dataparsers.phototourism_dataparser import PhototourismDataParserConfig
from nerfstudio.data.dataparsers.scannet_dataparser import ScanNetDataParserConfig
from nerfstudio.data.dataparsers.scannetpp_dataparser import ScanNetppDataParserConfig
from nerfstudio.data.dataparsers.sdfstudio_dataparser import SDFStudioDataParserConfig
from nerfstudio.data.dataparsers.sitcoms3d_dataparser import Sitcoms3DDataParserConfig
from nerfstudio.plugins.registry_dataparser import discover_dataparsers

_parser_types = [('nerfstudio-data', NerfstudioDataParserConfig), ('minimal-parser', MinimalDataParserConfig), ('arkit-data', ARKitScenesDataParserConfig), ('blender-data', BlenderDataParserConfig), ('instant-ngp-data', InstantNGPDataParserConfig), ('nuscenes-data', NuScenesDataParserConfig), ('dnerf-data', DNeRFDataParserConfig), ('phototourism-data', PhototourismDataParserConfig), ('dycheck-data', DycheckDataParserConfig), ('scannet-data', ScanNetDataParserConfig), ('sdfstudio-data', SDFStudioDataParserConfig), ('nerfosr-data', NeRFOSRDataParserConfig), ('sitcoms3d-data', Sitcoms3DDataParserConfig), ('scannetpp-data', ScanNetppDataParserConfig), ('colmap', ColmapDataParserConfig)]
dataparsers = {name: cls() for name, cls in _parser_types}
external_dataparsers, _ = discover_dataparsers()
all_dataparsers = dict(dataparsers, **external_dataparsers)
DataParserUnion = DataParserConfig if TYPE_CHECKING else tyro.extras.subcommand_type_from_defaults(all_dataparsers, prefix_names=False)
AnnotatedDataParserUnion = tyro.conf.OmitSubcommandPrefixes[DataParserUnion]
