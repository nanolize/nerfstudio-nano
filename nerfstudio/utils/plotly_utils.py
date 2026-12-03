from typing import Any, List, Optional, Union
import numpy as np
import plotly.graph_objects as go
from plotly import express as ex
import torch
import torch.nn.functional as F
from torch import Tensor
from jaxtyping import Float
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.cameras.rays import Frustums, RayBundle
from nerfstudio.utils.math import Gaussians


def color_str(color):
    values = (np.array(color)*255).astype(int)
    return 'rgb(' + ', '.join(str(value) for value in values) + ')'


def _xyz(points):
    return dict(zip(('x','y','z'),(points[...,i].flatten() for i in range(3))))


def get_line_segments_from_lines(lines: Float[Tensor,'num_rays 2 3'], color: str=color_str((1,0,0)), marker_color: str=color_str((1,0,0)), colors: Optional[List[str]]=None, draw_marker: bool=True, draw_line: bool=True, marker_size: float=4, line_width: float=10) -> List[Any]:
    traces = []
    for index,segment in enumerate(lines):
        line_color = color if draw_line else 'rgba(0, 0, 0, 0)'
        point_color = marker_color
        if colors is not None:
            line_color = point_color = colors[index]
        marker = dict(size=marker_size,color=point_color,colorscale='Viridis') if draw_marker else dict(color='rgba(0, 0, 0, 0)')
        traces.append(go.Scatter3d(**_xyz(segment),showlegend=False,marker=marker,line=dict(color=line_color,width=line_width)))
    return traces


def vis_dataset(camera_origins: Float[Tensor,'num_cameras 3'], ray_bundle: RayBundle) -> go.FigureWidget:
    assert len(ray_bundle)<500, "Let's not break plotly by plotting too many rays!"
    origins = go.Scatter3d(**_xyz(camera_origins),mode='markers',name='camera origins',marker=dict(color='rgba(0, 0, 0, 1)',size=8))
    lines = torch.stack((ray_bundle.origins,ray_bundle.origins+2*ray_bundle.directions),1)
    layout = go.Layout(autosize=False,width=1000,height=1000,margin=dict(l=50,r=50,b=100,t=100,pad=4),scene=dict(aspectmode='data',camera=dict(up=dict(x=0,y=0,z=1),center=dict(x=0,y=0,z=0),eye=dict(x=1.25,y=1.25,z=1.25))))
    return go.Figure(data=[origins]+get_line_segments_from_lines(lines),layout=layout)


def get_random_color(colormap: Optional[List[str]]=None, idx: Optional[int]=None) -> str:
    palette = ex.colors.qualitative.Plotly if colormap is None else colormap
    return palette[np.random.randint(len(palette)) if idx is None else idx % len(palette)]


def _sphere_points(resolution):
    longitude,latitude = torch.meshgrid(torch.linspace(0,2*torch.pi,resolution),torch.linspace(-torch.pi/2,torch.pi/2,resolution),indexing='ij')
    return torch.stack((latitude.cos()*longitude.sin(),latitude.cos()*longitude.cos(),latitude.sin()),-1)


def get_sphere(radius: float, center: Optional[Float[Tensor,'3']]=None, color: str='black', opacity: float=1., resolution: int=32) -> go.Mesh3d:
    points = _sphere_points(resolution)*radius
    if center is not None:
        points += center
    return go.Mesh3d(**_xyz(points),alphahull=0,opacity=opacity,color=color)


def get_cube(side_length: Union[float,torch.Tensor], center: Optional[Float[Tensor,'3']]=None, color: str='black', opacity: float=1.) -> go.Mesh3d:
    if isinstance(side_length,float):
        extent = np.full(3,side_length/2)
    else:
        assert isinstance(side_length,torch.Tensor)
        extent = np.array([side_length[i].item()/2 for i in range(3)])
    corners = np.array([(x,y,z) for z in (-1.,1.) for x,y in ((-1.,-1.),(-1.,1.),(1.,1.),(1.,-1.))])*extent
    if center is not None:
        corners += np.array([center[i] for i in range(3)])
    return go.Mesh3d(**_xyz(corners),alphahull=0,opacity=opacity,color=color)


def get_gaussian_ellipsiod(mean: Float[Tensor,'3'], cov: Float[Tensor,'3 3'], n_std: int=2, color='lightblue', opacity: float=.5, resolution: int=20, name: str='ellipse') -> go.Mesh3d:
    values,vectors = torch.linalg.eigh(cov)
    order = values[cov.sum(0).argsort()].argsort()
    points = (_sphere_points(resolution)*values[order].sqrt()*n_std) @ vectors[:,order].T + mean
    return go.Mesh3d(**_xyz(points),alphahull=0,opacity=opacity,color=color,name=name)


def get_gaussian_ellipsoids_list(gaussians: Gaussians, opacity: float=.5, color: str='random', resolution: int=20) -> List[Union[go.Mesh3d,go.Scatter3d]]:
    output = [go.Scatter3d(**_xyz(gaussians.mean),mode='markers',marker=dict(size=2,color='black'),name='Means')]
    for mean,cov in zip(gaussians.mean,gaussians.cov):
        output.append(get_gaussian_ellipsiod(mean,cov,opacity=opacity,color=get_random_color() if color=='random' else color,resolution=resolution))
    return output


def get_frustum_mesh(frustum: Frustums, opacity: float=.3, color: str='#DC203C', resolution: int=20) -> go.Mesh3d:
    if frustum.ndim>1:
        raise ValueError('Frustum must be a single Frustum object.')
    theta = torch.linspace(0,2*torch.pi,resolution)
    radial = (frustum.pixel_area/torch.pi).sqrt()
    rings = []
    for distance in (frustum.starts,frustum.ends):
        rings.append(torch.stack((torch.ones(resolution)*distance,theta.sin()*radial*distance,theta.cos()*radial*distance),-1))
    forward = frustum.directions
    up = F.normalize(torch.linalg.cross(forward,torch.tensor([0.,0,1])),dim=-1)
    right = F.normalize(torch.linalg.cross(forward,up),dim=-1)
    rotation = torch.stack((forward,up,right),1)
    points = torch.cat(rings) @ rotation.T + frustum.origins
    return go.Mesh3d(**_xyz(points),opacity=opacity,alphahull=0,color=color,flatshading=True,name='Frustums')


def get_frustums_mesh_list(frustums: Frustums, opacity: float=1., color: str='random', resolution: int=20) -> List[go.Mesh3d]:
    flat = frustums.flatten()
    return [get_frustum_mesh(flat[i],opacity,get_random_color(idx=i) if color=='random' else color,resolution) for i in range(flat.size)]


def get_frustum_points(frustum: Frustums, opacity: float=1., color: str='forestgreen', size: float=5) -> go.Scatter3d:
    return go.Scatter3d(**_xyz(frustum.flatten().get_positions()),mode='markers',marker=dict(size=size,color=color,opacity=opacity),name='Frustums -> Positions')


def _ray_lines(bundle,length):
    origins,directions = bundle.origins.view(-1,3),bundle.directions.view(-1,3)
    return torch.stack((origins,origins+length*directions),1).reshape(-1,3).to(dtype=torch.float32,device='cpu')


def get_ray_bundle_lines(ray_bundle: RayBundle, length: float=1., color: str='#DC203C', width: float=1) -> go.Scatter3d:
    return go.Scatter3d(**_xyz(_ray_lines(ray_bundle,length)),mode='lines',name='Ray Bundle',line=dict(color=color,width=width))


def vis_camera_rays(cameras: Cameras) -> go.Figure:
    grid = cameras.get_image_coords()
    grid[...,0] /= cameras.image_height[0]
    grid[...,1] /= cameras.image_width[0]
    colors = torch.cat((grid,torch.ones((*grid.shape[:-1],1))),-1).reshape(-1,3).repeat_interleave(2,0)
    lines = _ray_lines(cameras.generate_rays(camera_indices=0),1)[:,[0,2,1]]
    figure = go.Figure(data=go.Scatter3d(**_xyz(lines),marker=dict(size=4,color=colors),line=dict(color='lightblue',width=1)))
    axes = {axis+'axis':dict(title=title,showspikes=False) for axis,title in zip('xyz','xzy')}
    figure.update_layout(scene=axes,margin=dict(r=0,b=10,l=0,t=10),hovermode=False)
    return figure


def get_camera_frustums(cameras: Cameras):
    for index in range(cameras.size):
        print(cameras.to_json(camera_idx=index))
    raise NotImplementedError
