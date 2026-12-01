"""Extension of existing image-warp controls, using frozen CUDA localization."""
import importlib.util
import numpy as np
import cv2
from .common import ROOT,track_segments,compute_spacetime
from .protocol import *
from analysis.mse_pregnancy_association.code.measurement.geometry import layout

def geometry_texture(seed):
    # Load the existing controls as its own package, without rewriting it.
    import sys
    parent=ROOT/'01_feature_extraction'
    if str(parent) not in sys.path:sys.path.append(str(parent))
    from wave_features.uterine_wave.controls import synthetic_geometry,synthetic_texture
    shapes=synthetic_geometry();return shapes,layout(shapes),synthetic_texture(seed)

def specifications():
    out=[]
    for seed in CALIBRATION_TEXTURES:
        for duration in DURATIONS:
            for kind in ('rigid_motion_perfect','rigid_motion_0p25px'):
                out.append(dict(bank='calibration',texture=seed,duration=duration,kind=kind,frequency=2.,amplitude=0.,direction='none',coupling='none'))
    for seed in VALIDATION_TEXTURES:
        for duration in DURATIONS:
            for kind in NEGATIVES:
                out.append(dict(bank='validation',texture=seed,duration=duration,kind=kind,frequency=2.,amplitude=0.,direction='none',coupling='none'))
            for frequency in FREQUENCIES_CPM:
                for amplitude in STRAINS:
                    out.append(dict(bank='validation',texture=seed,duration=duration,kind='non_propagating_sync',frequency=frequency,amplitude=amplitude,direction='none',coupling='in_phase'))
            for direction in ('C2F','F2C'):
                for coupling in ('in_phase','anti_phase','independent'):
                    out.append(dict(bank='validation',texture=seed,duration=duration,kind='travelling_wave',frequency=1.5,amplitude=.02,direction=direction,coupling=coupling))
    return out

def material_displacement(x,y,time,spec):
    """Continuous piecewise radial stretch around the original centerline."""
    s=(x-65)/290;center=170+9*np.sin(s*np.pi)
    if spec['kind'] not in ('non_propagating_sync','travelling_wave'):return np.zeros_like(x,float)
    sign=1 if spec['direction']=='C2F' else -1
    space=sign*2*np.pi*s if spec['kind']=='travelling_wave' else np.zeros_like(x)
    omega=2*np.pi*spec['frequency']/60
    anterior=np.sin(omega*time-space)-np.sin(-space)
    if spec['coupling']=='anti_phase':posterior=-anterior
    elif spec['coupling']=='independent':posterior=np.sin(2*np.pi*2.3*time/60-space+.7)-np.sin(-space+.7)
    else:posterior=anterior
    wave=np.where(y<center,anterior,posterior)
    return spec['amplitude']*wave*(y-center)

def image_sequence(spec):
    shapes,grid,texture=geometry_texture(spec['texture'])
    points=np.vstack((grid['A_points'],grid['B_points'])).astype(np.float32)
    t=np.arange(round(spec['duration']/SYNTHETIC_DT_S)+1)*SYNTHETIC_DT_S
    yy,xx=np.indices(texture.shape,dtype=np.float32);frames=[];positions=[];corrected=[];poses=[]
    center=np.array([210.,170.]);rigid=spec['kind'].startswith('rigid_motion')
    for time in t:
        angle=np.deg2rad(2*np.sin(2*np.pi*time/30)) if rigid else 0.
        c,s=np.cos(angle),np.sin(angle);rot=np.array([[c,-s],[s,c]])
        shift=np.array([3*np.sin(2*np.pi*time/30),3*(np.cos(2*np.pi*time/30)-1)]) if rigid else np.zeros(2)
        affine=np.eye(3);affine[:2,:2]=rot;affine[:2,2]=center+shift-rot@center
        inverse=np.linalg.inv(affine)
        # Invert the global rigid transform before inverting the local radial field.
        refx=inverse[0,0]*xx+inverse[0,1]*yy+inverse[0,2]
        refy=inverse[1,0]*xx+inverse[1,1]*yy+inverse[1,2]
        localcenter=170+9*np.sin((refx-65)/290*np.pi)
        # Stretch is constant on each side of the centerline; evaluate it at y=center +/-1.
        stretch=material_displacement(refx,np.where(refy<localcenter,localcenter-1,localcenter+1),time,spec)
        stretch=np.where(refy<localcenter,-stretch,stretch)
        sourcey=localcenter+(refy-localcenter)/(1+stretch)
        image=cv2.remap(texture,refx.astype(np.float32),sourcey.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        if spec['kind'] in ('brightness_global','brightness_focal'):
            envelope=1. if spec['kind']=='brightness_global' else np.exp(-((xx-210)**2+(yy-170)**2)/(2*55**2))
            image=np.clip(np.rint(image.astype(float)*(1+.1*np.sin(2*np.pi*2*time/60)*envelope)),0,255).astype(np.uint8)
        local=points.astype(float).copy();local[:,1]+=material_displacement(local[:,0],local[:,1],time,spec)
        imagepoints=local@rot.T+affine[:2,2]
        estimated=inverse.copy()
        if spec['kind']=='rigid_motion_0p25px':estimated[0,2]+=.25*np.sin(2*np.pi*time/30)
        frames.append(image);positions.append(imagepoints);poses.append(estimated)
        corrected.append(imagepoints@estimated[:2,:2].T+estimated[:2,2])
    truth=dict(corrected=np.asarray(corrected),positions=np.asarray(positions),time_s=t,
               target_valid=np.ones((len(t),len(points)),bool),step_valid=np.ones((len(t),len(points)),bool),
               segment_id=np.zeros((len(t),len(points)),int),pose_epoch=np.zeros(len(t),int))
    truth['step_valid'][0]=False
    return frames,t,np.asarray(poses),grid,points,truth

def run_control(spec):
    frames,t,poses,grid,points,truth=image_sequence(spec)
    measured=track_segments(frames,points,t,poses)  # Frozen CUDA LK; no CPU path.
    return measured,compute_spacetime(measured,grid,interval_s=2.),grid,truth,compute_spacetime(truth,grid,interval_s=2.)
