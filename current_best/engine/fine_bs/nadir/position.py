"""Ported unchanged from Ideaforge overnight-2026-10-27/work/runtime/position.py (tests: tests/test_position.py).

Revised PS geometry: OpenCV camera -> FRD body -> NED world.

Pixel inputs use OpenCV integer-centre coordinates. GPS is approximated by camera
centre because the organiser supplies no antenna lever arm. Plane height is a
geometric input and is deliberately distinct from scoring altitude above takeoff.
"""
import numpy as np
import cv2
from pyproj import Geod

CAMERA_TO_BODY = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
GEOD = Geod(ellps='WGS84')

def body_to_ned(yaw, pitch, roll):
    y,p,r=np.deg2rad([yaw,pitch,roll]);cy,sy=np.cos(y),np.sin(y);cp,sp=np.cos(p),np.sin(p);cr,sr=np.cos(r),np.sin(r)
    rz=np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
    ry=np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    rx=np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
    return rz@ry@rx

def camera_to_ned(yaw,pitch,roll):
    return body_to_ned(yaw,pitch,roll)@CAMERA_TO_BODY

def ray_ned(pixel,K,dist,yaw,pitch,roll):
    K=np.asarray(K,float)
    if K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:
        raise ValueError('Invalid camera intrinsics')
    p=cv2.undistortPoints(np.array(pixel,float).reshape(1,1,2),K,None if dist is None else np.asarray(dist,float)).reshape(2)
    ray=camera_to_ned(yaw,pitch,roll)@np.r_[p,1.]
    return ray/np.linalg.norm(ray)

def camera_xy_from_ground(ground_ne,pixel,K,dist,yaw,pitch,roll,height_agl):
    if not np.isfinite(height_agl) or height_agl<=0: raise ValueError('height_agl must be positive')
    r=ray_ned(pixel,K,dist,yaw,pitch,roll)
    if r[2]<0.05: raise ValueError('Ray behind plane or too near horizon')
    return np.asarray(ground_ne,float)-height_agl*r[:2]/r[2]

def resized_K(K,old_wh,new_wh,crop_xy=(0,0)):
    """OpenCV centre convention: u_new=(u_old-crop+0.5)*scale-0.5."""
    out=np.asarray(K,float).copy();sx,sy=np.asarray(new_wh)/np.asarray(old_wh)
    out[0,:]*=sx;out[1,:]*=sy
    out[0,2]=(K[0,2]-crop_xy[0]+.5)*sx-.5
    out[1,2]=(K[1,2]-crop_xy[1]+.5)*sy-.5
    return out

def planar_position(object_points,image_points,K,dist=None,expected_camera_to_world=None):
    """Return independently checked IPPE planar pose candidates, sorted by reprojection.

    Object points must lie on z=0 in a local Cartesian frame. Both planar
    ambiguities are retained; optional attitude is an explicit ranking prior.
    """
    obj=np.asarray(object_points,float);img=np.asarray(image_points,float)
    if obj.ndim!=2 or obj.shape[1]!=3 or len(obj)<4 or len(img)!=len(obj): raise ValueError('At least four paired points required')
    if np.ptp(obj[:,2])>1e-6 or abs(obj[0,2])>1e-6: raise ValueError('IPPE expects z=0 plane')
    dist=None if dist is None else np.asarray(dist,float)  # cv2 wants an ndarray; the query records carry a JSON list
    ok,rvecs,tvecs,_=cv2.solvePnPGeneric(obj,img,np.asarray(K,float),dist,flags=cv2.SOLVEPNP_IPPE)
    result=[]
    if not ok: return result
    for rv,tv in zip(rvecs,tvecs):
        R,_=cv2.Rodrigues(rv);t=tv.ravel();depth=(obj@R.T+t)[:,2]
        if np.min(depth)<=0: continue
        projected,_=cv2.projectPoints(obj,rv,tv,K,dist)
        err=float(np.sqrt(np.mean(np.sum((projected.reshape(-1,2)-img)**2,axis=1))))
        C=-R.T@t
        attitude=0.
        if expected_camera_to_world is not None:
            delta=np.asarray(expected_camera_to_world).T@R.T
            attitude=float(np.arccos(np.clip((np.trace(delta)-1)/2,-1,1)))
        result.append({'camera_position':C,'camera_to_world':R.T,'reprojection_px':err,'attitude_error_rad':attitude})
    return sorted(result,key=lambda x:(x['reprojection_px'],x['attitude_error_rad']))

def sigma_m(height_takeoff,focal_native_px):
    h,f=np.broadcast_arrays(np.asarray(height_takeoff,float),np.asarray(focal_native_px,float))
    if not np.isfinite(h).all() or not np.isfinite(f).all() or np.any(f<=0): raise ValueError('Official scoring needs finite native altitude/focal length')
    return np.sqrt(64+(3*np.maximum(h,100)/f)**2)

def points(error_m,sigma):
    e,s=np.broadcast_arrays(np.asarray(error_m,float),np.asarray(sigma,float))
    if np.any(s<=0) or not np.isfinite(s).all(): raise ValueError('Invalid sigma')
    return np.where(~np.isfinite(e),0,np.where(e<=s,10,np.where(e<=2*s,6,np.where(e<=4*s,3,np.where(e<=8*s,0,-20)))))

def geodesic_m(lat1,lon1,lat2,lon2):
    return GEOD.inv(lon1,lat1,lon2,lat2)[2]
