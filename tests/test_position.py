import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import cv2
from nadir.position import *

class PositionTests(unittest.TestCase):
 def setUp(self): self.K=np.array([[155.,0,158.],[0,157.,129.],[0,0,1.]])
 def test_mount_axes(self):
  np.testing.assert_array_equal(CAMERA_TO_BODY[:,0],[0,-1,0]);np.testing.assert_array_equal(CAMERA_TO_BODY[:,1],[1,0,0]);self.assertAlmostEqual(np.linalg.det(CAMERA_TO_BODY),1)
 def test_yaw_known_basis(self):
  for y,right,down in [(0,[0,-1,0],[1,0,0]),(90,[1,0,0],[0,1,0]),(180,[0,1,0],[-1,0,0]),(270,[-1,0,0],[0,-1,0])]:
   R=camera_to_ned(y,0,0);np.testing.assert_allclose(R[:,0],right,atol=1e-12);np.testing.assert_allclose(R[:,1],down,atol=1e-12)
 def test_rotation_order(self):
  # Independent SciPy implementation of intrinsic aerospace ZYX.
  from scipy.spatial.transform import Rotation
  R=Rotation.from_euler('ZYX',[27,-18,11],degrees=True).as_matrix()
  np.testing.assert_allclose(body_to_ned(27,-18,11),R,atol=1e-12)
 def test_known_pitch_offset(self):
  for p in [-20,10,30]:
   got=camera_xy_from_ground([0,0],[158,129],self.K,None,0,p,0,1000)
   np.testing.assert_allclose(got,[-1000*np.tan(np.deg2rad(p)),0],atol=1e-9)
 def test_forward_projection_distorted(self):
  dist=np.array([-.12,.04,.001,-.002,0.])
  C=np.array([200.,500.,-1000.]);world=np.array([[40.,200.,0.],[500,400,0],[100,600,0],[400,800,0]])
  for y,p,r in [(0,0,0),(90,15,-10),(225,-20,25)]:
   R=camera_to_ned(y,p,r).T;rv,_=cv2.Rodrigues(R);t=-R@C
   uv,_=cv2.projectPoints(world,rv,t,self.K,dist)
   for ground,pixel in zip(world,uv.reshape(-1,2)):
    np.testing.assert_allclose(camera_xy_from_ground(ground[:2],pixel,self.K,dist,y,p,r,1000),C[:2],atol=1e-3)
 def test_resize_projection(self):
  uv=np.array([217.,180.]);K2=resized_K(self.K,(320,256),(640,512))
  np.testing.assert_allclose(ray_ned(uv,self.K,None,20,10,5),ray_ned((uv+.5)*2-.5,K2,None,20,10,5),atol=1e-12)
 def test_invalid_horizon_height(self):
  for h in [0,-1,np.nan]:
   with self.assertRaises(ValueError): camera_xy_from_ground([0,0],[158,129],self.K,None,0,0,0,h)
  with self.assertRaises(ValueError): camera_xy_from_ground([0,0],[158,129],self.K,None,0,90,0,1000)
 def test_planar_pose(self):
  C=np.array([50.,80.,-500.]);Rcw=camera_to_ned(37,20,-13);R=Rcw.T;rv,_=cv2.Rodrigues(R);tv=-R@C
  obj=np.array([[x,y,0.] for x in [-100,0,100] for y in [-100,0,100]])
  uv,_=cv2.projectPoints(obj,rv,tv,self.K,None)
  res=planar_position(obj,uv.reshape(-1,2),self.K,expected_camera_to_world=Rcw)
  self.assertTrue(res);np.testing.assert_allclose(res[0]['camera_position'],C,atol=1e-6)
 def test_planar_pose_distortion_as_list(self):
  C=np.array([50.,80.,-500.]);Rcw=camera_to_ned(37,20,-13);R=Rcw.T;rv,_=cv2.Rodrigues(R);tv=-R@C
  obj=np.array([[x,y,0.] for x in [-100,0,100] for y in [-100,0,100]]);d=[-0.12,0.03,0.0,0.0,0.0]
  uv,_=cv2.projectPoints(obj,rv,tv,self.K,np.array(d))
  res=planar_position(obj,uv.reshape(-1,2),self.K,d,Rcw)
  self.assertTrue(res);np.testing.assert_allclose(res[0]['camera_position'],C,atol=0.5)  # IPPE solves undistorted: ~1 cm off
 def test_scoring_boundaries(self):
  np.testing.assert_array_equal(points([8,16,32,64,64.00001,np.nan],8),[10,6,3,0,-20,0])
 def test_native_intrinsics_and_altitude(self):
  self.assertEqual(sigma_m(50,1000),sigma_m(100,1000));self.assertGreater(sigma_m(1000,155),sigma_m(1000,310))
  for f in [0,np.nan,-1]:
   with self.assertRaises(ValueError): sigma_m(1000,f)
 def test_wgs84_known_distance(self): self.assertAlmostEqual(geodesic_m(0,0,0,1),111319.490793,places=5)

if __name__=='__main__':unittest.main()
