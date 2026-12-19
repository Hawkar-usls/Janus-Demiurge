import unittest
from janus_model.extensions.arcus_parabolic_memory import (
 SHAPES,kernel_value,mean_age,horizon_for_equal_mean_age,
 design_identifiability_audit,peak_normalized_profile_value,
)
class F037KernelTests(unittest.TestCase):
 def integrate(self,fn,shape,horizon,moment=0):
  n=20000; step=horizon/n; total=0.0
  for i in range(n+1):
   age=i*step; weight=1 if i in (0,n) else (4 if i%2 else 2)
   total+=weight*(age**moment)*fn(shape,age,horizon)
  return total*step/3
 def test_unit_mass_for_all_shapes(self):
  for shape in SHAPES:
   with self.subTest(shape=shape):self.assertAlmostEqual(self.integrate(kernel_value,shape,2.75),1.0,places=9)
 def test_analytic_first_moment(self):
  expected={"rectangular":0.5,"triangular":1/3,"parabolic":3/8}
  for shape in SHAPES:
   with self.subTest(shape=shape):
    self.assertAlmostEqual(self.integrate(kernel_value,shape,1.0,moment=1),expected[shape],places=9)
    self.assertAlmostEqual(mean_age(shape,1.0),expected[shape],places=12)
 def test_equal_mean_age_supports(self):
  mu=2.0; horizons={s:horizon_for_equal_mean_age(s,mu) for s in SHAPES}
  self.assertAlmostEqual(horizons["rectangular"],4.0); self.assertAlmostEqual(horizons["triangular"],6.0)
  self.assertAlmostEqual(horizons["parabolic"],16/3)
  for shape,t in horizons.items():self.assertAlmostEqual(mean_age(shape,t),mu,places=12)
  self.assertAlmostEqual(horizons["triangular"]/horizons["parabolic"],9/8)
 def test_equal_length_equal_peak_profiles(self):
  expected={"rectangular":1.0,"triangular":0.5,"parabolic":2/3}
  for shape in SHAPES:
   with self.subTest(shape=shape):
    self.assertAlmostEqual(peak_normalized_profile_value(shape,0,2.0),1.0)
    self.assertAlmostEqual(self.integrate(peak_normalized_profile_value,shape,1.0),expected[shape],places=9)
    self.assertEqual(peak_normalized_profile_value(shape,1.1,1.0),0.0)
 def test_support_and_invalid_inputs(self):
  self.assertEqual(kernel_value("parabolic",-0.1,1),0.0); self.assertEqual(kernel_value("parabolic",1.1,1),0.0)
  with self.assertRaises(ValueError):kernel_value("parabolic",0,float("nan"))
  with self.assertRaises(ValueError):kernel_value("unknown",0,1)
  with self.assertRaises(ValueError):peak_normalized_profile_value("unknown",0,1)
 def test_design_is_identifiable(self):
  audit=design_identifiability_audit()
  self.assertTrue(audit["constraints_independent"])
  self.assertEqual(audit["status"],"DESIGN_IDENTIFIABLE_PREREGISTERED")
if __name__=="__main__":unittest.main()
