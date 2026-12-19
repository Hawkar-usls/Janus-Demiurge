import math
import unittest
from janus_model.extensions.arcus_parabolic_memory import (
    SHAPES, kernel_value, mean_age, horizon_for_equal_mean_age,
    design_identifiability_audit,
)

class F037KernelTests(unittest.TestCase):
    def integrate(self, shape, horizon, moment=0):
        n=20000
        step=horizon/n
        total=0.0
        for i in range(n+1):
            age=i*step
            weight=1 if i in (0,n) else (4 if i%2 else 2)
            total += weight*(age**moment)*kernel_value(shape,age,horizon)
        return total*step/3

    def test_unit_mass_for_all_shapes(self):
        for shape in SHAPES:
            with self.subTest(shape=shape):
                self.assertAlmostEqual(self.integrate(shape,2.75),1.0,places=9)

    def test_analytic_first_moment(self):
        expected={"rectangular":0.5,"triangular":1/3,"parabolic":3/8}
        for shape in SHAPES:
            with self.subTest(shape=shape):
                self.assertAlmostEqual(self.integrate(shape,1.0,moment=1),expected[shape],places=9)
                self.assertAlmostEqual(mean_age(shape,1.0),expected[shape],places=12)

    def test_equal_mean_age_supports(self):
        mu=2.0
        horizons={s:horizon_for_equal_mean_age(s,mu) for s in SHAPES}
        self.assertAlmostEqual(horizons["rectangular"],4.0)
        self.assertAlmostEqual(horizons["triangular"],6.0)
        self.assertAlmostEqual(horizons["parabolic"],16/3)
        for shape,t in horizons.items():
            self.assertAlmostEqual(mean_age(shape,t),mu,places=12)
        self.assertAlmostEqual(horizons["triangular"]/horizons["parabolic"],9/8)

    def test_support_and_invalid_inputs(self):
        self.assertEqual(kernel_value("parabolic",-0.1,1),0.0)
        self.assertEqual(kernel_value("parabolic",1.1,1),0.0)
        with self.assertRaises(ValueError): kernel_value("parabolic",0,float("nan"))
        with self.assertRaises(ValueError): kernel_value("unknown",0,1)

    def test_equal_mass_and_equal_length_are_not_independent(self):
        audit=design_identifiability_audit()
        self.assertFalse(audit["constraints_independent"])
        self.assertEqual(audit["status"],"HOLD_DESIGN_NON_IDENTIFIABLE")

if __name__=="__main__":
    unittest.main()
