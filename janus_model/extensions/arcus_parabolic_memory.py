"""ARCUS F-037 finite-memory kernels; research-only, no model/checkpoint/optimizer/CHAMPION authority."""
from __future__ import annotations
import math
SHAPES=("rectangular","triangular","parabolic")
def _positive_finite(value,name):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0: raise ValueError(name)
    return float(value)
def _args(age,horizon):
    t=_positive_finite(horizon,"HORIZON")
    if isinstance(age,bool) or not isinstance(age,(int,float)) or not math.isfinite(age): raise ValueError("AGE")
    return float(age),t
def kernel_value(shape:str,age:float,horizon:float)->float:
    """Unit-mass kernel; zero outside [0,T]."""
    a,t=_args(age,horizon)
    if a<0 or a>t:return 0.0
    x=a/t
    if shape=="rectangular":return 1.0/t
    if shape=="triangular":return 2.0*(1.0-x)/t
    if shape=="parabolic":return 1.5*(1.0-x*x)/t
    raise ValueError("UNKNOWN_KERNEL")
def peak_normalized_profile_value(shape:str,age:float,horizon:float)->float:
    """Common peak=1 and common support; deliberately not unit-mass normalized."""
    a,t=_args(age,horizon)
    if a<0 or a>t:return 0.0
    x=a/t
    if shape=="rectangular":return 1.0
    if shape=="triangular":return 1.0-x
    if shape=="parabolic":return 1.0-x*x
    raise ValueError("UNKNOWN_KERNEL")
def mean_age(shape:str,horizon:float)->float:
    t=_positive_finite(horizon,"HORIZON")
    if shape=="rectangular":return t/2.0
    if shape=="triangular":return t/3.0
    if shape=="parabolic":return 3.0*t/8.0
    raise ValueError("UNKNOWN_KERNEL")
def horizon_for_equal_mean_age(shape:str,target_mean_age:float)->float:
    mu=_positive_finite(target_mean_age,"TARGET_MEAN_AGE")
    if shape=="rectangular":return 2.0*mu
    if shape=="triangular":return 3.0*mu
    if shape=="parabolic":return 8.0*mu/3.0
    raise ValueError("UNKNOWN_KERNEL")
def design_identifiability_audit()->dict:
    """Equal mass and equal length+peak are distinct preregistered constraints."""
    return {
      "equal_mass_constraint":"integral(K, 0..T) == 1",
      "equal_length_peak_constraint":"common T and common profile peak P(0) == 1",
      "constraints_independent":True,
      "status":"DESIGN_IDENTIFIABLE_PREREGISTERED",
      "reason":"Equal-peak profile areas are T, T/2, and 2T/3 for rectangular, triangular, and parabolic shapes; unit-mass kernels each have area 1.",
      "required_before_behavioral_comparison":"Freeze preregistration and mathematical tests before comparative outcomes are observed."
    }
