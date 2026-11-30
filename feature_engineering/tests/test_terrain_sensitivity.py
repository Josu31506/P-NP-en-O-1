import numpy as np
from feature_engineering.terrain_sensitivity import configurations,transition,stability

def test_config_counts_and_unique():
 c=configurations();assert len(c)==480;assert sum(x[0]=='conventional' for x in c)==240;assert len(set(c))==480

def test_transition_and_perfect_agreement():
 a=np.array([[0,1],[2,2]],dtype='u1');m=transition(a,a);assert m.trace()==4 and m.sum()==4
 assert np.mean(a==a)==1

def test_zero_agreement():
 a=np.zeros((3,3),dtype='u1');b=np.ones((3,3),dtype='u1');assert np.mean(a==b)==0

def test_stability_identical_and_tie():
 a=np.arange(12).reshape(3,2,2)%2
 s=stability([a[0]]*3,a[0]);assert np.all(s['modal_frequency']==1);assert np.all(s['unique_categories']==1);assert np.all(s['baseline_agreement']==1);assert np.all(s['entropy']==0);assert not s['modal_tie'].any()
 s=stability([np.zeros((2,2),dtype='u1'),np.ones((2,2),dtype='u1')],np.zeros((2,2),dtype='u1'));assert np.all(s['modal_class']==0);assert s['modal_tie'].all();assert np.isfinite(s['entropy']).all()
