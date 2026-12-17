import unittest
import numpy as np
from novelty_qc import Detector
from corroboration import decisions,contrast
class GateTests(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(18);self.det=Detector().fit(r.normal(0,.02,(128,128)));x=np.linspace(0,1,128);self.signal=np.array([.8*np.exp(-.5*((x-.5)/.06)**2)]);self.zero=np.zeros_like(self.signal)
    def test_no_control_abstains(self):
        self.assertEqual(decisions(self.signal,self.signal,None,self.det,0,.01,.02)[0].state,'unresolved')
    def test_unvalidated_control_abstains(self):
        self.assertEqual(decisions(self.signal,self.signal,self.signal,self.det,0,.01,.02)[0].state,'unresolved')
    def test_valid_control_preserves(self):
        self.assertEqual(decisions(self.signal,self.signal,self.signal,self.det,0,.01,.02,control_valid=True)[0].state,'corroborated_candidate')
    def test_selective_response(self):
        self.assertEqual(decisions(self.signal,self.signal,self.zero,self.det,0,.01,.02,control_valid=True)[0].state,'control_sensitive')
    def test_nonrepeatable(self):
        self.assertEqual(decisions(self.signal,self.zero,None,self.det,0,.01,.02)[0].state,'not_confirmed')
    def test_bad_input(self):
        with self.assertRaises(ValueError):contrast(self.signal,self.zero,np.zeros((1,127)))
        with self.assertRaises(ValueError):decisions(self.signal,self.signal,np.full_like(self.signal,np.nan),self.det,0,.01,.02,control_valid=True)
        with self.assertRaises(ValueError):decisions(self.signal,self.signal,None,self.det,-1,.01,.02)
if __name__=='__main__':unittest.main(verbosity=2)
