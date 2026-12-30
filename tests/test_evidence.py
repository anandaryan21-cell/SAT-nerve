"""Check feature validity and invariants needed for generic signal inputs."""
import unittest
import numpy as np
from sat_nerve.evidence import extract_evidence,FEATURE_NAMES


class EvidenceTests(unittest.TestCase):
    def test_constant_and_short_signals(self):
        for values in ([0,0],[4,4,4],[0,1]):
            output=extract_evidence(values,np.arange(len(values)))
            self.assertEqual(output.shape,(len(FEATURE_NAMES),))
            self.assertTrue(np.isfinite(output).all())

    def test_shape_ratios_survive_positive_scale_and_offset(self):
        values=np.array([0.,1.,3.,0.,.5,0.])
        a=extract_evidence(values,np.arange(len(values)))
        b=extract_evidence(values*7+2,np.arange(len(values)))
        for name in ('largest_step_ratio','variation_ratio','skewness',
                     'excess_kurtosis','prepeak_downturn_ratio','postpeak_rebound_ratio'):
            i=FEATURE_NAMES.index(name)
            self.assertAlmostEqual(a[i],b[i])

    def test_timestamps_and_values_are_checked(self):
        for values,times in [([0,1],[1,1]),([0,1],[2,1]),([0,float('nan')],[0,1]),([1],[0])]:
            with self.assertRaises(ValueError):
                extract_evidence(values,times)


if __name__=='__main__':
    unittest.main()
