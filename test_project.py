import unittest
import train as t
import numpy as np
import pandas as pd

s = pd.read_csv("scores.csv", index_col=0)
out = pd.read_csv("submission.csv")
template = t.read("sample_submission")


class Checks(unittest.TestCase):
    def test_scores(self):
        self.assertFalse(s.isna().any().any())

    def test_sale_count(self):
        self.assertTrue(len(out)==200000)

    def test_nonnegative_lower_prices(self):
        self.assertTrue((out.pi_lower>=0).all())

    def test_ordered_bounds(self):
        self.assertTrue((out.pi_upper>=out.pi_lower).all())

    def test_coverage_limits(self):
        self.assertTrue(s.coverage.between(0,1).all())

    def test_inside_interval_loss(self):
        self.assertTrue(t.loss(5,2,8)==6)

    def test_lower_miss_penalty(self):
        self.assertTrue(t.loss(1,2,8)==26)

    def test_upper_miss_penalty(self):
        self.assertTrue(t.loss(9,2,8)==26)

    def test_calibration_quantile(self):
        self.assertTrue(t.radius(np.arange(19))==17)

    def test_width_lower_bound(self):
        self.assertTrue((s.winkler>=s.width).all())

    def test_template_schema(self):
        self.assertTrue(list(out)==list(template))

    def test_row_order(self):
        self.assertTrue(out.iloc[:,0].equals(template.iloc[:,0]))

    def test_finite_predictions(self):
        self.assertTrue(np.isfinite(out.iloc[:,1:]).all().all())
