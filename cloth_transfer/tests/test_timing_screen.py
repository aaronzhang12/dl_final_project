import unittest
from cloth_transfer.analysis.timing_screen import analyze_timing_grid


class TimingTests(unittest.TestCase):
    def test_selection_transfer_and_invalid_grid(self):
        cases, rows = [], []
        for m in ('a','b'):
            for v,d in (('fast',2.),('slow',3.)):
                for r in (0,1):
                    c=dict(material=m,variant=v,repeat=r,duration=d)
                    cases.append(c)
                    good=(v == ('fast' if m=='a' else 'slow'))
                    if r==1:
                        good=not good
                    rows.append(dict(c,valid=True,metrics=dict(quality=0. if good else -.2)))
        result=analyze_timing_grid(rows,dict(cases=cases))
        self.assertFalse(result['numeric_eligible'])
        self.assertLess(result['cross_repeat'][0]['mean_gain'],0)
        self.assertEqual(result['cross_repeat'][0]['picks'],{'a':'fast','b':'slow'})
        for bad in (rows[:-1],rows+[rows[0]]):
            with self.assertRaises(ValueError):
                analyze_timing_grid(bad,dict(cases=cases))
