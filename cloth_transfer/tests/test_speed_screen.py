import unittest
from cloth_transfer.analysis.speed_screen import analyze_speed_screen


class SpeedScreenTests(unittest.TestCase):
    def test_selection_cannot_peek_at_other_repeat_or_mix_deadlines(self):
        cases, rows = [], []
        for duration in (1.2,3.0):
            for material in ('a','b'):
                for path in ('center','outward'):
                    for repeat in (0,1):
                        variant=path+str(duration)
                        case=dict(duration=duration,material=material,variant=variant,repeat=repeat)
                        cases.append(case)
                        preferred='center' if material=='a' else 'outward'
                        # Fast first repeat favors material-specific paths; second reverses.
                        good=(path==preferred) if repeat==0 or duration==3 else (path!=preferred)
                        rows.append(dict(case,valid=True,metrics=dict(quality=0. if good else -.2)))
        report=analyze_speed_screen(rows,dict(cases=cases))
        self.assertEqual([r['duration'] for r in report['deadlines']],[1.2,3.0])
        self.assertLess(report['deadlines'][0]['cross_repeat'][0]['mean_gain'],0)
        self.assertFalse(any(r['numeric_eligible'] for r in report['deadlines']))
        with self.assertRaises(ValueError):
            analyze_speed_screen(rows[:-1],dict(cases=cases))

if __name__=='__main__':
    unittest.main()
