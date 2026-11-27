"""Analytic bilateral fixtures for the size-relative source discovery screen."""
import unittest

import numpy as np

from screen_archive import measure


def phrase(scale, thigh, shin, stance, lift_fraction):
    # Flex the free knee by rotating its shin. The stance foot stays planted.
    xyz = np.zeros((61, 22, 3))
    for side in range(2):
        xyz[:, 1+side, 1] = thigh[side] + shin[side]
        xyz[:, 4+side, 1] = shin[side]
    free = 1 - stance
    rise = lift_fraction * (thigh[free] + shin[free])
    xyz[5:56, 7+free, 1] = rise
    xyz[5:56, 7+free, 2] = np.sqrt(shin[free]**2 - (shin[free] - rise)**2)
    for side in range(2):
        xyz[:, 10+side] = xyz[:, 7+side] + [0, -.04, .12]
    return xyz * scale


class BalanceScreenTest(unittest.TestCase):
    def test_sizes_and_proportions(self):
        for scale in (.65, 1., 1.35):
            for thigh, shin in [([.4, .4], [.4, .4]), ([.35, .50], [.30, .48])]:
                for stance in (0, 1):
                    for lift, expected in [(.035, False), (.05, True)]:
                        with self.subTest(scale=scale, thigh=thigh, stance=stance, lift=lift):
                            xyz = phrase(scale, thigh, shin, stance, lift)
                            result = measure(xyz, 20, stance)
                            self.assertAlmostEqual(result['peak_rise_free_leg_lengths'], lift)
                            self.assertEqual(result['candidate'], expected)
                            self.assertEqual(result['hold']['duration_s'], 2.5 if expected else 0.)
                            self.assertFalse(measure(xyz, 20, 1-stance)['candidate'])
                            if expected:
                                # Slide both stance markers by 3% of that side's leg.
                                xyz[5:56, [7+stance, 10+stance], 0] += .03 * scale * (thigh[stance]+shin[stance])
                                self.assertFalse(measure(xyz, 20, stance)['candidate'])


if __name__ == '__main__':
    unittest.main()
