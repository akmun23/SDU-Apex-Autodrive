import unittest
from optimizer_literal_cold import resume_first_cut


class FirstCut(unittest.TestCase):
    def test_short_adaptive_starts_with_a_single_tick(self):
        self.assertEqual(resume_first_cut(4774,100.,True),1)

    def test_standard_and_longer_adaptive_are_unchanged(self):
        self.assertEqual(resume_first_cut(4774,100.,False),4)
        self.assertEqual(resume_first_cut(4774,144.999,True),1)
        self.assertEqual(resume_first_cut(4774,145.,True),4)
        self.assertEqual(resume_first_cut(4774,150.,True),4)
        self.assertEqual(resume_first_cut(650,150.,True),1)
