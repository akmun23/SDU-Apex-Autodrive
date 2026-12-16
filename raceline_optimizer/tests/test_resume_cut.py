import unittest
from optimizer_literal_cold import resume_first_cut


class FirstCut(unittest.TestCase):
    def test_short_resumes_start_with_a_single_tick(self):
        self.assertEqual(resume_first_cut(4774,100.),1)
        self.assertEqual(resume_first_cut(4774,144.999),1)

    def test_longer_resumes_keep_the_usual_cut(self):
        self.assertEqual(resume_first_cut(4774,145.),4)
        self.assertEqual(resume_first_cut(4774,150.),4)
        self.assertEqual(resume_first_cut(650,150.),1)
