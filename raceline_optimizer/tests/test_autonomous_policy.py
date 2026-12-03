from copy import deepcopy
import json
import unittest

import autonomous_policy as policy


def record(parent, turn, diagnosis=None, *, chosen='c'*64, independent='d'*64, accepted=None):
    return dict(parent_sha256=parent['sha256'], parent_count=parent['count'],
                turn=turn, diagnosis=diagnosis or {'label': 'no-proposal'},
                proposed_sha256=chosen, outer_report_sha256=independent, accepted=accepted)


def measured(label, defect=4e-6, periodic=3e-6, drift=.013, slack=-.003, cuts=None):
    return dict(label=label, local_defect=defect, periodicity=periodic,
                recursive_xy_m=drift, clearance_m=slack,
                cuts=cuts if cuts is not None else [])


class TestAutonomousPolicy(unittest.TestCase):
    def setUp(self):
        self.parent = dict(count=192, sha256='a'*64)
        self.minimum = 182

    def begin(self, diagnosis=None, **kwargs):
        first = policy.next_turn([], self.parent, self.minimum)
        e = record(self.parent, first, diagnosis, **kwargs)
        p = policy.next_turn([e], self.parent, self.minimum)
        return [e, record(self.parent, p)]

    def test_deterministic_resume_and_geometry_rotation(self):
        hist = self.begin()
        self.assertEqual(hist[0]['turn']['method'], 'drop')
        self.assertEqual(hist[0]['turn']['count'], 191)
        self.assertEqual(hist[1]['turn']['kind'], 'portfolio')
        self.assertEqual(hist[1]['turn']['count'], 192)
        unchanged = deepcopy(hist)
        next_job = policy.next_turn(hist, self.parent, self.minimum)
        self.assertEqual(policy.next_turn(json.loads(json.dumps(hist)), self.parent, self.minimum), next_job)
        self.assertEqual(hist, unchanged)
        self.assertEqual(next_job['count'], 190)
        self.assertEqual(next_job['method'], 'settled')
        self.assertEqual(policy.stop_explanation(hist, self.parent, self.minimum), 'yield-quota')

    def test_fairly_explores_more_than_one_count_and_method(self):
        hist = []
        for _ in range(11):
            t = policy.next_turn(hist, self.parent, self.minimum)
            self.assertIsNotNone(t)
            hist.append(record(self.parent, t))
        scouts = [e['turn'] for e in hist if e['turn']['kind'] == 'shorter']
        self.assertGreaterEqual(len({e['count'] for e in scouts}), 8)
        self.assertEqual({e['method'] for e in scouts}, {'drop', 'dense', 'settled'})
        self.assertEqual(len({(e['count'], e['method']) for e in scouts}), len(scouts))

    def test_independent_wall_failure_can_budget_a_single_exact_cut_replay(self):
        cuts = [[14, 1], [10, 25]]
        hist = self.begin(measured('wall-cut-ready', cuts=cuts))
        rescue = policy.next_turn(hist, self.parent, self.minimum)
        self.assertEqual(rescue['method'], 'cuts')
        self.assertEqual(rescue['count'], 191)
        self.assertEqual(rescue['seed_event'], 0)
        self.assertEqual(rescue['cuts'], cuts)
        hist.append(record(self.parent, rescue, measured('wall-cut-ready', cuts=cuts)))
        alternative = policy.next_turn(hist, self.parent, self.minimum)
        self.assertNotEqual(alternative['count'], 191)
        self.assertNotEqual(alternative['method'], 'cuts')

    def test_cuts_need_outer_report_and_passed_dynamics_not_only_label(self):
        candidates = [
            (measured('wall-cut-ready', cuts=[[1, 1]]), {'independent': None}),
            (measured('wall-cut-ready', defect=.019, cuts=[[1, 1]]), {}),
            (measured('wall-cut-ready', periodic=False, cuts=[[1, 1]]), {}),
            (measured('wall-cut-ready', cuts=[[1, 26]]), {}),
            (measured('wall-cut-ready', cuts=[[True, 1]]), {}),
            (measured('wall-cut-ready', cuts=[[0, 1], [0, 1]]), {}),
            (measured('wall-cut-ready', drift=float('nan'), cuts=[[1, 1]]), {}),
            (measured('wall-cut-ready', drift=10**999, cuts=[[1, 1]]), {}),
        ]
        for evidence, kwargs in candidates:
            with self.subTest(evidence=evidence, kwargs=kwargs):
                hist = self.begin(evidence, **kwargs)
                job = policy.next_turn(hist, self.parent, self.minimum)
                self.assertNotEqual(job['method'], 'cuts')
                self.assertEqual(job['count'], 190)

    def test_dynamics_limited_only_nearby_gets_reconditioned(self):
        hist = self.begin(measured('dynamics-limited', defect=.0009, drift=.08))
        t = policy.next_turn(hist, self.parent, self.minimum)
        self.assertEqual((t['count'], t['method']), (191, 'settled'))
        self.assertIn('independent-dynamics', t['rationale'])
        hist = self.begin(measured('dynamics-limited', defect=.09, drift=.47))
        t = policy.next_turn(hist, self.parent, self.minimum)
        self.assertEqual(t['count'], 190)

    def test_older_independent_support_is_not_ignored_after_portfolio(self):
        hist = self.begin(measured('wall-cut-ready', cuts=[[9, 15]], slack=-.002))
        hist[1]['diagnosis'] = {'label': 'no-proposal'}
        cut = policy.next_turn(hist, self.parent, self.minimum)
        self.assertEqual(cut['seed_event'], 0)

    def test_same_parent_repeats_rejected_and_improvement_still_uses_its_own_identity(self):
        hist = self.begin()
        repeated = hist+[deepcopy(hist[0])]
        with self.assertRaisesRegex(ValueError, 'dispatched twice'):
            policy.next_turn(repeated, self.parent, self.minimum)
        promoted = dict(count=191, sha256='b'*64)
        n = policy.next_turn(hist, promoted, self.minimum)
        self.assertEqual((n['count'], n['method']), (190, 'drop'))

    def test_no_geometry_starvation_across_independent_shorter_promotions(self):
        second_parent = dict(count=191, sha256='b'*64)
        third_parent = dict(count=190, sha256='c'*64)
        t0 = policy.next_turn([], self.parent, self.minimum)
        hist = [record(self.parent, t0, accepted=second_parent)]
        t1 = policy.next_turn(hist, second_parent, self.minimum)
        hist.append(record(second_parent, t1, accepted=third_parent))
        t2 = policy.next_turn(hist, third_parent, self.minimum)
        self.assertEqual(t2['kind'], 'portfolio')
        self.assertEqual(t2['count'], third_parent['count'])

    def test_nonterminal_slices_do_not_spend_or_change_the_next_route(self):
        h = self.begin()
        a = policy.next_turn(h, self.parent, self.minimum)
        # An interrupt/CPU yield is not a committed terminal independent-work
        # event. The campaign passes the same reconciled prefix on resume.
        self.assertEqual(policy.next_turn(deepcopy(h), self.parent, self.minimum), a)
        with self.assertRaisesRegex(ValueError, 'committed Practice turn'):
            policy.next_turn(h+[{'state':'interrupted'}], self.parent, self.minimum)

    def test_no_more_routes_or_floor_never_claim_global_optimality(self):
        hist = []
        minimum = 191
        for _ in range(9):
            job = policy.next_turn(hist, self.parent, minimum)
            if job is None:
                break
            hist.append(record(self.parent, job))
        self.assertIsNone(policy.next_turn(hist, self.parent, minimum))
        self.assertEqual(policy.stop_explanation(hist, self.parent, minimum),
                         'all-authorized-remaining-routes-spent')
        self.assertIsNone(policy.next_turn([], self.parent, 192))
        self.assertEqual(policy.stop_explanation([], self.parent, 192), 'requested-count-floor')
        self.assertIs(policy.contract()['global_optimum_proven'], False)

    def test_stop_explains_actual_unspent_lanes_not_already_used_cheapest_method(self):
        hist = []
        minimum = 182
        while (job := policy.next_turn(hist, self.parent, minimum)) is not None:
            hist.append(record(self.parent, job))
        used = [e['turn'] for e in hist if e['turn']['kind'] == 'shorter']
        self.assertEqual(sum(t['cpu_seconds'] for t in used), 107.0)
        self.assertEqual(policy.SOLVE_CPU_TOTAL - 107.0, policy.SHORTER_BUDGET['drop'][0])
        self.assertIn((191, 'drop'), {(t['count'], t['method']) for t in used})
        self.assertEqual(policy.stop_explanation(hist, self.parent, minimum),
                         'configured-solver-work-ceiling')

    def test_contract_is_immutable_copy_and_rejects_tampered_budget(self):
        a = policy.contract()
        a['portfolio_options']['attempts'] = 99
        a['route_budgets']['drop'][0] = 109
        self.assertEqual(policy.contract()['portfolio_options']['attempts'], 4)
        self.assertEqual(policy.contract()['route_budgets']['drop'], [5.0, 10])
        rows = self.begin()
        rows[0]['turn']['cpu_seconds'] = 90.0
        with self.assertRaisesRegex(ValueError, 'differs from its policy'):
            policy.next_turn(rows, self.parent, self.minimum)


if __name__ == '__main__':
    unittest.main()
