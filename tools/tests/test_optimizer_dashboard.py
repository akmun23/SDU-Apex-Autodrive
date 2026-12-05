"""Observer fixtures describe file formats, not measured vehicle performance."""
import hashlib
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from tools.raceline.optimizer_dashboard import (AUTONOMOUS_SCHEMA, Dashboard, LogObserver, Workspace,
                                       select_workspace,
                                       handler_for, json_bytes, mpc_failure_diagnostic,
                                       process_info, candidate_acceptance, describe_solve)


class DashboardTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.folder = self.root/'starts/clockwise/campaign/from100_90_phase000_resample/solve_000'
        self.folder.mkdir(parents=True)
        self.campaign_path = self.root/'starts/clockwise/campaign/campaign.json'
        self.context = dict(key='from100_90_phase000_resample', output=str(self.folder), refinement=0)
        self.write('optimizer.json', dict(status='running', pid=0,
            stage='adaptive_minimum_time_search', active_start='clockwise',
            contract=dict(iterations=1500, workers=8, stagnation_iterations=250, direction='clockwise'),
            geometry_starts=[]))
        self.write(self.campaign_path, dict(active=self.context, attempts=[]))
        self.log = self.root/'optimizer.log'
        self.log.write_text('')
        self.dashboard = Dashboard(self.root)

    def write(self, path, data):
        path = Path(path)
        if not path.is_absolute():
            path = self.root/path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def test_autonomous_manifest_shows_current_attempt_and_certified_clearance(self):
        (self.root/'optimizer.json').unlink()
        certificate = self.root/'baseline/report.json'
        reference = self.root/'baseline/raceline.csv'
        self.write(certificate, dict(status='source_witness_passed', reference_export=dict(path=str(reference))))
        reference.write_text('# s_m,x_m,y_m\n0,1,1\n1,2,2\n')
        best = dict(certificate=str(certificate), sha256='tested', count=200, lap_s=5., slack_m=.012)
        active = dict(kind='continue', key='continue-drop', count=199, method='warm-exact')
        rejected = dict(kind='scout', method='drop', key='drop', count=199, certified=False,
                        termination='time_budget', replay=dict(status='no_validated_witness', slack_m=-.005))
        self.write('search.json', dict(schema=AUTONOMOUS_SCHEMA, status='running',
            best=best, certified=[best], active=dict(key='0:continue-drop'),
            contract=dict(margin_m=.05, max_rounds=4),
            rounds=[dict(index=0, placement_done=True, jobs=[rejected, active], attempts=[rejected])]))
        # The observer takes all metrics from one atomic search state, not the
        # sidecar, which can still refer to the prior incumbent during a poll.
        self.write('best.json', dict(lap_s=4.5, slack_m=.3))
        self.assertEqual(select_workspace(str(self.root)), self.root.resolve())
        result = self.dashboard.snapshot()
        self.assertEqual(result['mode'], 'autonomous')
        self.assertEqual(result['round'], 1)
        self.assertEqual(result['attempt'], dict(active, number=2, phase='current'))
        self.assertEqual(result['best']['lap_s'], 5.)
        self.assertEqual(result['best']['minimum_clearance_m'], .062)
        self.assertEqual(result['best']['clearance_slack_m'], .012)
        self.assertEqual(result['failed_attempts'], 1)
        self.assertEqual(result['attempts'][0]['reason'], 'time_budget')
        self.assertEqual(result['attempts'][0]['replay_status'], 'no_validated_witness')
        self.assertTrue(result['source_only'])
        self.assertFalse(result['unity_validated'])
        self.assertFalse(result['global_minimum_proven'])
        self.assertEqual(self.dashboard.download('validation.json'), certificate)
        self.assertEqual(self.dashboard.download('raceline.csv'), reference)
        image, metadata = self.root/'inputs/track.pgm', self.root/'inputs/track.yaml'
        image.parent.mkdir()
        Image.new('L', (8, 8), 255).save(image)
        metadata.write_text('resolution: 0.1\norigin: [0, 0, 0]\n')
        with patch.object(self.dashboard, 'derived_centerline', return_value=[]):
            track = self.dashboard.track()
        self.assertEqual(track['best_id'], 'tested')
        self.assertEqual(track['layers'][-1]['points'], [[1.,1.], [2.,2.]])

    def spatial_fixture(self, *, status='running', stage='projection', result='running',
                        outer=None, best=None):
        folder = self.root/'spatial/producer'
        receipt = folder/'proposal.json'
        self.write(receipt, dict(schema='sdu-spatial-same-time-proposal/v1', stage=stage, result=result,
            configuration=dict(wall_seconds=240), stopped_reason='wall-budget' if result == 'cancelled' else None,
            baseline=dict(minimum_extra_margin_m=.005),
            trials=[dict(passed=True, minimum_extra_margin_m=.006), dict(passed=False, minimum_extra_margin_m=-.014)]))
        self.write(folder/'scout.json', dict(sweeps=[dict(elapsed_s=2), dict(elapsed_s=6.75)]))
        digest = hashlib.sha256(receipt.read_bytes()).hexdigest()
        state = dict(schema=AUTONOMOUS_SCHEMA, status=status,
            contract=dict(spatial=dict(policy='once-before-shortening/v1'), start_count=192),
            active=dict(kind='spatial', producer_dir=str(folder)) if outer is None else {},
            best=best or {})
        if outer is not None:
            state['spatial'] = dict(outer, status=result, directory=str(folder), receipt_sha256=digest)
        self.write('search.json', state)
        return state, receipt

    def test_spatial_outer_result_drives_selection_and_rejected_evidence(self):
        report = 'spatial/outer-certificate/report.json'
        for certified, selected, status, best, outcome, current in [
            (False, False, 'candidate', report, 'replay_rejected', None),
            (True, False, 'candidate', report, 'not_selected', None),
            (True, True, 'candidate', report, 'selected', True),
            (True, True, 'candidate', 'round-001/certificate/report.json', 'selected', False),
            (False, False, 'no_improvement', report, 'no_improvement', None),
        ]:
            with self.subTest(outcome=outcome, current=current):
                outer = dict(certified=certified, selected=selected, replay_report=report)
                if status == 'candidate':
                    outer['replay'] = dict(status='source_witness_passed' if certified else 'no_validated_witness',
                                           slack_m=.006 if certified else -.002, xy_m=.013,
                                           defect=.004, periodicity=0)
                self.spatial_fixture(status='minimum_reached', stage='done', result=status, outer=outer,
                                     best=dict(certificate=best))
                spatial = Dashboard(self.root).snapshot()['spatial']
                self.assertEqual(spatial['outcome'], outcome)
                self.assertIs(spatial['current_best'], current)
                self.assertEqual(spatial['certified'], certified)
                self.assertEqual(spatial['selected'], selected)
                self.assertEqual(spatial['parent_slack_m'], .005)
                self.assertEqual(spatial['producer_trial_count'], 2)
                self.assertEqual(spatial['producer_passing_count'], 1)
                self.assertEqual(spatial['best_passing_producer_slack_m'], .006)
                if outcome == 'replay_rejected':
                    self.assertEqual(spatial['outer_slack_m'], -.002)
                    self.assertEqual(spatial['outer_xy_m'], .013)
                    self.assertEqual(spatial['outer_defect'], .004)
                    self.assertEqual(spatial['outer_periodicity'], 0)

    def test_spatial_receipt_missing_wrong_digest_or_outside_attempt_is_not_read_as_evidence(self):
        state, receipt = self.spatial_fixture(status='minimum_reached', stage='done', result='no_improvement',
                                              outer=dict(certified=False, selected=False))
        receipt.write_bytes(receipt.read_bytes()+b' ')
        snapshot = Dashboard(self.root).snapshot()
        self.assertEqual(snapshot['spatial']['outcome'], 'no_improvement')
        self.assertIsNone(snapshot['spatial']['geometry_wall_s'])
        self.assertIn('Archived spatial receipt unavailable or inconsistent', snapshot['warnings'])
        receipt.unlink()
        self.assertIsNone(Dashboard(self.root).snapshot()['spatial']['producer_trial_count'])
        with tempfile.TemporaryDirectory() as external:
            outside = Path(external)/'proposal.json'
            outside.write_text(json.dumps(dict(schema='sdu-spatial-same-time-proposal/v1', stage='error',
                                               result='error', error='external secret')))
            receipt.symlink_to(outside)
            for path in (str(receipt.parent), str(Path(external))):
                state['status'] = 'running'
                state.pop('spatial', None)
                state['active'] = dict(kind='spatial', producer_dir=path)
                self.write('search.json', state)
                snapshot = Dashboard(self.root).snapshot()
                self.assertEqual(snapshot['spatial']['outcome'], 'running')
                self.assertIsNone(snapshot['spatial']['reason'])
                self.assertNotIn('external secret', json.dumps(snapshot))

    def test_archived_duration_uses_recorded_solve_wall_and_distinct_ipopt_cpu_budget(self):
        path = 'round-000/191-drop/solve/report.json'
        self.write(path, dict(elapsed_s=19.25, ipopt_iterations=9, ipopt_status='Maximum_CpuTime_Exceeded',
                             termination_reason='source_checkpoint', ipopt_options=dict(max_cpu_time=8)))
        self.write('search.json', dict(schema=AUTONOMOUS_SCHEMA, status='round_budget_reached',
            contract=dict(scout_cpu_s=11, extended_cpu_s=33), rounds=[dict(index=0, attempts=[
                dict(kind='scout', key='191-drop', solve_report=path, replay=dict(status='no_validated_witness')),
                dict(kind='continue', key='continue-drop', solve_report=path, termination='time_budget'),
                dict(key='old-missing-kind'),
            ])]))
        result = self.dashboard.snapshot()
        self.assertIsNone(result['spatial'])  # original v1 workspace
        old, sibling, scout = result['attempts']
        self.assertIsNone(old['solve'])
        self.assertEqual(sibling['solve'], dict(wall_s=None, cpu_cap_s=33, iterations=None,
                                               termination='time_budget', ipopt_status=None))
        self.assertEqual(scout['solve'], dict(wall_s=19.25, cpu_cap_s=8, iterations=9,
                                             termination='source_checkpoint', ipopt_status='Maximum_CpuTime_Exceeded'))
        self.assertEqual(result['failed_attempts'], 3)
        self.assertEqual(result['completed_attempts'], 3)

    def test_spatial_and_scout_evidence_served_at_real_dashboard_endpoint(self):
        state, _ = self.spatial_fixture(result='no_improvement', stage='done', outer={})
        report = 'round-000/191-drop/solve/report.json'
        self.write(report, dict(elapsed_s=5.5, ipopt_options=dict(max_cpu_time=8)))
        state['rounds'] = [dict(index=0, attempts=[dict(kind='scout', key='191-drop', solve_report=report)])]
        self.write('search.json', state)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(self.dashboard))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f'http://127.0.0.1:{server.server_port}'
        with urlopen(url+'/api/snapshot') as response:
            snapshot = json.load(response)
            self.assertEqual(snapshot['spatial']['outcome'], 'no_improvement')
            self.assertEqual(snapshot['attempts'][0]['solve']['wall_s'], 5.5)
            self.assertEqual(snapshot['attempts'][0]['solve']['cpu_cap_s'], 8)
        with urlopen(url+'/') as response:
            html = response.read().decode()
            self.assertIn('Fixed-time spatial search (V5)', html)
            self.assertIn('IPOPT CPU cap is a setting, not CPU time used.', html)

    def spatial_portfolio_fixture(self, *, status='minimum_reached', complete=True):
        folder = self.root/'spatial/portfolio'
        path = folder/'portfolio.json'
        schema = 'sdu-spatial-portfolio/v1'
        limits = dict(attempts=4, cpu_seconds=65, wall_seconds=85)
        binding = dict(receipt_schema=schema, plan_version='wall-spans-v1', limits=limits)
        receipt = dict(schema=schema, plan_version=binding['plan_version'], limits=limits,
            hold_count=194, input_hashes={'witness.npz': 'parent'}, stage='done' if complete else 'branch',
            result='candidate' if complete else None, elapsed_wall_s=27.37, elapsed_cpu_s=27.08,
            baseline=dict(clearance_m=.01356), attempts=[dict(branch=0)],
            research=[dict(witness='/not-a-dashboard-download.npz')], stop_reason='bounded')
        self.write(path, receipt)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        report = 'spatial/outer-certificate/report.json'
        state = dict(schema=AUTONOMOUS_SCHEMA, status=status, best=dict(certificate=report),
            contract=dict(start_count=194, spatial=dict(start_count=194, pinned_parent_sha256='parent',
                                                        portfolio=binding)),
            active={} if complete else dict(kind='spatial', producer_dir=str(folder)))
        if complete:
            state['spatial'] = dict(status='candidate', mode='portfolio', directory=str(folder), receipt_sha256=digest,
                certified=True, selected=True, replay_report=report,
                replay=dict(status='source_witness_passed', slack_m=.01544))
        self.write('search.json', state)
        return state, path, receipt

    def test_portfolio_missing_tampered_incompatible_or_symlink_receipt_is_not_verified(self):
        for fault in ('missing', 'wrong-digest', 'wrong-parent', 'wrong-count', 'wrong-plan', 'symlink'):
            with self.subTest(fault=fault):
                state, path, receipt = self.spatial_portfolio_fixture()
                if fault == 'missing':
                    path.unlink()
                    self.write(path.parent/'proposal.json', receipt)
                elif fault == 'wrong-digest':
                    path.write_bytes(path.read_bytes()+b' ')
                elif fault == 'symlink':
                    sibling = path.with_name('sibling.json')
                    path.rename(sibling)
                    path.symlink_to(sibling)
                else:
                    if fault == 'wrong-parent':
                        receipt['input_hashes']['witness.npz'] = 'another-parent'
                    elif fault == 'wrong-count':
                        receipt['hold_count'] = 192
                    else:
                        receipt['plan_version'] = 'old-plan'
                    self.write(path, receipt)
                    state['spatial']['receipt_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
                    self.write('search.json', state)
                s = Dashboard(self.root).snapshot()
                self.assertFalse(s['spatial']['archive_verified'])
                self.assertIsNone(s['spatial']['elapsed_wall_s'])
                self.assertEqual(s['spatial']['wall_cap_s'], 85)
                self.assertIsNone(s['spatial']['research_archived'])
                self.assertIn('Archived spatial receipt unavailable or inconsistent', s['warnings'])

    def start_log(self):
        self.log.write_text(json.dumps(dict(event='solve', **self.context))+'\n'+
            json.dumps(dict(stage='production-command witness', trial_lap_s=2.25,
                            initial_residual=.5, max_iterations=1500))+'\n')

    def test_snapshot_decodes_real_npz_metadata_without_claiming_running(self):
        self.start_log()
        with self.log.open('a') as stream:
            stream.write(json.dumps(dict(iteration=5, trial_lap_s=2.25,
                                         max_constraint_violation=.12))+'\n')
            stream.write('  6  1.234567e-04 1.0e-05 2.0e-06 -10 0.5 - 1 1h 1\n')
        np.savez_compressed(self.folder/'best_iterate.npz', iteration=5,
                            max_constraint_violation=.12, state=np.zeros((21, 91)))
        result = self.dashboard.snapshot()
        self.assertEqual(result['iteration'], 6)
        self.assertEqual(result['checkpoint']['iteration'], 5)
        self.assertEqual(result['checkpoint']['residual'], .12)
        self.assertEqual(result['active']['trial_lap_s'], 2.25)
        self.assertEqual(result['status'], 'not_running')
        self.assertEqual(result['warnings'], [])
        self.assertEqual(result['residuals'][-1]['residual'], .12)
        self.assertEqual(result['ipopt']['primal_infeasibility'], 1e-5)

    def test_never_mix_ipopt_scaled_primal_with_actual_constraint_residual(self):
        reader = LogObserver(self.log)
        reader.parse('{"iteration":5,"max_constraint_violation":0.4}')
        reader.parse('  5  9.5e-05 1.0e-08 1.0e-12 -10 0.1 - 1 1h 1')
        self.assertEqual(reader.points[-1]['residual'], .4)
        self.assertEqual(reader.ipopt['primal_infeasibility'], 1e-8)

    def test_objective_context_resets_and_missing_headers_do_not_borrow_old_goal(self):
        self.start_log()
        with self.log.open('a') as stream:
            stream.write(json.dumps(dict(stage='production-command witness',
                                         objective_mode='clearance'))+'\n')
            stream.write(json.dumps(dict(event='solve', output=str(self.folder/'next')))+'\n')
        self.dashboard.snapshot()
        task=self.dashboard.snapshot()['search_progress']['task']
        self.assertIsNone(task['mode'])
        self.assertEqual(task['label'], 'Preparing the next solve')
        self.assertIsNone(task['objective']['latest'])

    def test_header_path_is_authoritative_after_bounded_log_tail_or_new_observer(self):
        self.log.write_text(json.dumps(dict(stage='production-command witness',
            output=str(self.folder),objective_mode='smooth',trial_lap_s=2.25))+'\n'+
            json.dumps(dict(iteration=45,max_constraint_violation=1.e-6))+'\n')
        snap=self.dashboard.snapshot()
        self.assertEqual(snap['iteration'],45)
        self.assertEqual(snap['search_progress']['task']['mode'],'smooth')
        self.assertEqual(snap['active']['identity_source'],'explicit output')

    def refinement_handoff(self):
        """Reproduce a worker already running before self-identifying headers."""
        base=self.root/'starts/clockwise/campaign/elite/polish_02'
        child=base.with_name('polish_02_cut_01')
        child.mkdir(parents=True)
        active=dict(output=str(child),index=2,strategy='adaptive',trial_lap_s=7.05,
                    margin=.05,source_clearance_cuts=[[74,13],[75,3]])
        report=dict(source_plant_sha256='fixture',trial_lap_s=7.05,
                    required_margin_m=.05,requested_source_clearance_cuts=[[74,13],[75,3]],
                    source_clearance_cuts=[])
        self.write(base/'report.json',report)
        self.write(self.campaign_path,dict(active=active))
        with self.log.open('a') as stream:
            for item in (
                dict(event='solve',output=str(base)),
                dict(stage='production-command witness',objective_mode='repair',trial_lap_s=7.05),
                dict(event='early_source_checkpoint_gate',iteration=140,clearance_slack_m=-.001),
                dict(stage='production-command witness',objective_mode='repair',trial_lap_s=7.05,
                     source_sha256='fixture',source_clearance_cuts=2),
                dict(iteration=610,max_constraint_violation=2.e-12,objective=.168),
                dict(event='early_source_checkpoint_gate',iteration=610,clearance_slack_m=1.e-10,
                     clearance_numerical_tolerance_m=1.e-6,
                     periodic_scaled_defect=0.,source_xy_error_m=1.e-10),
            ):
                stream.write(json.dumps(item)+'\n')
        return base,child,active,report

    def test_inflight_cut_repair_recovers_from_exact_manifest_and_report_lineage(self):
        self.refinement_handoff()
        snap=self.dashboard.snapshot()
        self.assertEqual(snap['active']['identity_source'],'verified refinement handoff')
        self.assertEqual(snap['iteration'],610)
        self.assertEqual(snap['solver']['source_clearance_cuts'],2)
        self.assertEqual(snap['search_progress']['acceptance']['replay_iteration'],610)
        self.assertEqual(snap['search_progress']['task']['label'],
                         'Repair an alternative corner trajectory')
        self.assertTrue(snap['search_progress']['task']['fixed_duration'])
        self.assertEqual(snap['warnings'],[])

    def test_later_or_mismatched_checkpoint_is_not_called_verified_seed(self):
        for saved, replay in ((40,40),(0,40),(40,0)):
            checkpoint=dict(iteration=saved,residual=1.e-8)
            acceptance=candidate_acceptance(checkpoint,
                dict(iteration=replay,periodic_scaled_defect=0.,
                     clearance_numerical_tolerance_m=1.e-6,
                     source_xy_error_m=0.,clearance_slack_m=.001),None)
            task=describe_solve(dict(objective_mode='clearance'),{},acceptance,
                                [],checkpoint,None,80)
            self.assertFalse(task['feasible_seed_checked'])
            self.assertNotIn('No improved feasible checkpoint',task['progress'])
        task=describe_solve(dict(objective_mode='clearance'),{},acceptance,
                            [],checkpoint,dict(status='completed'),80)
        self.assertIn('Solve finished',task['why_continuing'])
        self.assertIn('completed selected witness',task['evidence'])

    def test_time_prediction_uses_its_own_residuals_and_is_never_a_certified_trial(self):
        self.start_log()
        self.write(self.campaign_path, dict(active=None, attempts=[], active_predictor=dict(
            output=str(self.folder), incumbent_sha256='fixture')))
        with self.log.open('a') as stream:
            for event in (dict(event='minimum_time_prediction', output=str(self.folder)),
                          dict(stage='minimum-time predictor setup', source_lap_s=2.25,
                               max_iterations=200),
                          dict(stage='minimum-time predictor', iteration=5,
                               predicted_lap_s=2.22, max_constraint_violation=.002)):
                stream.write(json.dumps(event)+'\n')
        result = self.dashboard.snapshot()
        self.assertTrue(result['active']['time_predictor'])
        self.assertEqual(result['active']['trial_lap_s'], 2.22)
        self.assertEqual(result['iteration'], 5)
        self.assertEqual(result['residuals'][-1]['residual'], .002)
        self.assertEqual(result['passed_attempts'], 0)

    def test_multi_incumbent_branch_reads_child_and_archive_not_stale_parent(self):
        self.start_log()
        folder=self.root/'starts/clockwise/campaign'
        alternate=folder/'elite_campaigns/abcedf1234567890'
        alternate.mkdir(parents=True)
        self.write(folder/'elite_refinement/eeff/elite.json',dict(
            accepted=[dict(clearance_slack_m=.0008,lap_s=2.5,witness='example.npz')]))
        self.write(alternate/'campaign.json',dict(
            active=dict(key='from100_90_phase000_resample',
                        output=str(alternate/'from100_90_phase000_resample/solve_000'),
                        refinement=0),
            attempts=[dict(key='alternate',certified=False)]))
        self.write(self.campaign_path,dict(active=None,attempts=[dict(key='old',certified=True)],
            elite_archives=dict(original=str(folder/'elite_refinement/eeff/elite.json')),
            elite_explored=['oldseed'],
            active_elite=dict(sha256='abcedf1234567890',output=str(alternate),lap_s=2.5)))
        result=self.dashboard.snapshot()
        self.assertEqual(result['completed_attempts'],1)
        self.assertEqual(result['attempts'][0]['key'],'alternate')
        self.assertEqual(result['elite_progress']['archived_alternatives'],1)
        self.assertEqual(result['elite_progress']['explored_basins'],1)
        self.assertEqual(result['elite_progress']['active_branch']['sha256'],'abcedf1234567890')
        self.assertIn('Multi-incumbent optimization progress',
            (Path(__file__).resolve().parents[1]/'raceline/optimizer_dashboard.html').read_text())

    def test_resumed_parent_polishing_does_not_show_suspended_child_predictor(self):
        folder=self.root/'starts/clockwise/campaign'
        polish=folder/'elite/new_seed'
        output=polish/'polish_01'
        child=folder/'elite_campaigns/old_seed'
        self.write(child/'campaign.json',dict(active_predictor=dict(
            output=str(child/'time_from280/solve')),attempts=[]))
        self.write(polish/'elite.json',dict(active_attempt=dict(
            index=1,strategy='objective',output=str(output),trial_lap_s=6.975),attempts=[]))
        self.write(self.campaign_path,dict(active_elite=dict(output=str(child)),
            active_elite_polish=dict(output=str(polish)),attempts=[]))
        self.log.write_text(json.dumps(dict(stage='production-command witness',
            output=str(output),objective_mode='clearance',trial_lap_s=6.975))+'\n'+
            json.dumps(dict(iteration=10,max_constraint_violation=.01,objective=.003))+'\n')
        snap=self.dashboard.snapshot()
        self.assertEqual(snap['iteration'],10)
        self.assertFalse(snap['active']['time_predictor'])
        self.assertEqual(snap['active']['output'],str(output.relative_to(self.root)))
        self.assertEqual(snap['search_progress']['task']['label'],'Increase wall clearance')
        self.assertEqual(snap['search_progress']['nlp_threshold'],1.e-5)
        self.assertEqual(snap['warnings'],[])

    def test_quality_summary_retains_slower_roomier_tradeoff_and_queue(self):
        self.write('best.json', dict(lap_s=7.05, files=dict(validation='checked.json')))
        self.write('checked.json', dict(required_margin_m=.05,
            rollout=dict(minimum_1ms_footprint_slack_m=0.)))
        self.write('portfolio.json', dict(certified_count=6, pareto=[{}, {}],
            roomiest=dict(lap_s=7.075, required_margin_m=.05,
                          clearance_slack_m=.0298)))
        self.write(self.campaign_path, dict(active=self.context,
            elite_schedule=dict(policy='clearance-first-round-robin/v1',
                                queue=['a','b'],visits={'a':1})))
        snap=self.dashboard.snapshot()
        p=snap['search_progress']
        self.assertAlmostEqual(p['roomiest_clearance_cm'],7.98)
        self.assertEqual(p['fastest_clearance_cm'],5.)
        self.assertEqual(p['roomiest_lap_s'],7.075)
        self.assertEqual(p['pareto_choices'],2)
        self.assertEqual(p['nlp_threshold'],1.e-5)
        self.assertFalse(p['trial_certified'])
        self.assertEqual(snap['elite_progress']['schedule']['queue'],['a','b'])

    def test_passing_early_replay_is_not_a_final_archive_certificate(self):
        result=candidate_acceptance(dict(iteration=80,residual=1.e-7),
            dict(iteration=80,periodic_scaled_defect=0.,
                 clearance_numerical_tolerance_m=1.e-6,
                 source_xy_error_m=.001,clearance_slack_m=.01),None)
        self.assertTrue(result['replay_matches_checkpoint'])
        self.assertEqual(result['status'],'pending')
        self.assertEqual([g['status'] for g in result['gates']],['passed']*4+['pending'])
        self.assertIn('archiving are still pending',result['summary'])

    def test_snapshot_replay_scope_and_incumbent_certificate_are_not_mixed(self):
        self.start_log()
        self.write('best.json',dict(files=dict(validation='incumbent.json')))
        self.write('incumbent.json',dict(status='source_witness_passed',
            rollout=dict(full_lap_xy_max_m=0.,minimum_1ms_footprint_slack_m=.03)))
        np.savez_compressed(self.folder/'best_iterate.npz',iteration=90,
                            max_constraint_violation=7.41e-6)
        result=self.dashboard.snapshot()['search_progress']['acceptance']
        self.assertEqual(result['gates'][0]['status'],'passed')
        self.assertTrue(all(g['status']=='pending' for g in result['gates'][1:]))
        with self.log.open('a') as stream:
            stream.write(json.dumps(dict(event='early_source_checkpoint_gate',iteration=120,
                periodic_scaled_defect=0.,source_xy_error_m=.0002,
                clearance_slack_m=-.001,target_slack_m=0.,accepted=False))+'\n')
        self.dashboard.last_poll=0
        result=self.dashboard.snapshot()['search_progress']['acceptance']
        self.assertEqual(result['status'],'blocked')
        with self.log.open('a') as stream:
            stream.write(json.dumps(dict(event='solve',output=str(self.folder/'next')))+'\n')
        self.dashboard.last_poll=0
        result=self.dashboard.snapshot()['search_progress']['acceptance']
        self.assertEqual(result['gates'][3]['status'],'pending')
        self.assertIsNone(self.dashboard.log.source_gate)

    def test_clearance_gate_matches_declared_verifier_tolerance(self):
        replay=dict(iteration=10,clearance_slack_m=-5.e-7,
                    clearance_numerical_tolerance_m=1.e-6)
        result=candidate_acceptance(dict(iteration=10,residual=1.e-8),replay,None)
        gate=next(g for g in result['gates'] if g['id']=='clearance')
        self.assertEqual(gate['status'],'passed')
        self.assertEqual(gate['tolerance_m'],1.e-6)
        self.assertAlmostEqual(gate['value'],.0499995)
        replay['clearance_slack_m']=-2.e-6
        result=candidate_acceptance(None,replay,None)
        self.assertEqual(next(g for g in result['gates'] if g['id']=='clearance')['status'],'failed')
        replay['clearance_numerical_tolerance_m']=.01
        result=candidate_acceptance(None,replay,None)
        self.assertEqual(next(g for g in result['gates'] if g['id']=='clearance')['status'],'failed')

    def test_intentional_stagnation_is_reported_without_claiming_optimizer_crash(self):
        self.start_log()
        with self.log.open('a') as stream:
            stream.write(json.dumps(dict(event='solver_automatic_stop',reason='feasibility_stagnation',
                iteration=300,message='insufficient feasibility progress; best checkpoint retained'))+'\n')
        result = self.dashboard.snapshot()
        event = next(event for event in result['events']
                     if event.get('event')=='solver_automatic_stop')
        self.assertEqual(event['reason'], 'feasibility_stagnation')
        self.assertEqual(result['status'], 'not_running')
        self.assertTrue(any('solver_automatic_stop' in line
                            for line in result['log_lines']))

    def test_partial_lines_and_new_solve_do_not_retain_old_iteration(self):
        reader = LogObserver(self.log)
        self.log.write_text('{"iteration":5,"max_constraint_violation":0.4}')
        reader.poll()
        self.assertIsNone(reader.live_iteration)
        with self.log.open('a') as stream:
            stream.write('\n')
        reader.poll()
        self.assertEqual(reader.live_iteration, 5)
        with self.log.open('a') as stream:
            stream.write('{"event":"solve","output":"new"}\n')
        reader.poll()
        self.assertIsNone(reader.live_iteration)
        self.assertEqual(list(reader.points), [])
        self.log.write_text('{"iteration":0,"max_constraint_violation":0.8}\n')
        reader.poll()
        self.assertEqual(reader.live_iteration, 0)
        self.assertEqual(len(reader.points), 1)

    def test_campaign_change_before_log_header_hides_previous_solve(self):
        self.start_log()
        with self.log.open('a') as stream:
            stream.write('{"iteration":70,"max_constraint_violation":0.03}\n')
        next_context = dict(key='from90_81_phase020_resample', output=str(self.root/'new_solve'))
        self.write(self.campaign_path, dict(active=next_context))
        result = self.dashboard.snapshot()
        self.assertIsNone(result['iteration'])
        self.assertEqual(result['residuals'], [])
        self.assertAlmostEqual(result['active']['trial_lap_s'], 2.025)
        self.assertEqual(result['active']['phase'], 20)

    def test_read_only_snapshot_does_not_touch_any_workspace_file(self):
        self.start_log()
        before = {path: (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
                  for path in self.root.rglob('*') if path.is_file()}
        self.dashboard.snapshot()
        after = {path: (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
                 for path in self.root.rglob('*') if path.is_file()}
        self.assertEqual(before, after)

    def test_model_only_exports_preserve_validity_flags(self):
        manifest = dict(lap_s=2.5, direction='clockwise', source_only=True,
                        unity_validated=False, mpc_validated=False, runtime_promoted=False,
                        files={})
        self.write('best.json', manifest)
        self.write('exports/abc/manifest.json', manifest)
        result = self.dashboard.snapshot()
        self.assertEqual(result['history'][0]['lap_s'], 2.5)
        self.assertFalse(result['best']['unity_validated'])
        self.assertFalse(result['best']['mpc_validated'])
        json_bytes(result)  # Strict JSON: never NaN / Infinity in the browser API.

    def test_mpc_failure_diagnostic_extracts_state_solver_and_full_horizon_check(self):
        run = self.root/'trial'
        run.mkdir()
        payload = dict(status='rejected_nonlinear_rollout', progress_m=12.5,
            state=[-.12, -.08, 4.2, -.1, 1.8],
            reference=dict(speed_reference_mps=4.0),
            nonlinear_failure_stage=2,
            solver=dict(sqp_iterations_attempted=4, sqp_iterations_accepted=3,
                        termination='primal_infeasible',
                        source_exact_nlp_original_minimum_corner_margin_m=-.007),
            end_to_end_control_ms=14.5, end_to_end_cycle_budget_ms=20.0)
        (run/'mpc_cycle_detail_diagnostics.jsonl').write_text(
            json.dumps(dict(payload=payload))+'\n')
        result=mpc_failure_diagnostic(run)
        self.assertEqual(result['progress_m'],12.5)
        self.assertEqual(result['cross_track_m'],-.12)
        self.assertEqual(result['reference_speed_mps'],4.0)
        self.assertEqual(result['candidate_invalid_stage'],2)
        self.assertEqual(result['candidate_invalid_slack_m'],-.007)
        self.assertEqual(result['iterations'],4)
        self.assertEqual(result['accepted_iterations'],3)
        self.assertEqual(result['termination'],'primal_infeasible')
        self.assertEqual(result['yaw_rate_radps'],1.8)

    def test_bad_checkpoint_is_reported_without_killing_dashboard(self):
        (self.folder/'best_iterate.npz').write_bytes(b'interrupted file')
        result = self.dashboard.snapshot()
        self.assertIsNone(result['checkpoint'])
        self.assertTrue(any('Checkpoint unavailable' in value for value in result['warnings']))

    def test_map_and_reference_are_read_in_their_own_frame(self):
        (self.root/'input').mkdir()
        Image.new('L', (20, 30), 255).save(self.root/'input/map.pgm')
        self.write('input/map.yaml', dict(origin=[3, -4, .7], resolution=.05))
        csv = self.root/'exports/abc/line.csv'
        csv.parent.mkdir(parents=True)
        np.savetxt(csv, [[0, 3, -4], [1, 3.5, -3.5]], delimiter=',')
        self.write('best.json', dict(files=dict(raceline=str(csv)), witness_sha256='abc'))
        data = self.dashboard.track()
        self.assertEqual(data['origin'], [3, -4, .7])
        self.assertEqual(data['resolution'], .05)
        self.assertEqual((data['width'], data['height']), (20, 30))
        self.assertEqual(data['layers'][0]['points'], [[3., -4.], [3.5, -3.5]])
        self.assertTrue(self.dashboard.map_payload()[0].startswith(b'\x89PNG'))

    def test_command_seed_campaign_extracts_and_caches_missing_centerline(self):
        # Command-seed workflows intentionally have no geometry_starts; this
        # must not silently remove the centerline layer from the viewer.
        from time import monotonic, sleep
        (self.root/'input').mkdir()
        Image.new('L', (20, 30), 255).save(self.root/'input/map.pgm')
        self.write('input/map.yaml', dict(origin=[0, 0, 0], resolution=.05))
        points = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
        with patch('tools.raceline.optimizer_dashboard.map_centerline', return_value=points) as extract:
            self.dashboard.track()
            end = monotonic()+2.
            while self.dashboard.centerline_status == 'extracting' and monotonic() < end:
                sleep(.005)
            data = self.dashboard.track()
            self.assertEqual(data['centerline_status'], 'ready')
            self.assertEqual(data['layers'][0]['kind'], 'centerline')
            self.assertEqual(data['layers'][0]['points'], points)
            self.dashboard.track()
            extract.assert_called_once()

    def test_file_reads_reject_traversal_and_symlinks_outside_workspace(self):
        workspace = Workspace(self.root)
        with self.assertRaises(ValueError):
            workspace.path('../secret')
        (self.root/'outside').symlink_to(self.root.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            workspace.path('outside/secret')
        self.write('best.json', dict(files=dict(raceline='/etc/passwd')))
        with self.assertRaises(ValueError):
            self.dashboard.download('raceline.csv')
        with self.assertRaises(FileNotFoundError):
            self.dashboard.download('../../etc/passwd')

    def test_pid_reuse_does_not_claim_optimizer_running(self):
        with patch.object(Path, 'read_bytes', return_value=b'/usr/bin/other-process\x00'), \
             patch.object(Path, 'read_text', return_value='State:\tS\nVmRSS:\t120 kB\nThreads:\t1\n'):
            self.assertFalse(process_info(123)['alive'])

    def test_unity_queue_exposes_trial_metrics_and_honest_worker_status(self):
        self.write('mpc_validation/state.json', dict(
            pending=['def567'], worker=dict(status='running'),
            attempts=[dict(id='abc123', model_lap_s=7.35, status='completed',
                           run_id='apex_mpc_abc1234567890abc_a01', attempt=1,
                           metrics=dict(average_scored_s=7.6,
                                        scored_lap_times_s=[7.6]*10))]))
        result=self.dashboard.snapshot()['mpc_trials']
        self.assertEqual(result['pending'],1)
        self.assertEqual(result['attempts'][0]['metrics']['average_scored_s'],7.6)
        self.assertEqual(result['attempts'][0]['status'],'completed')
        self.assertFalse(result['supervisor_alive'])
        self.assertEqual(result['total_trials'], 1)

    def test_http_endpoints_are_local_read_only_and_no_generic_file_server(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(self.dashboard))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f'http://127.0.0.1:{server.server_port}'
        with urlopen(url+'/api/snapshot') as response:
            self.assertEqual(json.load(response)['name'], self.root.name)
            self.assertEqual(response.headers['Cache-Control'], 'no-store')
        with urlopen(url+'/') as response:
            self.assertIn(b'Raceline optimizer', response.read())
        cases = [('/etc/passwd', None, 404), ('/stop', b'', 403),
                 ('/api/snapshot', None, 403)]
        for path, data, code in cases:
            headers = {'Origin': 'https://attacker.invalid'} if code == 403 else {}
            with self.assertRaises(HTTPError) as caught:
                urlopen(Request(url+path, data=data, headers=headers))
            self.assertEqual(caught.exception.code, code)

    def test_retry_endpoint_requires_same_origin_and_json(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(self.dashboard))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f'http://127.0.0.1:{server.server_port}'
        for origin in (None, 'https://attacker.invalid'):
            headers = {'Content-Type': 'application/json'}
            if origin:
                headers['Origin'] = origin
            with self.assertRaises(HTTPError) as caught:
                urlopen(Request(url+'/api/retry', data=b'{}', headers=headers))
            self.assertEqual(caught.exception.code, 403)
        with patch.object(self.dashboard, 'retry', return_value=dict(status='queued')) as retry:
            request = Request(url+'/api/retry', data=b'{"id":"aaaaaaaaaaaaaaaa"}',
                              headers={'Origin': url, 'Content-Type': 'application/json'})
            with urlopen(request) as response:
                self.assertEqual(response.status, 202)
                self.assertEqual(json.load(response), dict(status='queued'))
            retry.assert_called_once_with('aaaaaaaaaaaaaaaa')

    def test_autonomous_dashboard_refuses_same_origin_retry(self):
        (self.root/'search.json').write_text('{}')
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(self.dashboard))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f'http://127.0.0.1:{server.server_port}'
        with patch.object(self.dashboard, 'retry') as retry:
            request = Request(url+'/api/retry', data=b'{"id":"aaaaaaaaaaaaaaaa"}',
                              headers={'Origin': url, 'Content-Type': 'application/json'})
            with self.assertRaises(HTTPError) as caught:
                urlopen(request)
            self.assertEqual(caught.exception.code, 405)
            retry.assert_not_called()

    def test_retry_refuses_stopped_supervisor_and_invalid_candidates(self):
        with self.assertRaisesRegex(RuntimeError, 'supervisor'):
            self.dashboard.retry('a'*16)
        with patch('tools.raceline.optimizer_dashboard.validation_supervisor', return_value=True):
            with self.assertRaises(ValueError):
                self.dashboard.retry('../unsafe')
            with self.assertRaises(ValueError):
                self.dashboard.retry('a'*16)


if __name__ == '__main__':
    unittest.main()
