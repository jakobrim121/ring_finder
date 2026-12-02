"""Regressions for a detector-only count and charge-sharing comparison."""

from contextlib import ExitStack, redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from wcte import engine
from wcte.api import fit_hits
from wcte.counting import TrackCounting, resolve_track_counting


class AnalyticReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine.initialize()

    def test_default_api_selects_tested_analytic_settings(self):
        _, _, comparison = fit_hits([], [], [], incoming_particle="pion")
        self.assertEqual(comparison["count_method"], "analytic_track_evidence")
        self.assertEqual(comparison["partition_method"], "analytic")
        self.assertEqual(comparison["track_counting"], {
            "min_track_pmts": 15.0,
            "track_merge_angle_deg": 7.0,
        })

    def test_omitted_thresholds_follow_the_selected_method(self):
        self.assertEqual(resolve_track_counting("analytic_track_evidence", track_merge_angle_deg=9),
                         TrackCounting(15, 9))
        self.assertEqual(resolve_track_counting("trained"), TrackCounting(30, 15))
        self.assertEqual(resolve_track_counting("trained", min_track_pmts=24),
                         TrackCounting(24, 15))

    def test_electron_turns_cannot_borrow_a_companion_tracks_charge(self):
        from observable_electron_turns import partition

        hits = 80
        photons = np.ones(hits, dtype=int)
        choice = SimpleNamespace(model=SimpleNamespace(q=photons), minimum=15.)
        pooled = np.full(hits, .8)
        row = dict(label='mixed_track', count=1, _template=SimpleNamespace(core_groups=((1, 3),)),
                   _rates=np.empty((hits, 5)), _electron_paths=[((3,), np.zeros(12))],
                   fractions={'prompt': np.column_stack([1. - pooled, pooled])},
                   neighborhoods=[dict(gate_pmt_support=64.)])
        with patch('photon_partition.photon_numbers', return_value=photons), patch(
            'observable_electron_turns.electron_share', return_value=np.full(hits, .1)
        ) as measure, patch('observable_electron_turns.estimate') as estimate:
            self.assertIs(partition(choice, row), row)
            self.assertEqual(measure.call_args.args[2], (3,))
            estimate.assert_not_called()

        intervals = np.zeros((hits, 2))
        intervals[40:60, 0] = pooled[40:60]
        intervals[60:, 1] = pooled[60:]
        with patch('photon_partition.photon_numbers', return_value=photons), patch(
            'observable_electron_turns.electron_share', return_value=intervals.sum(1)
        ), patch('observable_electron_turns.estimate', return_value=(intervals, np.array([16., 16.]), [0., 0., 1.])):
            fitted = partition(choice, row)
            self.assertEqual(fitted['count'], 2)
            np.testing.assert_array_equal(fitted['fractions']['prompt'][:40, 1], pooled[:40])
            np.testing.assert_array_equal(fitted['fractions']['prompt'][:, 1:].sum(1), pooled)

    def test_electron_turns_at_the_water_range_boundary(self):
        from material import material
        from observable_electron_turns import kinematics

        limit = material('electron')['maximum_range_mm']
        path = np.array([0., 0., 0., 0., 0., 1., 0., 0., 0.,
                         np.nextafter(limit / 1000., 0.), .83, np.log(.045)])
        rounded = path.copy()
        rounded[9] = np.nextafter(limit / 1000., np.inf)
        self.assertGreater(1000. * rounded[9], limit)
        expected, actual = kinematics('electron', path), kinematics('electron', rounded)
        for before, after in zip(expected, actual, strict=True):
            self.assertTrue(np.isfinite(after).all())
            np.testing.assert_array_equal(after, before)
        rounded[9] *= 1.001
        self.assertIsNone(kinematics('electron', rounded))

    def test_electron_wall_return_keeps_parent_when_columns_move(self):
        from indirect_light import extend
        from light_competition import Template
        from observable_electron_turns import electron_fields

        path = np.zeros(12)
        field = np.array([[1., 2., 3.], [1., 4., 5.]])
        arrivals = np.zeros((2, 2))
        template = Template('scene', field.T / field.sum(0)[:, None], arrivals,
                            field.sum(0), ((1, 2),), np.zeros(2, dtype=int), 2, {},
                            np.arange(3))
        choice = SimpleNamespace(minimum=15.)
        for source, expected in (((1, 2), (1, 2, 3, 4)), ((2,), (2,))):
            row = dict(_template=template, _rates=field, clocks=np.zeros(1), label='scene',
                       _electron_paths=[(source, path)])
            if len(source) == 1:
                row['_wall_direct_geometry'] = {1: ('pion', path)}
            result = dict(neighborhoods=[dict(gate_pmt_support=20.)],
                          fractions={'prompt': np.ones((2, 2)) / 2}, ring_amplitudes=np.ones(5))
            with (
                self.subTest(source=source),
                patch('indirect_light.survey', return_value=(np.arange(2), None)),
                patch('indirect_light.returned', return_value=(np.ones(2), np.zeros(2), np.zeros(2))),
                patch('threshold_light.fit_replacement', side_effect=lambda _, t, g: dict(result, _template=t)),
            ):
                updated = extend(choice, row)
                # Component-transfer fits retain the remapped path but can
                # rebuild the light template without a wall-return flag.
                updated.pop('_wall_return_start')
                updated.pop('_wall_direct_geometry')
                self.assertEqual([columns for _, columns, _ in electron_fields(updated)], [expected])

    def test_ambiguous_one_photon_assignment_is_symmetric(self):
        from photon_partition import allocate

        before = np.array([[.1, .45, .45], [.1, .8, .1], [.2, .4, .4]])
        actual = allocate(before, np.array([1, 1, 2]))
        np.testing.assert_allclose(actual, [[0, .5, .5], [0, 1, 0], [0, .5, .5]])
        permute = [2, 0, 1]
        np.testing.assert_allclose(allocate(before[:, permute], np.array([1, 1, 2])), actual[:, permute])

    def test_reallocation_conserves_charge_and_limits_each_ring_loss(self):
        from photon_partition import review

        charge = np.array([.6, 1.2, 2.1, 4.4])
        before = np.array([[.1, .6, .3], [.2, .3, .5], [.45, .45, .1], [.1, .1, .8]])
        result, report = review(dict(charges=charge, fractions=before))
        self.assertTrue(report["applied"])
        after = result["fractions"]
        np.testing.assert_allclose((charge[:, None] * after).sum(1), charge)
        w = np.minimum(charge, 2.)
        loss = w @ np.maximum(before[:, 1:] - after[:, 1:], 0.)
        self.assertTrue(np.all(loss <= .05 * (w @ before[:, 1:]) + 1.e-12))

    def test_zero_and_nonempty_analytic_fits_never_load_learned_parameters(self):
        fixture = Path(__file__).resolve().parents[1] / "examples/data/wcsim_pion_300mev_event0.npz"
        with ExitStack() as stack, np.load(fixture) as event:
            for name in (
                "wctering.seeding.multiplicity.load_model",
                "calibrated_count_review.read_model",
                "third_retention_calibrated.read_package",
                "charge_adjustment.calibration",
            ):
                stack.enter_context(patch(name, side_effect=AssertionError("learned file accessed")))
            empty = [], [], []
            digits = tuple(event[k] for k in ("raw_pmt_ids", "charges", "times"))
            for method in ("analytic", "analytic_track_evidence"):
                for values in (empty, digits):
                    with self.subTest(method=method, hits=len(values[0])):
                        result, _, audit = fit_hits(
                            *values, incoming_particle="pion", count_method=method,
                            min_track_pmts=15, track_merge_angle_deg=7, pmt_id_space="wcsim",
                        )
                        np.testing.assert_allclose(result["shared_charge_pe"].sum(1), result["charges"])
                        self.assertEqual(audit["partition_method"], "analytic")
                        if len(values[0]):
                            self.assertGreater(result["fractions"].shape[1], 1)
                        else:
                            self.assertEqual(result["fractions"].shape, (0, 1))

    def test_repeated_digit_does_not_supply_a_second_tube(self):
        from wcte.counting import TrackCounting, use_track_counting
        from wctering.seeding.analytic_count import eligible

        rows = 18
        fractions = np.array([np.zeros(rows), np.ones(rows)])
        candidate = dict(axes=[[0., 0., 1.]], vertices=[[0., 0., 0.]], ll=0.,
                         posterior=fractions, labels=np.ones(rows, dtype=int))
        ids = np.repeat(np.arange(9), 2)
        with use_track_counting(TrackCounting(15, 7)):
            self.assertFalse(eligible(candidate, 1, np.arange(9), ids, np.ones(rows)))
            self.assertTrue(eligible(candidate, 1, np.arange(rows), np.arange(rows), np.ones(rows)))

    def test_insufficient_light_accepts_without_the_trained_counter(self):
        with patch("wctering.seeding.multiplicity.load_model", side_effect=AssertionError("used the tree")):
            result, _, audit = fit_hits(np.empty(0, dtype=int), [], [], incoming_particle="pion",
                                      count_method="certified_single", min_track_pmts=15,
                                      track_merge_angle_deg=7)
        self.assertEqual(result["fractions"].shape, (0, 1))
        self.assertEqual(audit["count_route"], dict(method="analytic", reason="insufficient_distinct_pmts"))

    def test_invalid_method_fails_at_the_api(self):
        with self.assertRaisesRegex(ValueError, "partition method"):
            fit_hits([], [], [], incoming_particle="muon", partition_method="unknown")

    def test_analytic_track_evidence_rejects_a_trained_partition(self):
        from wcte.cli import main

        error = "analytic_track_evidence requires the analytic partition"
        with self.assertRaisesRegex(ValueError, error):
            fit_hits([], [], [], incoming_particle="pion", count_method="analytic_track_evidence",
                     partition_method="trained")
        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as exit:
            main(["--input", "event.npz", "--incoming-particle", "pion", "--output", "unused",
                  "--count-method", "analytic_track_evidence", "--partition-method", "trained"])
        self.assertEqual(exit.exception.code, 2)
        self.assertIn(error, stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
