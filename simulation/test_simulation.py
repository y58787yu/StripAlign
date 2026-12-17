"""Self-contained numerical tests, with optional Geant4 smoke runs."""

import csv
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

from . import collection, electronics, field, geometry, run, spectrum


class SimulationTest(unittest.TestCase):
    def test_survey_and_rotation(self):
        for i in range(100):
            true, survey = geometry.geometry(i)
            dz = np.diff(true["centers_mm"][:, 2])
            self.assertTrue((dz > 0).all())
            np.testing.assert_array_equal(true["measured_axis"], np.arange(12) % 2)
            np.testing.assert_array_equal(survey["centers_mm"], geometry.nominal()["centers_mm"])
        with tempfile.TemporaryDirectory() as work:
            p = Path(work) / "geometry.csv"
            geometry.write_geometry(p, geometry.nominal())
            values = np.loadtxt(p, skiprows=1, delimiter=",")
            np.testing.assert_allclose(values[:, 4], np.pi / 2 * (np.arange(12) % 2))
            np.testing.assert_allclose(values[:, 5:], 0.0, atol=1e-14)

    def test_run_options(self):
        parser = run.argument_parser()
        args = ["--executable", "alignment_truth", "--out", "sample"]
        self.assertEqual(
            set(vars(parser.parse_args(args))),
            {
                "executable",
                "out",
                "case",
                "events",
                "seed",
                "collection_seed",
                "focus_deg",
                "spectrum",
                "use_chip_gains",
                "save_implants",
            },
        )
        self.assertEqual(list(spectrum.REFERENCES), ["bess"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args([*args, "--unexpected-material", "1"])

    def test_momentum(self):
        source = Path(__file__).parent / "config/example_flux.csv"
        bins = spectrum.prepare(source)
        np.testing.assert_allclose(bins[0], [1.0, 2.0, 9.0, 5 / 9])
        self.assertRaises(ValueError, spectrum.prepare, source, "bess")
        self.assertRaises(ValueError, spectrum.validate, [[1, 3, 1, 0.5], [2, 4, 1, 0.5]])
        self.assertRaises(ValueError, spectrum.validate, [[1, 3, 1, 1.1]])

    def test_integration_gate(self):
        row = {
            "pre_time_ns": 0.0,
            "post_time_ns": 2.0,
            "edep_mev": 0.01,
            "pre_local_x_mm": 0.0,
            "post_local_x_mm": 0.004,
            "pre_local_y_mm": 0.0,
            "post_local_y_mm": 0.0,
            "pre_local_z_mm": 0.0,
            "post_local_z_mm": 0.0,
        }
        rng = np.random.default_rng(17)
        self.assertIsNone(collection.step_points(row, 2.0, rng))
        points = collection.step_points(row, 1.0, rng)
        np.testing.assert_allclose(points[:, 0], [0.003])
        expected = 0.005 * 1e6 / collection.PAIR_ENERGY_EV
        self.assertAlmostEqual(
            points[:, 2].sum(),
            np.random.default_rng(17).normal(expected, np.sqrt(collection.FANO_FACTOR * expected)),
        )
        row.update(pre_time_ns=6500.0, post_time_ns=6500.0)
        self.assertIsNone(collection.step_points(row, 0.0, rng))

    def test_absorption(self):
        # Coarse grid keeps the unit test small. Production uses the default grid.
        grid = field.solve(field.FieldConfig(target_du_um=2.0, target_ds_um=4.0))
        charge = np.zeros(767)
        budget = grid.collect_points(
            charge, np.array([-0.121, 0.121]), np.zeros(2), np.full(2, 1000.0)
        )
        self.assertAlmostEqual(budget[0], budget[1:].sum(), places=6)
        np.testing.assert_allclose(charge, charge[::-1], rtol=1e-9, atol=1e-8)
        self.assertGreater(charge[382], 900.0)
        edge = np.zeros(767)
        lost = grid.collect_points(edge, 47.2, 0.0, 1000.0)[3]
        self.assertGreater(lost, 990.0)

    def test_strip_sharing_and_driver(self):
        w = electronics.shaped_transfer()
        np.testing.assert_allclose(w, w[::-1, ::-1], atol=1e-10, rtol=0)
        self.assertAlmostEqual(w[191, 383], w[192, 383], places=10)
        self.assertGreater(w[191, 383], w[190, 383])
        self.assertEqual(electronics.driver()[64, 63], 0.0)
        self.assertGreater(abs(electronics.driver()[63, 62]), 1e-4)
        charges = np.zeros((1, 12, 767))
        charges[:, 0, 382] = 1e4
        observed = electronics.noiseless_adc(charges)
        self.assertEqual(observed.shape, (1, 12, 384))
        self.assertEqual(np.argmax(observed[0, 0]), 191)
        self.assertTrue((observed[:, 1:] == 0.0).all())
        doubled = electronics.noiseless_adc(charges, np.full((12, 6), 2.0))
        np.testing.assert_allclose(doubled, 2 * observed)
        self.assertEqual(electronics.chip_gains().shape, (12, 6))

    def test_missing_hits_are_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "events.csv").write_text(
                "event_id,trigger_coincidence,sampling_weight,trigger_window_start_ns\n"
                "1,0,1,-1\n2,1,1,0\n3,1,2,0\n",
                encoding="ascii",
            )
            (work / "steps.csv").write_text(
                "event_id,plane,pre_time_ns,post_time_ns,edep_mev,"
                "pre_local_x_mm,post_local_x_mm,pre_local_y_mm,post_local_y_mm,"
                "pre_local_z_mm,post_local_z_mm\n2,1,1,2,0.08,0,0,0,0,0,0\n",
                encoding="ascii",
            )
            (work / "crossings.csv").write_text(
                "event_id,plane,local_x_mm,world_x_mm,world_y_mm,world_z_mm\n2,1,0,2,0,5\n",
                encoding="ascii",
            )
            with (work / "geometry_truth.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["plane", "x_mm", "y_mm", "z_mm"]
                    + [f"r{i}{j}" for i in range(3) for j in range(3)]
                )
                for i, center in enumerate(geometry.nominal()["centers_mm"]):
                    rotation = geometry.QUARTER_TURN if i % 2 else np.eye(3)
                    writer.writerow([i, *center, *rotation.ravel()])
            grid = field.solve(field.FieldConfig(target_du_um=3.0, target_ds_um=5.0))
            out = work / "out"
            self.assertEqual(run.convert(work, out, 7, field=grid), 2)
            with (
                np.load(out / "signal.npz") as sig,
                np.load(out / "truth.npz") as truth,
            ):
                self.assertEqual(set(sig.files), {"signal_adc", "event_id", "sampling_weight"})
                np.testing.assert_array_equal(sig["event_id"], [2, 3])
                np.testing.assert_array_equal(sig["sampling_weight"], [1, 2])
                self.assertTrue((sig["signal_adc"][1] == 0).all())
                self.assertTrue(np.isnan(truth["true_measured_u_mm"][1]).all())
                self.assertEqual(truth["truth_valid"].sum(), 1)
                np.testing.assert_allclose(truth["rotations"][1], np.eye(3), atol=1e-15)

    @unittest.skipUnless(
        os.getenv("STRIPALIGN_GEANT4"),
        "Set STRIPALIGN_GEANT4 to the transport executable",
    )
    def test_geant4(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "telescope run"
            info = run.run(
                os.environ["STRIPALIGN_GEANT4"],
                out,
                events=128,
                case=0,
                seed=4100,
            )
            self.assertGreater(info["triggers"], 0)
            self.assertEqual(info["setup"], "empty")
            report = json.loads(
                (out / "transport/transport_summary.json").read_text(encoding="utf8")
            )
            self.assertEqual(report["active_silicon_planes"], 12)
            self.assertEqual(report["lower_Pb_mm"], 450)
            self.assertLess(report["upper_trigger_z_mm"], 0)
            self.assertGreater(
                report["lower_trigger_z_mm"],
                report["lower_absorber_start_z_mm"] + report["lower_Pb_mm"],
            )
            with (
                np.load(out / "signal.npz") as sig,
                np.load(out / "truth.npz") as truth,
                np.load(out / "reference.npz") as reference,
            ):
                self.assertEqual(sig["signal_adc"].shape, (info["triggers"], 12, 384))
                self.assertTrue(np.isfinite(sig["signal_adc"]).all())
                self.assertGreater(sig["signal_adc"].max(), 0)
                np.testing.assert_array_equal(sig["event_id"], truth["event_id"])
                generated, nominal = geometry.geometry(0)
                for key in ("centers_mm", "rotations", "measured_axis"):
                    np.testing.assert_allclose(truth[key], generated[key], atol=1e-13)
                    np.testing.assert_array_equal(reference[key], nominal[key])


if __name__ == "__main__":
    unittest.main()
