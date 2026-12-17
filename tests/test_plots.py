"""Optional Matplotlib tests. All inputs are generated in memory."""

import unittest
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path

import numpy as np


@unittest.skipUnless(find_spec("matplotlib"), "Plot examples need Matplotlib")
class PlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = Path(__file__).resolve().parents[1] / "examples" / "plot_results.py"
        spec = spec_from_file_location("plot_results", script)
        cls.plots = module_from_spec(spec)
        spec.loader.exec_module(cls.plots)

    def test_render_without_files(self):
        figures = self.plots.synthetic_figures()
        expected = {"mc": 4, "gaps": 1}
        self.assertEqual(set(figures), set(expected))
        for key, figure in figures.items():
            self.assertEqual(len(figure.axes), expected[key])
            stream = BytesIO()
            figure.savefig(stream, format="pdf")
            self.assertTrue(stream.getvalue().startswith(b"%PDF"))

    def test_gap_rms_and_bootstrap(self):
        errors = np.arange(18).reshape(3, 6)
        figure = self.plots.plot_gaps({"Method": errors}, draws=20, seed=42)
        line, _, (bars,) = figure.axes[0].containers[0].lines
        np.testing.assert_array_equal(line.get_xdata(), np.arange(1, 7))
        np.testing.assert_allclose(line.get_ydata(), np.sqrt((errors**2).mean(axis=0)))
        indices = np.random.default_rng(42).integers(3, size=(20, 3))
        se = np.sqrt((errors[indices] ** 2).mean(axis=1)).std(axis=0, ddof=1)
        segments = np.asarray(bars.get_segments())
        np.testing.assert_allclose(segments[:, 1, 1] - segments[:, 0, 1], 2 * se)

    def test_incomplete_plane_sample(self):
        observed = np.ones((3, 4, 12))
        observed[1:, :, 0] = np.nan
        with self.assertRaises(ValueError):
            self.plots._containment(observed)

    def test_long_method_names_fit_each_panel(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.legend import Legend

        rng = np.random.default_rng(123)
        samples = {
            name: dict(
                included_um=rng.normal(0, 38, 5000),
                loo_um=rng.normal(0, 51, 5000),
                single_error_um=rng.normal(0, 38, (4, 100, 12)),
                transverse_mm=rng.normal(0, 1, (4, 12)),
            )
            for name in ("Conventional correction", "Single-strip correction")
        }
        figure = self.plots.plot_mc(samples, draws=20)
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        boxes = []
        for panel in figure.axes[:2]:
            legends = panel.findobj(Legend)
            self.assertEqual(len(legends), 2)
            boxes.extend(legend.get_window_extent(canvas.get_renderer()) for legend in legends)
        boxes.sort(key=lambda box: box.x0)
        self.assertGreaterEqual(boxes[0].x0, 0)
        self.assertLessEqual(boxes[-1].x1, figure.bbox.width)
        for i in range(len(boxes) - 1):
            self.assertLess(boxes[i].x1, boxes[i + 1].x0)
