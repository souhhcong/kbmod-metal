"""Tests specific to the Metal backend.

Metal has no double precision type and macOS limits how long a kernel can run, so the Metal search
predicts pixel positions on the host and splits the work into many small dispatches. These tests
check that neither changes the results: they must match the CPU's bit for bit.
"""

import unittest

import numpy as np

import kbmod.search as kb
from kbmod.search import StackSearch, Trajectory

HAS_METAL_GPU = kb.HAS_METAL and kb.kb_has_gpu()


def _make_search(num_times, height, width, times=None, num_bytes=-1, seed=7):
    rng = np.random.default_rng(seed)
    shape = (num_times, height, width)
    sci = rng.normal(0.0, 5.0, shape).astype(np.float32)
    var = rng.uniform(1.0, 40.0, shape).astype(np.float32)
    mask = rng.random(shape) < 0.05
    sci[mask] = np.nan
    var[mask] = np.nan
    psf = np.array([[0.05, 0.1, 0.05], [0.1, 0.4, 0.1], [0.05, 0.1, 0.05]], dtype=np.float32)
    if times is None:
        times = np.sort(rng.uniform(0.0, 20.0, num_times))
        times -= times[0]
    search = StackSearch(list(sci), list(var), [psf] * num_times, list(times), num_bytes, allow_gpu=False)
    search.set_min_lh(-1e30)
    return search


def _sorted_results(search, trjs, on_gpu):
    """Run a search and return a copy of its results in an order that does not depend on ties."""
    search.search_all(trjs, on_gpu)
    return np.sort(search.get_results_view(), order=["y", "x", "vx", "vy", "lh"])


def _velocity_grid(steps, limit=3.0):
    vals = np.linspace(-limit, limit, steps)
    return [Trajectory(vx=vx, vy=vy) for vx in vals for vy in vals]


class TestBackendFlags(unittest.TestCase):
    def test_flags(self):
        self.assertEqual(kb.HAS_GPU, kb.HAS_CUDA or kb.HAS_METAL)
        self.assertFalse(kb.HAS_CUDA and kb.HAS_METAL)
        if kb.kb_has_gpu():
            self.assertTrue(kb.HAS_GPU)


@unittest.skipIf(not HAS_METAL_GPU, "Skipping test (no Metal GPU detected)")
class TestMetalSearch(unittest.TestCase):
    def _assert_matches_cpu(self, search, trjs):
        # Keep every trajectory so that all of the evaluations are compared.
        search.set_results_per_pixel(len(trjs))
        cpu = _sorted_results(search, trjs, False)
        gpu = _sorted_results(search, trjs, True)
        self.assertGreater(np.count_nonzero(cpu["obs_count"]), 0)
        self.assertEqual(len(cpu), len(gpu))
        for name in cpu.dtype.names:
            np.testing.assert_array_equal(cpu[name], gpu[name], err_msg=name)

    def test_matches_cpu_exactly(self):
        # The sixths and halves put many of the positions on (or a rounding error
        # away from) the edge of a pixel, where the double precision arithmetic matters.
        for name, times in (
            ("irregular", None),
            ("sixths", np.arange(12) / 6),
            ("halves", np.arange(12) / 2),
        ):
            for num_bytes in (-1, 1, 2):
                with self.subTest(times=name, num_bytes=num_bytes):
                    search = _make_search(12, 20, 26, times, num_bytes)
                    search.set_start_bounds_x(-4, 30)
                    search.set_start_bounds_y(-4, 24)
                    self._assert_matches_cpu(search, _velocity_grid(7))

    def test_partial_blocks(self):
        # The kernel evaluates trajectories in blocks of 8, so try every size for the last block.
        search = _make_search(12, 20, 26)
        trjs = _velocity_grid(5)
        for count in range(1, 18):
            with self.subTest(count=count):
                self._assert_matches_cpu(search, trjs[:count])

    def test_sigmag_matches_host_version(self):
        for num_bytes in (-1, 1, 2):
            with self.subTest(num_bytes=num_bytes):
                search = _make_search(30, 16, 18, num_bytes=num_bytes)
                search.enable_gpu_sigmag_filter([0.25, 0.75], 0.7413, -1e30)
                trjs = _velocity_grid(3, limit=0.5)
                search.set_results_per_pixel(len(trjs))
                search.search_all(trjs, True)
                results = search.get_all_results()
                self.assertEqual(len(results), 16 * 18 * len(trjs))
                for res in results:
                    host = search.search_linear_trajectory(res.x, res.y, res.vx, res.vy, True)
                    self.assertEqual((res.lh, res.flux, res.obs_count), (host.lh, host.flux, host.obs_count))

    def test_sigmag_with_equal_values(self):
        # Sigma-G clipping sorts the observations by psi / phi. When these are equal, the order
        # decides how the sums of psi and phi round, so the kernel has to order them like the host.
        rng = np.random.default_rng(11)
        num_times, height, width = 60, 12, 14
        shape = (num_times, height, width)
        sci = rng.integers(1, 4, shape).astype(np.float32)
        var = rng.choice(np.array([3.0, 7.0, 11.0, 13.0], dtype=np.float32), shape)
        psf = np.ones((1, 1), dtype=np.float32)
        curve = (sci / var)[:, 0, 0] / (1.0 / var)[:, 0, 0]
        self.assertLess(len(np.unique(curve)), num_times // 2)

        times = list(np.arange(num_times) / 30)
        search = StackSearch(list(sci), list(var), [psf] * num_times, times, -1, allow_gpu=False)
        search.enable_gpu_sigmag_filter([0.25, 0.75], 0.7413, -1e30)
        trjs = _velocity_grid(3, limit=2.0)
        search.set_results_per_pixel(len(trjs))
        search.search_all(trjs, True)
        results = search.get_all_results()
        self.assertEqual(len(results), height * width * len(trjs))
        for res in results:
            host = search.search_linear_trajectory(res.x, res.y, res.vx, res.vy, True)
            self.assertEqual((res.lh, res.flux, res.obs_count), (host.lh, host.flux, host.obs_count))

    def _best_results(self, search, trjs, count, on_gpu):
        """The likelihood and place in the list of the best results of each pixel."""
        place = {(trj.vx, trj.vy): i for i, trj in enumerate(trjs)}
        self.assertEqual(len(place), len(trjs))
        search.set_results_per_pixel(count)
        search.search_all(trjs, on_gpu)
        results = search.get_results_view()
        places = [place[velocity] for velocity in zip(results["vx"].tolist(), results["vy"].tolist())]
        order = np.lexsort((places, -results["lh"], results["x"], results["y"]))
        return results["lh"][order].reshape(-1, count), np.array(places)[order].reshape(-1, count)

    def test_many_trajectories(self):
        # Use more trajectories than fit in one dispatch and keep only the best few, so
        # each dispatch has to merge its results with those of the previous ones. The host also
        # changes the order of the trajectories, but the first ones in the list have to win ties.
        search = _make_search(6, 8, 9)
        trjs = _velocity_grid(95)
        self.assertGreater(len(trjs), 2 * 4096)
        trjs = [trjs[i] for i in np.random.default_rng(5).permutation(len(trjs))]

        every_lh, every_place = self._best_results(search, trjs, len(trjs), False)
        self.assertGreater(np.count_nonzero(every_lh[:, 2] == every_lh[:, 3]), 0)
        for count in (1, 3):
            with self.subTest(results_per_pixel=count):
                lh, place = self._best_results(search, trjs, count, True)
                np.testing.assert_array_equal(lh, every_lh[:, :count])
                np.testing.assert_array_equal(place, every_place[:, :count])

    def test_many_rows(self):
        # A dispatch is limited to 2^26 pixel reads per trajectory, so these bounds need two. The
        # images are in the last rows, which puts part of them on each side of the split.
        num_times, size = 448, 400
        self.assertGreater(size * size * num_times, 2**26)
        split = 2**26 // (size * num_times)
        search = _make_search(num_times, 40, 40, np.arange(num_times) / 448)
        search.set_start_bounds_x(-200, 200)
        search.set_start_bounds_y(20 - split, 20 - split + size)
        self._assert_matches_cpu(search, _velocity_grid(2, limit=5.0))

    def _assert_curves_match_cpu(self, times, trjs):
        # A GPU-resident search reads the curves with a kernel and a normal one reads them on the CPU.
        height, width = 24, 30
        rng = np.random.default_rng(3)
        shape = (len(times), height, width)
        sci = rng.normal(0.0, 5.0, shape).astype(np.float32)
        var = rng.uniform(1.0, 40.0, shape).astype(np.float32)
        sci[rng.random(shape) < 0.05] = np.nan
        psf = np.ones((1, 1), dtype=np.float32)

        host = StackSearch(list(sci), list(var), [psf] * len(times), list(times), -1, allow_gpu=False)
        device = StackSearch(len(times), height, width)
        for i in range(len(times)):
            device.append_layer(sci[i], var[i], psf)
        device.finalize_layers(list(times))

        validity = host.get_pixel_invalidity_reason(trjs)
        self.assertEqual(len(np.unique(validity)), 3)  # Valid, out of bounds, and masked.
        np.testing.assert_array_equal(device.get_pixel_invalidity_reason(trjs), validity)
        np.testing.assert_array_equal(device.get_all_psi_phi_curves(trjs), host.get_all_psi_phi_curves(trjs))

    def test_curves_match_cpu_exactly(self):
        # Include many positions on the edge of a pixel, where one wrong bit changes the result.
        rng = np.random.default_rng(4)
        irregular = np.sort(rng.uniform(0.0, 20.0, 60))
        for name, times in (
            ("irregular", irregular),
            ("sixths", np.arange(60) / 6),
            ("tenths", np.arange(60) / 10),
        ):
            for step in (0.0, 0.25):
                with self.subTest(times=name, step=step):
                    vel = rng.uniform(-6.0, 6.0, (20000, 2))
                    if step > 0.0:
                        vel = np.round(vel / step) * step
                    x, y = rng.integers(-3, 33, 20000), rng.integers(-3, 27, 20000)
                    trjs = [Trajectory(int(a), int(b), c, d) for a, b, (c, d) in zip(x, y, vel)]
                    self._assert_curves_match_cpu(times, trjs)

    def test_many_curves(self):
        # Use more trajectories than are read in one batch (2^24 values).
        num_times, num_trjs = 448, 40000
        self.assertGreater(num_times * num_trjs, 2**24)
        trjs = [
            Trajectory(i % 30, i % 24, (i % 97) / 40.0 - 1.2, (i % 89) / 40.0 - 1.1) for i in range(num_trjs)
        ]
        self._assert_curves_match_cpu(np.arange(num_times) / 30, trjs)

    def test_convolution_matches_cpu_exactly(self):
        rng = np.random.default_rng(1)
        img = rng.normal(0.0, 10.0, (67, 93)).astype(np.float32)
        img[rng.random(img.shape) < 0.1] = np.nan
        for radius in (0, 1, 5, 15):
            with self.subTest(radius=radius):
                psf = rng.random((2 * radius + 1, 2 * radius + 1)).astype(np.float32)
                np.testing.assert_array_equal(
                    kb.convolve_image_gpu(img, psf), kb.convolve_image_cpu(img, psf)
                )

    def test_memory_is_released(self):
        search = _make_search(10, 64, 64)
        search.search_all(_velocity_grid(2), True)  # Loads the kernels.
        before = kb.get_gpu_free_memory()
        search.preload_psi_phi_array()
        self.assertLess(kb.get_gpu_free_memory(), before)
        search.unload_psi_phi_array()
        self.assertEqual(kb.get_gpu_free_memory(), before)

    def test_too_large_allocation(self):
        with self.assertRaisesRegex(RuntimeError, "Unable to allocate GPU memory"):
            StackSearch(448, 100_000, 100_000)


if __name__ == "__main__":
    unittest.main()
