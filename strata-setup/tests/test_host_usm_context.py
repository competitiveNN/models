"""Regression guard for the dual-B580 cross-device host-USM abort.

The abort
---------
    Abort was called at 308 line in file: .../opencl/.../enqueue_svm.h  (SIGABRT)

Two independent causes, both guarded here:

1. Missing runtime libraries. The SYCL shim prefers the Level Zero backend and
   falls back to OpenCL when it is unavailable. Level Zero needs
   /opt/intel/oneapi/umf/1.2/lib on LD_LIBRARY_PATH; without it only the OpenCL
   backend is visible and device 1 dies in the OpenCL SVM queue.

2. Host USM bound to one device's context. On the OpenCL backend, a host
   pointer allocated in device 0's context aborts the moment device 1's queue
   touches it. Level Zero tolerates it; OpenCL does not. strata::sy::host_ctx()
   allocates host staging in a context spanning every GPU, which both backends
   accept.

Measured on the dual-B580 host (Core Ultra 7 265KF):
    level-zero   per-device-ctx host: OK   shared-ctx host: OK
    opencl       per-device-ctx host: ABORT shared-ctx host: OK
"""

import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHIM = ROOT / "strata-src/engine/src/q4lite/sycl/port/sycl/sycl_compat/cuda_runtime.h"
BINARY = ROOT / "strata-src/build-q4lite-sycl-2xb580/strata-q4-lite"
ONEAPI = Path("/opt/intel/oneapi")
RUNTIME_LIBS = [
    "/opt/intel/oneapi/redist/lib",
    "/opt/intel/oneapi/umf/1.2/lib",
    "/opt/intel/oneapi/compiler/2026.2/lib",
]


def _gpu_count() -> int:
    try:
        return len([d for d in Path("/dev/dri").glob("renderD*") if d.exists()])
    except OSError:
        return 0


class TestHostStagingSharesOneContext(unittest.TestCase):
    def test_shim_defines_shared_host_context(self):
        text = SHIM.read_text()
        self.assertIn("host_ctx()", text, "shared multi-device context helper was removed")
        self.assertIn("new sycl::context(ds)", text)

    def test_host_alloc_and_free_use_shared_context(self):
        text = SHIM.read_text()
        self.assertNotIn(
            "aligned_alloc_host(65536, n ? n : 1, strata::sy::dev_state().ctx)",
            text,
            "cudaHostAlloc regressed to a single-device context",
        )
        for call in (
            "aligned_alloc_host(65536, n ? n : 1, strata::sy::host_ctx())",
            "sycl::free(p, strata::sy::host_ctx())",
            "aligned_alloc_host(4096, kStageBlock, host_ctx())",
        ):
            self.assertIn(call, text, f"missing shared-context call: {call}")


class TestRuntimeLibraryPath(unittest.TestCase):
    """The Level Zero adapter needs umf on LD_LIBRARY_PATH."""

    def test_umf_runtime_is_present(self):
        self.assertTrue(
            (ONEAPI / "umf/1.2/lib").is_dir(),
            "oneAPI umf runtime missing; the Level Zero adapter cannot load",
        )

    def test_docs_state_the_runtime_path(self):
        doc = (ROOT / "docs/QWEN4_35B_B580_RESULTS.md").read_text()
        self.assertIn("/opt/intel/oneapi/umf/1.2/lib", doc)
        self.assertIn("LD_LIBRARY_PATH", doc)

    def test_launch_script_sets_the_runtime_path(self):
        script = ROOT / "run-qwen4-35b-2gpu.sh"
        if not script.is_file():
            self.skipTest("run-qwen4-35b-2gpu.sh not present")
        text = script.read_text()
        self.assertIn("/opt/intel/oneapi/umf/1.2/lib", text)
        self.assertIn("LD_LIBRARY_PATH", text)


class TestCrossDeviceExchangeDoesNotAbort(unittest.TestCase):
    """Live check: the TP all-reduce copy sequence on both cards."""

    def _run_bench(self, env_extra: dict) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env.setdefault("ZE_FLAT_DEVICE_HIERARCHY", "FLAT")
        env.update(env_extra)
        return subprocess.run(
            [str(BINARY), "--pcie-bench", "8", "3"],
            capture_output=True,
            text=True,
            timeout=300,
            env=env,
            check=False,
        )

    def test_exchange_runs_with_level_zero_path(self):
        if not BINARY.is_file():
            self.skipTest("built strata-q4-lite not available")
        if os.environ.get("SKIP_GPU_TESTS"):
            self.skipTest("SKIP_GPU_TESTS set")
        if _gpu_count() < 2:
            self.skipTest("fewer than 2 render nodes")
        r = self._run_bench({"LD_LIBRARY_PATH": ":".join(RUNTIME_LIBS)})
        self.assertNotIn("Abort was called", r.stdout + r.stderr, "cross-device exchange aborted")
        self.assertIn("pcie exchange", r.stdout)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])

    def test_exchange_runs_on_the_opencl_fallback(self):
        """No umf -> OpenCL backend. The shared host context must carry it."""
        if not BINARY.is_file():
            self.skipTest("built strata-q4-lite not available")
        if os.environ.get("SKIP_GPU_TESTS"):
            self.skipTest("SKIP_GPU_TESTS set")
        if _gpu_count() < 2:
            self.skipTest("fewer than 2 render nodes")
        r = self._run_bench({"LD_LIBRARY_PATH": "/opt/intel/oneapi/redist/lib"})
        self.assertNotIn("Abort was called", r.stdout + r.stderr, "OpenCL fallback aborted")
        self.assertIn("pcie exchange", r.stdout)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])


if __name__ == "__main__":
    unittest.main()
