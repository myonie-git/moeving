"""The CPU-side packages import without any optional dependency installed.

Runs the imports in a subprocess where the optional modules are blocked
(``sys.modules[name] = None`` makes ``import name`` raise ImportError), so a
base ``pip install moeving`` keeps working even on a box that has them.
"""

import subprocess
import sys

BLOCKED = ("numba", "torch", "vllm", "matplotlib", "pandas", "scipy", "huggingface_hub")
MODULES = (
    "moeving.evaluator",
    "moeving.optimizer",
    "moeving.runtime",
    "moeving.runtime.replay",
    "moeving.data",
    "moeving.data.pack",
    "moeving.data.fetch",
    "moeving.calib.cli",
    "moeving.calib.compute.campaign",
    "moeving.vllm_ext.names",
    "moeving.vllm_ext.engine",
    "moeving.vllm_ext.mapping_controller",
    "moeving.vllm_ext.static_map_worker",
    "moeving.vllm_ext.workload",
    "moeving.vllm_ext.dbo.external",
    "moeving.vllm_ext.dbo.plan",
    "moeving.vllm_ext.runners.decode_dbo_window",
    "moeving.vllm_ext.analysis.local_validation",
    "moeving.vllm_ext.analysis.dynamic_validation",
    "moeving.vllm_ext.online",
)


def test_cpu_side_imports_without_optional_dependencies():
    script = (
        "import sys\n"
        f"sys.modules.update({{m: None for m in {BLOCKED!r}}})\n"
        f"for m in {MODULES!r}:\n"
        "    __import__(m)\n"
        "from moeving.evaluator import Platform\n"
        "for name in ('a100_sxm_8x', 'rtx3090_pcie_8x', 'wafer_4x4_16'):\n"
        "    Platform.load(name)\n"
        "print('ok')\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("ok")
