"""Replay the original BoT-SORT N and G foundations under strict W0."""

from contextlib import contextmanager
from hashlib import sha256
import inspect
from pathlib import Path
import sys
import textwrap


METHOD = "native_botsort"
NATIVE_RUNNER_SHA256 = "980511f38e2934b18c0eb20791cc08e2e93e1ecd968c5536d01ea3dd83b5b388"
MODES = ("off", "W0", "shadow", "force_reject")


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one archived hook: {before.splitlines()[0]}")
    return source.replace(before, after, 1)


@contextmanager
def strict_w0():
    """Use W0 for both no-commit controls, with accurate audit labels and no RGB extraction."""
    from tools.research.wem_r41 import batch

    batch.legacy_imports()
    from tools.research.wem_r41 import online

    prior_policy = online.SHADOW_POLICY
    prior_modes = online.RGB_MODES
    prior_audit = online.ClosedLoop._audit_frame
    audit_source = textwrap.dedent(inspect.getsource(prior_audit))
    audit_source = replace_once(audit_source, '"read_only_W3"', '"read_only_" + self.policy')
    audit_functions = {}
    exec(compile(audit_source, online.__file__, "exec"), vars(online), audit_functions)
    online.SHADOW_POLICY = "W0"
    online.RGB_MODES = frozenset()
    online.ClosedLoop._audit_frame = audit_functions["_audit_frame"]
    try:
        yield
    finally:
        online.ClosedLoop._audit_frame = prior_audit
        online.RGB_MODES = prior_modes
        online.SHADOW_POLICY = prior_policy


def patched_runner(runner):
    """Keep the pinned native update and add only the historical G camera and low-pass guard."""
    raw = runner.read_bytes()
    if sha256(raw).hexdigest() != NATIVE_RUNNER_SHA256:
        raise ValueError(f"Archived native W0 runner differs: {runner}")
    source = raw.decode("utf-8")
    source = replace_once(source, "        class Tracker(prior_tracker):\n",
                          "        bases = (LowMatchGuard, prior_tracker) if adaptive else (prior_tracker,)\n"
                          "        class Tracker(*bases):\n")
    source = replace_once(
        source,
        "    from experiments.vttiny_gmc.round3_joint.camera import WarpCamera\n",
        "    from experiments.vttiny_gmc.round3_joint.camera import WarpCamera\n"
        "    from experiments.vttiny_gmc.native_botsort_gmc_0030_fp_v1.guard import LowMatchGuard, capture_priors\n"
        "    import numpy as np\n"
        "    adaptive = _r5_role == 'G'\n"
        "    camera_name = 'adaptive_gmc' if adaptive else 'native'\n",
    )
    source = replace_once(
        source,
        '                   module_B=False, adaptive_camera=False, geometry_protection=False, formal_weak_update=mode == "W0",\n',
        '                   role=_r5_role, camera=camera_name, module_B=False, adaptive_camera=adaptive,\n'
        '                   geometry_protection=adaptive, dual_low=adaptive, case_policy="dual_low" if adaptive else None,\n'
        '                   long_gap_reconnect=False, formal_weak_update=mode == "W0",\n'
        '                   r5_adapter_sha256=_r5_adapter_sha256,\n',
    )
    source = replace_once(
        source,
        '                self.joint_dual_low = self.matched_camera = False\n'
        '                self.camera = WarpCamera(settings, "native", self.seq, protocol, self.cmc.apply, None,\n',
        '                self.joint_dual_low = adaptive\n'
        '                self.matched_camera = self.capture_trace = False\n'
        '                self.case_policy = "dual_low" if adaptive else None\n'
        '                self.camera = WarpCamera(settings, camera_name, self.seq, protocol, self.cmc.apply, None,\n',
    )
    source = replace_once(
        source,
        '                self.joint_native_warp, used, self.joint_backup_warp, _ = self.camera.apply(\n'
        '                    image, detections, self.frame_count)\n'
        '                return used\n',
        '                self.joint_native_warp, used, self.joint_backup_warp, record = self.camera.apply(\n'
        '                    image, detections, self.frame_count)\n'
        '                self.matched_camera = (adaptive and record["choice"] == "lightglue"\n'
        '                                       and not np.array_equal(used, self.joint_backup_warp))\n'
        '                if self.matched_camera:\n'
        '                    capture_priors(self, used, self.joint_backup_warp)\n'
        '                return used\n',
    )
    return source


def predict(source, bundle_path, role, mode, sequences, output, native_runner_path):
    """Run one arm from an isolated prediction worker."""
    sequences = tuple(sequences)
    if role not in ("N", "G") or mode not in MODES:
        raise ValueError(f"Unknown native R5 arm: {role}/{mode}")
    if not sequences or len(sequences) != len(set(sequences)):
        raise ValueError("Empty or duplicate R5 sequence selection")
    runner = Path(native_runner_path).resolve()
    namespace = {
        "__name__": "_r5_pinned_native_runner",
        "__file__": str(runner),
        "_r5_role": role,
        "_r5_adapter_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    exec(compile(patched_runner(runner), str(runner), "exec"), namespace)
    source = Path(source).resolve()
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    with strict_w0():
        return namespace["predict"](source, Path(bundle_path), mode, sequences, Path(output))
