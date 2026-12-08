"""Central configuration. Every tunable number lives here so it can be reported in your paper."""
from dataclasses import dataclass, field, replace
import numpy as np

# Landmark status codes (per landmark and per angle)
MEASURED, PREDICTED, UNRELIABLE = 0, 1, 2

# MediaPipe BlazePose 33-landmark indices: (a, vertex, b) -> angle at vertex
ANGLE_DEFS = {
    "left_elbow":     (11, 13, 15),
    "right_elbow":    (12, 14, 16),
    "left_shoulder":  (13, 11, 23),
    "right_shoulder": (14, 12, 24),
    "left_hip":       (11, 23, 25),
    "right_hip":      (12, 24, 26),
    "left_knee":      (23, 25, 27),
    "right_knee":     (24, 26, 28),
    "left_ankle":     (25, 27, 31),
    "right_ankle":    (26, 28, 32),
    "left_neck":      (7, 11, 23),    # ear-shoulder-hip: head lift / neck extension (cobra, bridge, fish...)
    "right_neck":     (8, 12, 24),
}
ANGLE_NAMES = list(ANGLE_DEFS)

# Skeleton lines for the overlay
CONNECTIONS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
               (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)]


@dataclass
class Config:
    # --- landmark confidence gating ---
    conf_field: str = "visibility"   # "visibility" | "presence" | "min"  (document this in your paper)
    tau: float = 0.5                 # confidence >= tau -> trusted measurement
    soft_tau: float = 0.2            # tau > conf >= soft_tau -> used, but with inflated noise and flagged low-confidence
    soft_power: float = 2.0          # measurement variance scales by (tau/conf)**soft_power
    # --- Kalman (constant velocity), world coordinates in metres ---
    max_gap_s: float = 0.5           # predict at most this long, then flag UNRELIABLE
    sigma_a: float = 3.0             # process noise: acceleration std (m/s^2)
    sigma_z: float = 0.03            # measurement noise std (m)
    vel_decay: float = 0.85          # velocity damping per frame while predicting (limits drift)
    # --- DTW ---
    dtw_band: float = 0.35           # Sakoe-Chiba band radius as a fraction of sequence length
    predicted_weight: float = 0.5    # trust given to predicted angle samples in the DTW cost
    missing_penalty: float = 15.0    # local cost (deg) when no joint is comparable
    step_penalty: float = 0.5        # extra DTW cost (deg) for non-diagonal steps; stops aimless warping on flat/static data
    joint_weights: dict = field(default_factory=lambda: {"left_ankle": 0.5, "right_ankle": 0.5})  # foot landmarks are jittery
    # --- scoring ---
    tol_deg: float = 8.0             # deviations below this are "ok"
    max_dev_deg: float = 45.0        # deviation at which a joint score reaches 0
    minor_deg: float = 18.0
    moderate_deg: float = 30.0
    n_phases: int = 4
    min_coverage: float = 0.5        # fraction of aligned samples that must be usable
    view_disagree_deg: float = 15.0  # if reliable views differ by more than this for a joint, flag it instead of trusting the average
    min_joints_frac: float = 0.6     # overall score is withheld if fewer than this fraction of joints are scoreable
    static_std_deg: float = 6.0      # reference with mean joint std below this is treated as a static hold
    uncertain_frac: float = 0.3      # if more than this fraction is predicted, mark feedback "low confidence"

    active_joints: tuple = None      # None = all joints. Set per asana (see ASANA_PROFILES)

    def active_names(self):
        return [n for n in ANGLE_NAMES if self.active_joints is None or n in self.active_joints]

    def weights_array(self):
        """Per-joint weight; joints outside the asana profile get 0 (ignored by DTW and scoring)."""
        act = set(self.active_names())
        return np.array([self.joint_weights.get(n, 1.0) if n in act else 0.0 for n in ANGLE_NAMES], float)


_ARMS = ("left_elbow", "right_elbow", "left_shoulder", "right_shoulder")
_LEGS = ("left_hip", "right_hip", "left_knee", "right_knee")
_FEET = ("left_ankle", "right_ankle")
_NECK = ("left_neck", "right_neck")

# Joints chosen a priori from the biomechanics of each asana - NOT from which joints happen to be visible.
# These are sensible defaults: have your yoga instructor / guide review them and cite that in your report.
ASANA_PROFILES = {
    "bhujangasana":       _ARMS + ("left_hip", "right_hip") + _NECK,
    "tadasana":           _ARMS + _LEGS + _FEET + _NECK,
    "vajrasana":          _ARMS + _LEGS + _NECK,
    "marjariasana":       _ARMS + _LEGS + _NECK,
    "parvatasana":        _ARMS + _LEGS,
    "sarvangasana":       _ARMS + _LEGS + _NECK,
    "viparita":           _ARMS + _LEGS + _NECK,
    "anantasana":         _ARMS + _LEGS,
    "ardhakati":          _ARMS + _LEGS,
    "kati":               _ARMS + _LEGS,
}


def config_for_exercise(name, base=None):
    """Return a Config whose active joints match the asana (substring match on the exercise name)."""
    base = base or Config()
    key = name.lower().replace(" ", "").replace("_", "").replace("-", "")
    for k, joints in ASANA_PROFILES.items():
        if k in key:
            return replace(base, active_joints=tuple(joints))
    return replace(base, active_joints=None)
