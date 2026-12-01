"""
profiles.py - alternative parameter sets ("profiles") for config.py.

A profile replaces some values of config.py. It is chosen BEFORE the simulator
loads, with an environment variable, because several modules read config
values when they are imported:

    ROBOARM_PROFILE=ur10e python main.py --human random --policy replan --plan --run
    ROBOARM_PROFILE=ur10e python human_benchmark.py --runs 10

Without ROBOARM_PROFILE (or with "default") config.py is used unchanged.

UR10e profile
-------------
The planar arm is the UR10e's shoulder - elbow - wrist 1 chain. These three
joints have parallel axes, so with the base (joint 1) and wrist 2 (joint 5)
held fixed they move the arm in one vertical plane. Wrist 3 (joint 6) only
spins the tool about its own axis. See ur10e.py for the 6-joint conversion.

Robot values FROM THE MANUFACTURER (standard DH parameters, table "UR10e/UR12e"):
  Universal Robots, "DH Parameters for calculations of kinematics and dynamics",
  https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/
  (page "Last modified on Oct 04, 2018", read 2026-12-01)
      d1 = 0.1807    a2 = -0.6127    a3 = -0.57155
      d4 = 0.17415   d5 = 0.11985    d6 = 0.11655     (metres)
  -> link 1 = |a2|, link 2 = |a3|, link 3 = d6 with a sideways wrist step d5
     (WRIST_OFFSET); shoulder height = mount height + d1; d4 is the constant
     sideways distance between the arm's plane and the base axis (not needed in 2D).

Everything else is an ASSUMPTION for the lab, to be checked:
  mount height, link thickness (capsule radii), joint limits used in 2D,
  gripper size, box size, table positions, scene size.

NOT rescaled on purpose: the person (a real worker is still ~1.8 m tall and
walks at up to ~1.4 m/s) and the safety separations (they depend on the
person's speed and the robot's reaction time, not on the arm's size).
"""

UR10E_DH = {   # standard DH, UR10e/UR12e table (source above); a, d in metres, alpha in rad
    "a": (0.0, -0.6127, -0.57155, 0.0, 0.0, 0.0),
    "d": (0.1807, 0.0, 0.0, 0.17415, 0.11985, 0.11655),
    "alpha_halfpi": (1, 0, 0, 1, -1, 0),       # alpha_i = value * pi/2
}

UR10E_MOUNT_HEIGHT = 0.75      # ASSUMPTION: robot base on a 0.75 m stand

UR10E = {
    # --- view and scene (assumptions: a lab cell about 3.6 m wide, 2.8 m high)
    "VIEW_X_RANGE": (-1.8, 1.8),
    "VIEW_Y_BOTTOM": -0.12,
    "CEILING_Y": 2.8,
    "OBSTACLES": [],                           # empty cell; add pillars here or use a layout CSV
    "REGENERATE_JITTER_X": 0.12,
    "REGENERATE_JITTER_Y": 0.12,
    # --- the arm (lengths from the UR DH table)
    "ROBOT_BASE": (0.0, UR10E_MOUNT_HEIGHT + UR10E_DH["d"][0]),
    "LINK_LENGTHS": [abs(UR10E_DH["a"][1]), abs(UR10E_DH["a"][2]), UR10E_DH["d"][5]],
    "WRIST_OFFSET": -UR10E_DH["d"][4],         # sign: see ur10e.py (checked against the DH model in tests)
    "LINK_RADII": [0.075, 0.065, 0.09],        # ASSUMPTION: housings ~0.15 m wide; the last one covers the wrist dog-leg
    # 2D range used for planning (UR allows +-360). The elbow is kept on ONE side
    # (2D -160..-5 deg = UR elbow +5..+160 deg, the home posture): the planner can
    # never pick the mirrored posture, so the arm never stretches straight and
    # flips its elbow between stations (a large sweeping motion on the real robot).
    "JOINT_LIMITS_DEG": [(-30.0, 210.0), (-160.0, -5.0), (-180.0, 180.0)],
    "HOME_CONFIG_DEG": [90.0, -100.0, -80.0],  # arm up, forearm folded forward, tool down
    "LINK_LENGTH_SLIDER_RANGE": (0.3, 0.8),
    "PEDESTAL_HALF_WIDTH": 0.15,               # ASSUMPTION: stand 0.30 m wide
    # --- gripper (ASSUMPTION: a parallel gripper plus coupling, ~0.2 m from flange to the grip point;
    #     shorter than that and the wrist touches the box when picking from above)
    "TCP_OFFSET": 0.20,
    "FINGER_LENGTH": 0.24,
    "FINGER_RADIUS": 0.012,
    "PALM_RADIUS": 0.03,
    "FINGER_OPEN": 0.085,
    "FINGER_CLEARANCE": 0.005,
    # --- task (ASSUMPTION: two benches on the SAME side of the robot, tops at mount height:
    #     A = pick, close to the robot (e.g. the board stack); B = place, further out (e.g. the wall).
    #     With one bench on each side the planar arm (base joint fixed) must mirror its elbow
    #     posture to reach the far side, and the one-sided posture hits bench A there.)
    "OBJECT_SIZE": (0.12, 0.12),
    "OBJECT_REST_GAP": 0.01,
    "STATIONS": {
        "A": {"x": 0.5, "table": (0.35, 0.65), "top": 0.75},
        "B": {"x": 0.9, "table": (0.75, 1.05), "top": 0.75},
    },
    "APPROACH_HEIGHT": 0.12,
    "CARTESIAN_STEP": 0.01,
    # --- planning resolution, scaled to the smaller arm (m)
    "COLLISION_STEP": 0.01,
    "PLANNING_MARGIN": 0.02,
    "SAFETY_MARGIN": 0.005,
    # --- the person: same size and speeds; only the walking region moves next to the stations
    #     (it now covers both benches; see docs/ursim_ur10e.md, Known limits)
    "HUMAN_REGION": (0.35, 1.5),
}

PROFILES = {"default": {}, "ur10e": UR10E}


def apply(namespace, name):
    """Overwrite config values in `namespace` (config.py's globals) with profile `name`."""
    if name not in PROFILES:
        raise ValueError(f"unknown ROBOARM_PROFILE {name!r}; use one of {sorted(PROFILES)}")
    values = PROFILES[name]
    unknown = sorted(k for k in values if k not in namespace)
    if unknown:
        raise KeyError(f"profile {name!r} sets values that config.py does not have: {unknown}")
    namespace.update(values)
    namespace["PROFILE"] = name
