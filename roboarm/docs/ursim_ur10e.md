# From the 2D planner to a UR10e in URSim

This guide connects the planar planner (UR10e profile) to **URSim**, Universal
Robots' offline simulator, through the `ur_rtde` Python library.

- **Nothing here is for the real robot.** Using the lab's UR10e needs the lab's own procedure (see the last section).
- Every step marked **⚠️ check** could not be confirmed in official documentation when this guide was written (2026-12-01).
- **✅ Tested 2026-12-09** on an Apple Silicon Mac (Docker Desktop 29.10, URSim image `latest` = PolyScope 5.26.3, also 5.21.3, `ur_rtde` 1.6.6 on Python 3.14): the whole guide works end to end. The ✅ notes below give what the test showed. The short version is [Quick start (tested)](#quick-start-tested).
- **✅ Also tested 2026-12-09 on Windows** (Docker Desktop, URSim 5.21.3 started with `ROBOT_MODEL=UR10`, `ur_rtde` 1.6.6): the full `ur10e_send.py` pick-and-place ran 65 moves in 64 s at 0.10 rad/s with no protective stops or safety violations. One run lost the connection near the end, possibly because of Docker on Windows; the next run was clean (see [Troubleshooting](#troubleshooting)). On Windows too, a fresh URSim needs **Confirm Safety Configuration** once before it accepts control.

## Quick start (tested)

```bash
# 1. simulator, as a UR10e (write UR10, not UR10e)
docker run --rm -dit --name ursim --platform linux/amd64 -e ROBOT_MODEL=UR10 \
  -p 5900:5900 -p 6080:6080 -p 29999:29999 -p 30001-30004:30001-30004 \
  universalrobots/ursim_e-series
```

2. Open http://localhost:6080/vnc.html, click **Connect**, then click **Confirm Safety Configuration** in the dialog. Without that click, motions fail (see [Troubleshooting](#troubleshooting)).
3. Power on and release the brakes: the red button at the bottom left, then **ON**, then **START**. Or use the Dashboard server:
   ```bash
   (echo "power on"; sleep 8; echo "brake release"; sleep 8) | nc localhost 29999
   ```
4. From `roboarm/`, in an environment with `ur_rtde`:
   ```bash
   python ur10e_send.py --host 127.0.0.1 --to-start --execute   # type yes
   python ur10e_send.py --host 127.0.0.1 --execute              # type yes: about 70 s
   ```
5. Stop the simulator with `docker stop ursim` (`--rm` deletes the container). Every new start needs steps 2–3 again.

## 0. What you get

```
2D planner (RRT-Connect, UR10e profile) -> ur10e.path_to_ur -> ur10e_send.py -> ur_rtde -> URSim
   3 joints, in a plane                      6 joints, limits,     print, or one
                                             singularity warnings  moveJ per waypoint
```

Run everything from `roboarm/`.

## 1. Print only (no installation, no connection)

```bash
python ur10e_send.py
```

This plans the pick-and-place with the UR10e profile and converts it to 6 joints. It prints every waypoint in degrees, the estimated motion time and the warnings. It connects to nothing.

Read the warnings:

- **"near the elbow / shoulder singularity"**: the arm passes close to a pose where it loses a direction of motion. That's harmless for joint moves (`moveJ`), but it matters for straight-line moves (`moveL`).
- **"the elbow flips through the straight-arm singularity"**: the arm stretches out straight and changes elbow posture. That makes a large, sweeping motion, so watch for it.

## 2. Install Docker

URSim runs in a Docker container.

1. Install **Docker Desktop** from the official site: https://www.docker.com/products/docker-desktop/
2. Open it once and wait until it says it is running.
3. Check in the terminal: `docker --version`

**⚠️ check, Apple Silicon (M1–M4) Macs:** the URSim image is published only for `linux/amd64`. That's what its Docker Hub tags page lists; no `arm64` appears. On an Apple Silicon Mac it runs under emulation: Docker Desktop's Rosetta/QEMU support, with `--platform linux/amd64`. It may be slow or fail. If it doesn't work, use an Intel/AMD PC or Linux machine in the lab.

✅ **Tested:** it works on Apple Silicon under emulation. PolyScope's web page answers about 10 s after `docker run`, and the Dashboard about 20 s after. Motion runs at normal speed.

## 3. Start URSim (e-Series, UR10 size)

Commands from the official image page, https://hub.docker.com/r/universalrobots/ursim_e-series. The page documents the `ROBOT_MODEL` variable and the `-p` options; the combination below is ours:

```bash
docker pull universalrobots/ursim_e-series
docker run --rm -it --platform linux/amd64 \
  -e ROBOT_MODEL=UR10 \
  -p 5900:5900 -p 6080:6080 \
  -p 29999:29999 -p 30001-30004:30001-30004 \
  universalrobots/ursim_e-series
```

| Port | What it is (official port table) |
|---|---|
| 6080 | PolyScope in the web browser (noVNC) |
| 5900 | PolyScope through a VNC app |
| 29999 | Dashboard server |
| 30001 / 30002 / 30003 | Primary / Secondary / Real-time interfaces |
| 30004 | RTDE (what `ur_rtde` uses) |

Port table source: Universal Robots, "Overview of client interfaces", https://www.universal-robots.com/articles/ur/interface-communication/overview-of-client-interfaces/

Then:

1. Open **http://localhost:6080/vnc.html?host=localhost&port=6080** in the browser. That URL comes from the image page.
2. **⚠️ check the model:** `ROBOT_MODEL=UR10` is the only UR10 option the image page lists, but the page doesn't say it gives a UR10e. In PolyScope, open the About screen and confirm it says **UR10e**. If it doesn't, stop: the profile's joint values won't match.
   ✅ **Tested:** `ROBOT_MODEL=UR10` gives the UR10e. Check it with `(echo "get robot model"; sleep 1) | nc localhost 29999`, which should answer `UR10`. **Don't write `UR10e`:** the image's start script uppercases the value to `UR10E`, finds no such model and silently starts a **UR5e**. The same check then answers `UR5`.
3. Write down the **PolyScope version** that PolyScope shows. The lab robot's version is still unknown (probably 5.x); compare them. ✅ The image `latest` was 5.26.3 on 2026-12-09. Dashboard command: `PolyscopeVersion`.
4. **✅ New, needed:** after switching the model, PolyScope opens a dialog, **"Confirmation of applied Safety Configuration"**, on every container start. Click **Confirm Safety Configuration**. Until you do, the controller sends no RTDE data to control clients. Reading joints still works, but `RTDEControlInterface` fails (see [Troubleshooting](#troubleshooting)). In the simulator this is the default safety configuration; on the real robot it is the lab's decision, not yours.
5. In PolyScope, press the red button at the bottom left. Then **ON**, then **START**, so the robot is powered and its brakes are released. You can also use the Dashboard server: `power on`, then `brake release`.
6. **⚠️ check, Remote Control:** in the parts of the `ur_rtde` documentation that were read, it was not confirmed whether the e-Series must be in Remote Control mode for `ur_rtde` to send motions. If the connection in section 5 is refused, look in PolyScope's settings (System → Remote Control), enable it, and switch to Remote mode.
   ✅ **Tested in URSim:** not needed. Motions worked with `is in remote control` = `false`. The lab robot's settings may differ.

## 4. Install `ur_rtde`

The pre-check from this project, dated 2026-12-01, gave this:

- **Exact name:** `ur_rtde` on PyPI (normalised `ur-rtde`).
- **Author:** Anders Prier Lindvig, SDU Robotics.
- **Repository:** gitlab.com/sdurobotics/ur_rtde.
- **History:** 56 versions since 2019.
- **🟡 Latest version `1.6.6`:** uploaded 2026-11-24, one week before the check. It is the only version with a ready-made wheel for **Python 3.12 on Apple Silicon**. Earlier versions (1.6.5, August 2026) would have to be **compiled** on this Mac, which needs Boost and CMake: see the official installation page.
- **Recommendation:** install it **inside the project's conda environment**, pinning the version, and only once at least two weeks have passed since its release (from 2026-12-08). Or use 1.6.5 on a lab Linux PC.

```bash
pip install "ur_rtde==1.6.6"
python -c "from rtde_control import RTDEControlInterface; print('ok')"
```

✅ **Tested:** 1.6.6 also has a ready-made Apple Silicon wheel for **Python 3.14** (`cp314`); it was installed in a separate venv. On Python 3.14, `pygame` (needed by `ur10e_send.py` through the planner) doesn't build; `pygame-ce` installs and works as a drop-in.

The import names come from the official quick start: https://sdurobotics.gitlab.io/ur_rtde/pages/getting_started/quick_start.html

## 5. Send the path to URSim, slowly

```bash
python ur10e_send.py --host 127.0.0.1 --to-start --execute    # 1) go to the first waypoint
python ur10e_send.py --host 127.0.0.1 --execute               # 2) run the whole path
```

- **Speed and acceleration:** 0.10 rad/s and 0.20 rad/s² by default, about 5.7°/s. You can go up to 0.5 rad/s and 1.0 rad/s² at most. With the defaults the whole path takes about 2 minutes. ✅ Measured in URSim: 68 s for the 65 moves (seed 0).
- **Confirmation:** the script asks you to type `yes` before moving.
- **Start position:** if the robot isn't at the first waypoint (within 2°), it refuses to start and asks for `--to-start` first.
- **How it sends the path:** one `moveJ(q, speed, acceleration)` per waypoint, the documented single-target form. The robot stops briefly at each waypoint. The "path" form of `moveJ` was not used because its element order isn't documented for `moveJ`.
- **Stopping:** `Ctrl+C` calls `stopJ(2.0)`, then `stopScript()`, and disconnects.
- **The gripper is not commanded:** grasp and release are only printed. This is still the case on both setups tested (Mac and Windows).
- **The person is not seen:** the path is planned for the empty cell. Live replanning around a person needs a sensor, so it is future work.

## Troubleshooting

| Symptom | Cause and fix (seen on 2026-12-09) |
|---|---|
| `RuntimeError: Failed to start RTDE data synchronization, before timeout` from `RTDEControlInterface`; `ur_rtde` prints `PolyScope major version: 0`; `getActualQ()` still works | The safety configuration isn't confirmed. Click **Confirm Safety Configuration** in PolyScope (section 3, step 4). Raw RTDE shows the cause: the controller answers *"SafetySetup has not been confirmed yet, therefore no data will be send yet"*. Changing the PolyScope or Python version does **not** help. |
| PolyScope shows a UR5e; the Dashboard's `get robot model` answers `UR5` | You wrote `ROBOT_MODEL=UR10e`. Use `UR10`. |
| `Cannot connect to the Docker daemon` | Docker Desktop isn't running: `open -a Docker`, then wait until `docker info` answers. |
| `pip install pygame` fails on Python 3.14 | Use `pip install pygame-ce`, or Python 3.12. |
| The connection drops near the end of a run (seen once on Windows + Docker Desktop) | Cause unknown, possibly Docker networking on Windows. Rerun: `--to-start` first if the robot isn't at the first waypoint. The next run was clean. |

## 6. The real UR10e: NOT from this script without the lab

Before any test on the lab robot, with the lab supervisor:

1. Follow the lab's safety procedure and risk assessment. Someone must be at the **emergency stop** all the time.
2. In PolyScope, check the **safety configuration**: joint limits (they may be stricter than ±360°), speed and force limits, Reduced Mode, and safety planes.
3. Measure the real **mount height** and the **gripper**, and update `profiles.py`. Today they are assumptions: 0.75 m mount, 0.20 m from the flange to the grip point.
4. Check that the cell matches the 2D scene: tables, nothing else in the arm's plane, **nobody inside the robot's reach**.
5. First run in URSim with exactly the same program and values.
6. On the robot, start with PolyScope's speed slider at 10–20 % and `--to-start` only.

## Known limits

- **The arm is planar:** only shoulder, elbow and wrist 1 move. Base and wrist 2 are fixed (0° and +90°).
- **Collision model:** capsules, approximated around the "dog-leg" wrist, about 4 cm short of the full wrist housing.
- **The paths are not smooth:** RRT-Connect plus shortcutting.
- **One elbow posture, both benches on one side:** with the base fixed, a bench on each side of the robot forced the arm to straighten and flip its elbow twice per task (a large sweeping motion; UR elbow about +33° → −105° → +77°). The profile now puts both benches on the same side (A at x = 0.5 m, B at x = 0.9 m) and limits the 2D elbow to −160…−5° (UR elbow +5…+160°, the home posture). Seeds 0–9 then plan with no elbow-flip warning, and the largest joint travel drops from 435° to 138° (checked 2026-12-01). Reaching the other side would need the base joint to turn, which the planar model does not do.
- **The person's walking region** (x 0.35–1.5 m) now covers both benches, not only B.
- **Joint limits:** ±360° is a statement for the whole UR e-Series family on the UR website. That website no longer lists the UR10e by name.
