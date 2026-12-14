"""
human_demo.py - record the moving person and the arm as an animated GIF (or PNG
frames), without opening a window.

The arm follows an ordinary RRT-Connect plan made for the STATIC scene while the
person walks near station B. With --policy none (default) the arm ignores the
person and touches them (red). With --policy stop or replan it reacts
(see human_aware.py).

    python human_demo.py                         # -> results/human_demo.gif
    python human_demo.py --pattern walk --seed 3 --out results/walk.gif
    python human_demo.py --policy replan --human-seed 3 --out results/replan.gif
    python human_demo.py --frames-dir results/frames   # PNG frames, no Pillow needed

Writing a GIF needs Pillow (pip install pillow); it is optional, like OMPL.
"""
import argparse
import os
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description="Record the moving person scene.")
    parser.add_argument("--pattern", choices=["walk", "random"], default="random",
                        help="person motion: regular back-and-forth or irregular random walk")
    parser.add_argument("--policy", choices=["none", "stop", "replan", "replan_heat", "replan_repulsive"], default="none",
                        help="how the arm reacts to the person (see human_aware.py)")
    parser.add_argument("--distance", type=float, default=None,
                        help="separation (m) for stop / replan (default: config.HUMAN_MARGIN)")
    parser.add_argument("--margin-mode", choices=["fixed", "speed", "directional", "predicted"], default=None,
                        help="separation fixed, or growing with the person's speed (default: config)")
    parser.add_argument("--seed", type=int, default=3, help="planner seed (repeatable plan)")
    parser.add_argument("--human-seed", type=int, default=None, help="seed of the random walk")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="seconds to record (default: until the task is done, max 60)")
    parser.add_argument("--fps", type=int, default=12, help="frames per second of the recording")
    parser.add_argument("--speed", type=float, default=1.0, help="robot animation speed factor")
    parser.add_argument("--scale", type=float, default=0.5, help="image size relative to the window")
    parser.add_argument("--out", default=os.path.join("results", "human_demo.gif"))
    parser.add_argument("--person", choices=["oblivious", "yields"], default=None,
                        help="oblivious: walks into the arm; yields: waits before it (default config.HUMAN_BEHAVIOUR)")
    parser.add_argument("--patience", type=float, default=None, help="with --person yields: seconds before backing off")
    parser.add_argument("--person-height", type=float, default=None, help="m (default config.HUMAN_HEIGHT)")
    parser.add_argument("--compute-charge", default=None, help="seconds or 'measured' (see human_benchmark.py)")
    parser.add_argument("--scene", choices=["config", "shared_bench"], default="config",
                        help="shared_bench: the worker's hand on table B (human_benchmark.apply_shared_bench_scene)")
    parser.add_argument("--check-period", type=float, default=None, help="s between safety checks")
    parser.add_argument("--contact-png", default="", help="also save the first contact frame as a PNG")
    parser.add_argument("--frames-dir", default="", help="save PNG frames here instead of a GIF")
    args = parser.parse_args(argv)

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    import config as cfg
    if args.human_seed is not None:
        cfg.HUMAN_SEED = args.human_seed
    if args.distance is not None:
        cfg.HUMAN_MARGIN = cfg.STOP_DISTANCE = args.distance
        cfg.RESUME_DISTANCE = args.distance + 0.2
    if args.margin_mode is not None:
        cfg.HUMAN_MARGIN_MODE = args.margin_mode
    if args.scene == "shared_bench":
        from human_benchmark import apply_shared_bench_scene
        apply_shared_bench_scene()
    if args.check_period is not None:
        cfg.REPLAN_PERIOD = cfg.HUMAN_REACTION_TIME = args.check_period
    if args.person is not None:
        cfg.HUMAN_BEHAVIOUR = args.person
    if args.patience is not None:
        cfg.HUMAN_PATIENCE = args.patience
    if args.person_height is not None:
        cfg.HUMAN_HEIGHT = args.person_height
    if args.compute_charge is not None:
        cfg.REPLAN_TIME_CHARGE = args.compute_charge if args.compute_charge == "measured" else float(args.compute_charge)
    from main import build_widgets
    from render import VIEW_W, Renderer
    from simulation import Simulation

    pygame.init()
    screen = pygame.display.set_mode((cfg.WINDOW_WIDTH, cfg.WINDOW_HEIGHT))
    sim = Simulation(seed=args.seed)
    renderer = Renderer(screen)
    widgets = build_widgets(sim, renderer)
    sim.speed = args.speed
    renderer.show["ghosts"] = False      # a lighter picture: tool path only

    sim.request_plan()                   # plan for the static scene (the person is ignored)
    sim._worker.join()
    sim.update(0.0)
    if not sim.plan_valid:
        print(f"planning failed: {sim.status}")
        return 1
    sim.toggle_human(args.pattern)       # the person starts walking at t = 0
    sim.set_human_policy(args.policy)
    sim.start_pause()

    dt = 1.0 / 30                        # same simulation step as human_benchmark.py
    per_frame = max(1, round(30 / args.fps))   # simulation steps between two recorded frames
    limit = args.duration or 120.0
    size = (int(VIEW_W * args.scale), int(cfg.WINDOW_HEIGHT * args.scale))
    frames, min_gap, t, k = [], float("inf"), 0.0, 0
    while t <= limit:
        gap = sim.human_clearance()
        new_contact = gap <= 0.0 and min_gap > 0.0
        min_gap = min(min_gap, gap)
        if k % per_frame == 0 or new_contact or sim.state == "done":
            renderer.draw(sim, widgets)
            world = screen.subsurface(pygame.Rect(0, 0, VIEW_W, cfg.WINDOW_HEIGHT))
            if k % per_frame == 0:
                frames.append(pygame.transform.smoothscale(world, size))
            if args.contact_png and new_contact:
                os.makedirs(os.path.dirname(args.contact_png) or ".", exist_ok=True)
                pygame.image.save(world, args.contact_png)
        if not args.duration and sim.state == "done":
            frames.append(pygame.transform.smoothscale(world, size))
            for _ in range(args.fps):    # hold the last frame for a second
                frames.append(frames[-1])
            break
        sim.update(dt)
        t += dt
        k += 1

    summary = (f"pattern={args.pattern} seed={args.seed} human_seed={cfg.HUMAN_SEED} "
               f"recorded={t:.1f}s frames={len(frames)} state={sim.state} "
               f"min_gap={min_gap:.3f}m contact_time={sim.human_contact_time:.2f}s "
               f"moving_contact={sim.human_moving_contact_time:.2f}s policy={args.policy} {sim.guard.stats}")
    if args.frames_dir:
        os.makedirs(args.frames_dir, exist_ok=True)
        for i, f in enumerate(frames):
            pygame.image.save(f, os.path.join(args.frames_dir, f"frame_{i:04d}.png"))
        print(f"saved {len(frames)} frames to {args.frames_dir}  {summary}")
    else:
        try:
            from PIL import Image
        except ImportError:
            print("Pillow is not installed: use --frames-dir, or pip install pillow")
            return 1
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        images = [Image.frombytes("RGB", size, pygame.image.tobytes(f, "RGB")) for f in frames]
        images = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for im in images]
        images[0].save(args.out, save_all=True, append_images=images[1:],
                       duration=int(1000 * per_frame / 30), loop=0, optimize=True)
        print(f"saved {args.out}  {summary}")
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
