"""State-triggered release and matched scheduled-release ablation."""
import argparse
import json
from pathlib import Path

import numpy as np
from control import IKController
from env import Task2Env
from motions import POLICIES, GRAV
from twin import load_twin


def episode(env, seed, feedback, coef, record):
    obs = env.reset(seed)
    env.record = record
    alpha = env.task == "alpha"
    motion = POLICIES[env.task](coef)
    motion.reset(env, obs)
    ctl = IKController(env.model)
    ctl.reset(env.q_arm())
    start = motion.plan.marks["push" if alpha else "throw"]
    fixed = start + motion.fixed_delay if alpha else motion.release_t
    direction = env.goal - obs["block_pos"][:2] if alpha else np.array([0., 1.])
    direction /= np.linalg.norm(direction)
    fired = None
    reason = None
    while env.t < motion.plan.t_end + 3:
        t = env.t
        p, v, R, grip = motion.command(t)
        if t >= start:
            if fired is None:
                if alpha:
                    vel = env.block_vel()[:2]
                    endpoint = env.block_pos()[:2] + vel*np.linalg.norm(vel)/(2*coef["mu"]*GRAV)
                    ready = env.ev["touched"]
                else:
                    pos, vel = env.ball_pos(), env.ball_vel()
                    drop = max(0., pos[2]-obs["ball_radius"])
                    impact = np.sqrt(vel[2]**2 + 2*GRAV*drop)
                    t1 = (vel[2]+impact)/GRAV
                    rebound = coef["e"]*impact
                    disc = rebound**2 - 2*GRAV*obs["basket_floor"]
                    t2 = (rebound + np.sqrt(max(0., disc)))/GRAV
                    endpoint = pos[:2] + vel[:2]*(0.018 + t1 + coef["kt"]*t2)
                    ready = env.ev["lifted"] and vel[1] > 0.2 and abs(vel[2]) < 0.05 and disc >= 0
                crossed = ready and np.dot(endpoint-env.goal, direction) >= 0
                deadline = fixed + (0.12 if alpha else 0.07)
                if (feedback and (crossed or t >= deadline)) or (not feedback and t >= fixed):
                    fired, anchor = t, p.copy()
                    reason = ("prediction" if crossed else "timeout") if feedback else "scheduled"
            if alpha and fired is not None:
                tau = min(t-fired, 0.3)
                retreat = np.r_[-0.10*direction, 0.35]
                p, v = anchor + tau*retreat, retreat if tau < 0.3 else np.zeros(3)
            if not alpha:
                grip = 255 if fired is not None else 0
        env.step(np.r_[ctl.step(p,v,R,env.dt), grip])
        if t > motion.plan.t_end and env.settled():
            break
    return dict(seed=seed, trigger=reason, trigger_time=fired, **env.result())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twin", default="placeholder")
    ap.add_argument("--task", choices=["alpha","beta"], required=True)
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()
    twin = load_twin(args.twin)
    coef = dict(mu=twin["block"]["friction"], e=0.75, kt=0.72)
    coef.update(twin.get("release_model", {}))
    env = Task2Env(args.task,twin,render="overview" if args.video else None)
    out = Path("results") / twin["name"]
    out.mkdir(parents=True, exist_ok=True)
    modes = {}
    try:
        for name in ("scheduled","feedback"):
            rows = []
            for seed in range(10):
                record = args.video and seed == 0 and name == "feedback"
                rows.append(episode(env,seed,name=="feedback",coef,record))
                if record:
                    import imageio.v2 as io
                    io.mimsave(out/f"{args.task}.mp4",env.frames,fps=30)
            modes[name] = rows
        (out/f"{args.task}.json").write_text(json.dumps(dict(coef=coef, modes=modes),indent=1,default=float))
    finally:
        env.close()


if __name__ == "__main__":
    main()
