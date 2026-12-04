"""Reproduce the video-based calibration and held-out endpoint evaluation."""
import csv
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parent


def simulate(task, travel, angle, parameter):
    theta = np.deg2rad(angle)
    ramp = ''
    if task == 'block':
        # Ramp extends uphill along -x. Its top surface meets the floor at x=0.
        length = travel / np.cos(theta) + 0.08
        s, c = np.sin(theta), np.cos(theta)
        ramp = f'<geom type="box" size="{length/2} .13 .005" pos="{-length*c/2-.005*s} 0 {length*s/2-.005*c}" euler="0 {angle} 0"/>'
        body = f'<body pos="{-travel+.006*s} 0 {travel*np.tan(theta)+.006*c+.0002}" euler="0 {angle} 0"><freejoint/><geom type="box" size=".0215 .009 .006" mass=".013"/></body>'
        friction, solref = parameter, '.005 1'
    else:
        body = f'<body pos="0 0 {travel+.02}"><freejoint/><geom type="sphere" size=".02" mass=".0027"/></body>'
        friction, solref = .3, f'-20000 -{parameter}'
    xml = f'<mujoco><option timestep=".0005"/><default><geom friction="{friction} .0001 .0001" solref="{solref}"/></default><worldbody><geom type="plane" size="2 2 .1"/>{ramp}{body}</worldbody></mujoco>'
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    bounced = False
    previous = 0
    for i in range(6000):
        mujoco.mj_step(m,d)
        if task == 'ball':
            bounced |= d.ncon > 0
            if bounced and previous > 0 >= d.qvel[2]:
                return float(d.qpos[2]-.02)
            previous = d.qvel[2]
        elif i > 400 and np.linalg.norm(d.qvel) < .0001:
            break
    return float(d.qpos[0]) if task == 'block' else 0.


def main():
    rows = list(csv.DictReader((ROOT/'measurements.csv').open()))
    for task,bounds in [('block',(.03,.32)),('ball',(1,80))]:
        trials = [r for r in rows if r['task']==task]
        for r in trials:
            scale = float(r['known_m'])/float(r['scale_px'])
            r['travel_m'] = abs(float(r['reference_px'])-float(r['start_px']))*scale
            r['observed_m'] = (float(r['reference_px'])-float(r['end_px']))*scale
        def predict(r,p):
            return simulate(task,r['travel_m'],float(r['angle_deg']),p)
        def loss(p):
            return np.mean([(predict(r,p)-r['observed_m'])**2 for r in trials if r['split']=='cal'])
        grid=np.linspace(*bounds,21)
        idx=int(np.argmin([loss(p) for p in grid]))
        fit=minimize_scalar(loss,bounds=(grid[max(0,idx-1)],grid[min(20,idx+1)]),method='bounded')
        p=min((grid[idx],fit.x),key=loss)
        for r in trials:
            r.update(parameter=p,predicted_m=predict(r,p))
            r['error_m']=r['predicted_m']-r['observed_m']
    with (ROOT/'results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for task in ('block','ball'):
        for group in ('low','mid','high'):
            subset=[r for r in rows if r['task']==task and r['group']==group]
            print(task,group,[(round(np.mean(v),2),round(np.std(v,ddof=1),2)) for v in [np.array([r[k]*100 for r in subset]) for k in ('observed_m','predicted_m')]],round(np.mean([abs(r['error_m'])*100 for r in subset]),2), subset[0]['parameter'])


if __name__=='__main__':
    main()
