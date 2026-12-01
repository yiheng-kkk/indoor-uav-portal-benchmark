"""Paired aperture checks against an independent Bullet cylinder contact query."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from importlib.metadata import version
import itertools
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter_ns

import numpy as np
import pybullet as pb


RADIUS, HALF_HEIGHT = .165, .045
SEED = 20261201
STEP = .002


def bounds(half_depth, half_width, sill, lintel):
    return {
        "sill": ((-half_depth,-half_width,0.),(half_depth,half_width,sill)),
        "lintel": ((-half_depth,-half_width,lintel),(half_depth,half_width,2.7)),
        "left": ((-half_depth,-1.5,0.),(half_depth,-half_width,2.7)),
        "right": ((-half_depth,half_width,0.),(half_depth,1.5,2.7)),
    }


def cases():
    rng=random.Random(SEED)
    through=itertools.product((.28,.38,.50,.64),(.09,.15,.25,.38),(.14,.33,.55),(0,15,28))
    climb=itertools.product((.38,.50,.64),(.15,.25,.38),(.14,.33,.55),(0,15))
    for kind, settings in (("traverse",through),("lift_inside",climb)):
        for width,height,depth,angle in settings:
            sill=.64+rng.uniform(-.07,.07)
            lintel=sill+height
            offset=rng.uniform(-.055,.055)
            yfun=lambda x: offset+x*math.tan(math.radians(angle))
            if kind=="traverse":
                x0=-depth/2-.53
                x1=depth/2+.53
                from_z=1.23
                to_z=(sill+lintel)/2+rng.uniform(-.035,.035)
            else:
                x0=depth/2-.04
                x1=depth/2+.53
                from_z=(sill+lintel)/2
                to_z=lintel+.082
            yield {"kind":kind,"width_m":width,"height_m":height,"depth_m":depth,
                   "angle_deg":angle,"sill_m":sill,"lintel_m":lintel,"lateral_m":offset,
                   "a":[x0,yfun(x0),from_z],"b":[x1,yfun(x1),to_z],"phase":rng.uniform(-math.pi,math.pi)}


def interval(a,b,lo,hi):
    if abs(a-b)<1e-14:
        return (0.,1.) if lo <= a <= hi else None
    t0,t1=sorted(((lo-a)/(b-a),(hi-a)/(b-a)))
    low, high=max(t0,0.),min(t1,1.)
    return (low,high) if low<=high else None


def point_rectangle_square(point,lo,hi):
    return sum((max(l-p,p-h,0.)**2 for p,l,h in zip(point,lo,hi)))


def segment_rectangle_square(a,b,lo,hi):
    xt=interval(a[0],b[0],lo[0],hi[0])
    yt=interval(a[1],b[1],lo[1],hi[1])
    if xt and yt and max(xt[0],yt[0])<=min(xt[1],yt[1]):
        return 0.
    edge=b-a
    norm=float(np.dot(edge,edge))
    best=min(point_rectangle_square(a,lo,hi),point_rectangle_square(b,lo,hi))
    if norm:
        for corner in itertools.product((lo[0],hi[0]),(lo[1],hi[1])):
            v=np.array(corner)-a
            t=max(0.,min(1.,float(np.dot(edge,v))/norm))
            ds=v-edge*t
            best=min(best,float(np.dot(ds,ds)))
    return best


def continuous_clear(stages, objects):
    for a,b in stages:
        for lo,hi in objects.values():
            tif=interval(a[2],b[2],lo[2]-HALF_HEIGHT,hi[2]+HALF_HEIGHT)
            if tif is not None:
                p,q=[a[:2]+f*(b-a)[:2] for f in tif]
                if segment_rectangle_square(p,q,lo[:2],hi[:2])<=RADIUS**2:
                    return False
    return True


def ray_clear(client, a, b, vertical):
    starts, ends=[],[]
    if vertical:
        direction=1. if b[2]>a[2] else -1.
        for x,y in ((0.,0.),(.165,0.),(-.165,0.),(0.,.165),(0.,-.165)):
            starts.append([a[0]+x,a[1]+y,a[2]+direction*(HALF_HEIGHT+.008)])
            ends.append([b[0]+x,b[1]+y,b[2]+direction*(HALF_HEIGHT+.04)])
    else:
        d=b[:2]-a[:2]
        lateral=np.array([-d[1],d[0]])/np.linalg.norm(d)
        for cross,z in itertools.product((-.16,0.,.16),(-.09,0.,.09)):
            starts.append([*(a[:2]+cross*lateral),a[2]+z])
            ends.append([*(b[:2]+cross*lateral),b[2]+z])
    return all(x[0]<0 for x in pb.rayTestBatch(starts,ends,physicsClientId=client))


def contact_reference(client, vehicle, names, stages, phase, perturbed):
    total=sum(np.linalg.norm(b-a) for a,b in stages)
    elapsed=0.
    for k,(a,b) in enumerate(stages):
        length=np.linalg.norm(b-a)
        count=math.ceil(length/STEP)
        for i in range(count+1):
            u=i/count
            progress=(elapsed+length*u)/total
            point=a+u*(b-a)
            if perturbed:
                # Smooth errors start and end at zero. The benchmark does not
                # make independent random draws for the planner arms.
                angle=phase+5*math.pi*progress
                envelope=math.sin(math.pi*progress)
                point=point+np.array([0.,.018*math.sin(angle),.022*math.cos(angle)])*envelope
                pitch=math.radians(6)*math.sin(angle)*envelope
            else:
                pitch=0.
            quaternion=pb.getQuaternionFromEuler((0.,pitch,0.))
            pb.resetBasePositionAndOrientation(vehicle,point,quaternion,physicsClientId=client)
            for label,obstacle in names.items():
                near=pb.getClosestPoints(vehicle,obstacle,0.,physicsClientId=client)
                if near:
                    return {"contact":True,"contact_stage":"lift" if k==0 else "horizontal",
                            "contact_object":label,"contact_progress":progress,
                            "contact_depth_m":min(row[8] for row in near)}
        elapsed+=length
    return {"contact":False,"contact_stage":"","contact_object":"","contact_progress":None,
            "contact_depth_m":None}


def evaluate(item):
    identifier,c=item
    client=pb.connect(pb.DIRECT)
    try:
        objects=bounds(c["depth_m"]/2,c["width_m"]/2,c["sill_m"],c["lintel_m"])
        names={}
        for label,(lo,hi) in objects.items():
            lo,hi=np.asarray(lo),np.asarray(hi)
            shape=pb.createCollisionShape(pb.GEOM_BOX,halfExtents=(hi-lo)/2,physicsClientId=client)
            names[label]=pb.createMultiBody(0.,shape,basePosition=(hi+lo)/2,physicsClientId=client)
        a,b=np.asarray(c["a"]),np.asarray(c["b"])
        pivot=np.r_[a[:2],b[2]]
        stages=((a,pivot),(pivot,b))
        ns=perf_counter_ns()
        ray=ray_clear(client,pivot,b,False)
        ray_ns=perf_counter_ns()-ns
        ns=perf_counter_ns()
        paired=ray and ray_clear(client,a,pivot,True)
        paired_ns=ray_ns+perf_counter_ns()-ns
        ns=perf_counter_ns()
        volume=continuous_clear(stages,objects)
        volume_ns=perf_counter_ns()-ns
        shape=pb.createCollisionShape(pb.GEOM_CYLINDER, radius=RADIUS,height=2*HALF_HEIGHT,physicsClientId=client)
        vehicle=pb.createMultiBody(.52,shape,basePosition=[10.,4.,4.],physicsClientId=client)
        return [{"case":identifier,**{k:v for k,v in c.items() if k not in ("a","b")},
                 "start_x_m":a[0],"start_y_m":a[1],"start_z_m":a[2],
                 "end_x_m":b[0],"end_y_m":b[1],"end_z_m":b[2],
                 "perturbed":perturbed,"horizontal":ray,"dual_ray":paired,"continuous":volume,
                 "horizontal_ns":ray_ns,"dual_ray_ns":paired_ns,"continuous_ns":volume_ns,
                 **contact_reference(client,vehicle,names,stages,c["phase"],perturbed)}
                for perturbed in (False,True)]
    finally:
        pb.disconnect(client)


def metrics(records):
    return [{"kind":kind,"perturbed":perturbed,"method":method,"n":len(group),
             "contacts":sum(r["contact"] for r in group),
             "accepted":sum(r[method] for r in group),
             "accepted_contact":sum(r[method] and r["contact"] for r in group),
             "rejected_no_contact":sum(not r[method] and not r["contact"] for r in group)}
            for kind in ("traverse","lift_inside")
            for perturbed in (False,True)
            for group in ([r for r in records if r["kind"]==kind and r["perturbed"]==perturbed],)
            for method in ("horizontal","dual_ray","continuous")]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--workers",type=int,default=8)
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    suite=list(enumerate(cases()))
    assert len(suite)==198
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for pair in pool.map(evaluate,suite,chunksize=3) for r in pair]
    assert len(rows)==396
    csv_path=args.out/"窗洞净空逐轮.csv"
    with csv_path.open("w",encoding="utf-8",newline="") as fd:
        out=csv.DictWriter(fd,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    summary={"seed":SEED,"pose_step_m":STEP,"python":sys.version.split()[0],"bullet":version("pybullet"),
             "numpy":np.__version__,"records_sha256":hashlib.sha256(csv_path.read_bytes()).hexdigest(),
             "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "n":len(rows),"groups":metrics(rows)}
    (args.out/"窗洞净空汇总.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
