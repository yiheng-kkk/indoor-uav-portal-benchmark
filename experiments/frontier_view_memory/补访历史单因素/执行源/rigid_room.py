"""Connected quadrotor mission benchmark with Bullet contact dynamics.

Both policies receive the same occupancy observations and aperture geometry.
The plant executes each navigation edge before the policy observes its next
position. A plant timeout or obstacle contact invalidates the mission.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pybullet as pb

from benchmark import GRID_STEP_M, LAYOUTS, Sensor, create_layout, execute

DT = 1 / 120
MASS = 0.52
BODY_RADIUS = 0.165
BODY_HALF_HEIGHT = 0.045
HOVER_Z = 1.12
GRAVITY = 9.81
ARM = 0.103
SILL_HEIGHT = 0.63
WINDOW_CEILING = 0.97
WALL_HEIGHT = 2.7
THRUST_LIMIT = 3.5
INERTIA = np.array([.0041, .0041, .0073])
MOTOR_POS = np.array([[ARM, ARM, 0], [-ARM, ARM, 0],
                      [-ARM, -ARM, 0], [ARM, -ARM, 0]])
MOTOR_SPIN = np.array([1., -1., 1., -1.])
MIX = np.stack((np.ones(4), MOTOR_POS[:, 1], -MOTOR_POS[:, 0], .013 * MOTOR_SPIN))
UNMIX = np.linalg.inv(MIX)


class InvalidFlight(RuntimeError):
    pass


class QuadrotorPlant:
    def __init__(self, scenario, seed: int, windy: bool, constrained: bool,
                 strict_walls: bool = True, compensate: bool = True, compensate_takeoff: bool = False):
        self.client = pb.connect(pb.DIRECT)
        self.api = self.client
        self.scenario = scenario
        self.start = np.array(scenario.home, dtype=float) * GRID_STEP_M
        self.t = 0.0
        self.i = 0
        self.rotors = np.zeros(4)
        self.wind = windy
        self.phase = float(np.random.default_rng(seed).uniform(-math.pi, math.pi))
        self.constrained = constrained
        self.compensate = compensate
        self.compensate_takeoff = compensate_takeoff
        self.disturbance_a = np.zeros(2)
        self.trace = []
        self.collision = False
        self.duration_edge = []
        self.height_transitions = []
        self.missions = []
        self.stop_count = 0
        self.xy_error_squares = []
        self.max_error_m = 0.
        self.before_descent = None
        self.last_mode = ""
        self.current_height = HOVER_Z
        self.box_ids = set()
        pb.setGravity(0, 0, -GRAVITY, physicsClientId=self.client)
        pb.setTimeStep(DT, physicsClientId=self.client)
        pb.setPhysicsEngineParameter(numSolverIterations=40, deterministicOverlappingPairs=1,
                                     physicsClientId=self.client)
        self.floor = self.box((10., 7., -.05), (16., 14., .05), track=False)
        if strict_walls:
            self._walls(scenario.cells)
        for g in (scenario.portals[1], scenario.portals[4]):
            for a, _ in g.crossing:
                x, y = np.array(a)*GRID_STEP_M
                self.box((x,y,SILL_HEIGHT/2),(.25,.25,SILL_HEIGHT/2))
                self.box((x,y,(WINDOW_CEILING+WALL_HEIGHT)/2),
                         (.25,.25,(WALL_HEIGHT-WINDOW_CEILING)/2))
        shape = pb.createCollisionShape(pb.GEOM_CYLINDER, radius=BODY_RADIUS,
                                        height=BODY_HALF_HEIGHT*2, physicsClientId=self.client)
        self.vehicle = pb.createMultiBody(MASS, shape, basePosition=[*self.start, BODY_HALF_HEIGHT+.006],
                                          physicsClientId=self.client)
        pb.changeDynamics(self.vehicle,-1, mass=MASS, localInertiaDiagonal=INERTIA.tolist(),
                          linearDamping=.025, angularDamping=.055, lateralFriction=.65, restitution=0,
                          physicsClientId=self.client)

    def box(self, xyz, size, track=True):
        shape = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=size, physicsClientId=self.client)
        b = pb.createMultiBody(0, shape, basePosition=xyz, physicsClientId=self.client)
        if track:
            self.box_ids.add(b)
        return b

    def _walls(self, cells):
        lo_x, hi_x = min(x for x,y in cells)-1, max(x for x,y in cells)+1
        lo_y, hi_y = min(y for x,y in cells)-1, max(y for x,y in cells)+1
        for y in range(lo_y,hi_y+1):
            blocked = [x for x in range(lo_x,hi_x+2) if (x,y) not in cells and x<=hi_x]
            for _,group in itertools.groupby(enumerate(blocked), key=lambda kv:kv[1]-kv[0]):
                seq=[x for _,x in group]
                span=(seq[-1]-seq[0]+1)*GRID_STEP_M
                self.box(((seq[-1]+seq[0])*GRID_STEP_M/2,y*GRID_STEP_M,WALL_HEIGHT/2),
                         (span/2,GRID_STEP_M/2,WALL_HEIGHT/2))

    def state(self):
        pos, ori=pb.getBasePositionAndOrientation(self.vehicle,physicsClientId=self.client)
        vel, omeg=pb.getBaseVelocity(self.vehicle,physicsClientId=self.client)
        return np.asarray(pos), np.asarray(vel), ori, np.asarray(omeg)

    def step(self, target, tv, ta, mode, *, disarmed=False, floor_ok=False):
        pos, vel, quat, omega = self.state()
        R=np.asarray(pb.getMatrixFromQuaternion(quat)).reshape((3,3))
        error=target-pos
        if not disarmed:
            a=np.array((3.6,3.6,6.0))*error + np.array((3.3,3.3,4.5))*(tv-vel)+ta
            can_compensate = mode in ("explore", "return", "home") or (mode == "takeoff" and self.compensate_takeoff)
            if self.compensate and can_compensate:
                a[:2] -= self.disturbance_a
            a[:2]=np.clip(a[:2],-2.75,2.75)
            a[2]=np.clip(a[2],-6.,4.5)
            force=a+np.array((0.,0.,GRAVITY))
            z=force/np.linalg.norm(force)
            y=np.array((0.,z[2],-z[1]));y/=np.linalg.norm(y)
            x=np.cross(y,z)
            D=R.T@np.column_stack((x,y,z))
            skew=(D-D.T)*.5
            bias=np.array((skew[2,1],skew[0,2],skew[1,0]))
            w=R.T@omega
            tau=np.array((.67,.67,.29))*bias-np.array((.096,.096,.078))*w+np.cross(w,INERTIA*w)
            thrust=MASS*float(force@R[:,2])
            order=np.clip(UNMIX@np.array([thrust,*tau]),0,THRUST_LIMIT)
        else:
            order=np.zeros(4)
        self.rotors+=(order-self.rotors)*DT/(.032+DT)
        moment=MIX@self.rotors
        pb.applyExternalForce(self.vehicle,-1,(0.,0.,float(moment[0])),(0.,0.,0.),
                              pb.LINK_FRAME,physicsClientId=self.client)
        pb.applyExternalTorque(self.vehicle,-1,moment[1:].tolist(),pb.LINK_FRAME,
                               physicsClientId=self.client)
        if self.wind and mode not in ("landing","contact"):
            gust=(.12*math.sin(.93*self.t+self.phase), .09*math.cos(.64*self.t+self.phase), 0.)
            pb.applyExternalForce(self.vehicle,-1,gust,pos.tolist(),pb.WORLD_FRAME,
                                  physicsClientId=self.client)
        pb.stepSimulation(physicsClientId=self.client)
        if self.compensate and mode in ("takeoff","explore","return","home"):
            # Estimate horizontal disturbance from measured velocity change
            # minus thrust acceleration. The injected wind is excluded from
            # the observer's inputs.
            v_next,_ = pb.getBaseVelocity(self.vehicle,physicsClientId=self.client)
            a_thrust = R[:2,2]*moment[0]/MASS
            residual = (np.asarray(v_next[:2])-vel[:2])/DT - a_thrust
            self.disturbance_a += np.clip(residual-self.disturbance_a,-1.,1.)*DT/(.19+DT)
        self.i+=1
        self.t=self.i*DT
        cs=pb.getContactPoints(bodyA=self.vehicle,physicsClientId=self.client)
        self.collision=any(c[2] in self.box_ids or (c[2]==self.floor and not floor_ok) for c in cs)
        self.last_mode=mode
        if mode in ("explore","return"):
            er=float(np.linalg.norm(error[:2]))
            self.xy_error_squares.append(er*er)
            self.max_error_m=max(self.max_error_m,er)
        if self.i%12==0 or self.collision:
            p,v,_,_=self.state()
            self.trace.append((round(self.t,4),*map(lambda k:round(float(k),5),p),
                               *map(lambda k:round(float(k),5),v),mode))
        if self.collision:
            raise InvalidFlight("geometry_contact")
        return any(c[2]==self.floor for c in cs)

    def quintic(self, a, b, dt, mode, floor_ok=False):
        dif=b-a
        for i in range(1,round(dt/DT)+1):
            u=min(i*DT/dt,1.)
            h=u**3*(10.+u*(-15.+6.*u))
            dh=30.*u*u*(1.-u)**2/dt
            ddh=60.*u*(1.-u)*(1.-2.*u)/dt**2
            self.step(a+h*dif,dh*dif,ddh*dif,mode,floor_ok=floor_ok)

    def settle(self, target, mode, margin=.066, speed=.17, max_s=1.28):
        zero=np.zeros(3)
        for _ in range(round(max_s/DT)):
            pos,vel,*_=self.state()
            if np.linalg.norm(pos-target)<margin and np.linalg.norm(vel)<speed:
                return
            self.step(target,zero,zero,mode)
        raise InvalidFlight("waypoint_not_reached")

    def takeoff(self):
        self.quintic(np.array([*self.start,.05]),np.array([*self.start,HOVER_Z]),2.4,
                     "takeoff",floor_ok=True)
        self.settle(np.array([*self.start,HOVER_Z]),"takeoff",margin=.055)
        return {"duration_s":self.t, "height_m":float(self.state()[0][2]),"ground_contact":False}

    def clear_scan(self, a, b, z):
        edge=b-a
        n=np.array([-edge[1],edge[0]])/np.linalg.norm(edge)
        starts=[]; ends=[]
        for lateral in (-.16,0,.16):
            for dz in (-.09,0,.09):
                offset=lateral*n
                starts.append([*(a+offset),z+dz])
                ends.append([*(b+offset),z+dz])
        hits=pb.rayTestBatch(starts,ends,physicsClientId=self.client)
        return not any(h[0] in self.box_ids for h in hits)

    def clear_vertical(self, position, src_z, dst_z):
        offsets=[(x,y) for x in (-.165,0.,.165) for y in (-.165,0.,.165)
                 if math.hypot(x,y) <= .167]
        sign=1. if dst_z>src_z else -1.
        start_z=src_z+sign*(BODY_HALF_HEIGHT+.008)
        end_z=dst_z+sign*(BODY_HALF_HEIGHT+.04)
        starts=[[position[0]+x,position[1]+y,start_z] for x,y in offsets]
        ends=[[xy[0],xy[1],end_z] for xy in starts]
        hits=pb.rayTestBatch(starts,ends,physicsClientId=self.client)
        return not any(h[0] in self.box_ids for h in hits)

    def move(self, origin, target, exploring):
        a,b=np.asarray(origin)*GRID_STEP_M,np.asarray(target)*GRID_STEP_M
        mode="explore" if exploring else "return"
        if not exploring and self.before_descent is None:
            self.before_descent=self.t
        beginning=self.t
        chosen=self.current_height
        if self.constrained:
            # Retain the current band within an open aperture. Ascend in free space.
            candidates=sorted((.80,.92,1.02,1.12), key=lambda z:abs(z-HOVER_Z))
            candidate=next((z for z in candidates if self.clear_scan(a,b,z)), None)
            if candidate is None:
                self.stop_count+=1
                raise InvalidFlight("no_clear_vertical_band")
            if abs(candidate-self.current_height)>1e-6:
                # Clearance through the edge alone is insufficient. The vertical
                # adjustment must also fit over the current stopped voxel.
                safe_vertical=self.clear_vertical(a,self.current_height,candidate)
                if safe_vertical:
                    self.quintic(np.array([*a,self.current_height]),np.array([*a,candidate]),1.18,mode)
                    self.settle(np.array([*a,candidate]),mode,margin=.040)
                    self.height_transitions.append((self.t,self.current_height,candidate))
                    chosen=candidate
                elif not self.clear_scan(a,b,self.current_height):
                    self.stop_count+=1
                    raise InvalidFlight("clear_band_unreachable")
        self.quintic(np.array([*a,chosen]),np.array([*b,chosen]),1.65,mode)
        self.settle(np.array([*b,chosen]),mode)
        self.current_height=chosen
        self.duration_edge.append((self.t-beginning,exploring))

    def land(self):
        touchdown_begin = self.t
        target=np.array([*self.start,self.current_height])
        self.settle(target,"home",margin=.050,speed=.07)
        zero=np.zeros(3)
        max_home_error=0.
        for _ in range(round(3.0/DT)):
            self.step(target,zero,zero,"home")
            p,*_=self.state()
            max_home_error=max(max_home_error,float(np.linalg.norm(p[:2]-self.start)))
        if max_home_error>.10:
            raise InvalidFlight("home_dwell_outside_tolerance")
        self.quintic(target,np.array([*self.start,.028]),2.7,"landing",floor_ok=True)
        target[2]=.025
        touch=False
        for _ in range(round(1.3/DT)):
            if self.step(target,zero,zero,"landing",floor_ok=True):
                touch=True
                break
        if not touch:
            raise InvalidFlight("landing_contact_missing")
        for _ in range(round(.60/DT)):
            touch=self.step(target,zero,zero,"contact",disarmed=True,floor_ok=True)
        p,v,*_=self.state()
        if not touch or abs(float(v[2]))>.05 or float(np.linalg.norm(p[:2]-self.start))>.10:
            raise InvalidFlight("ground_contact_not_stable")
        return {"ground_contact":True,"landed_t":self.t,"duration_s":self.t-touchdown_begin-3.0,"home_dwell_s":3.,
                "home_dwell_max_error_m":max_home_error,"land_error_m":float(np.linalg.norm(p[:2]-self.start)),
                "height_m":float(p[2]),"post_contact_motor_max_n":float(max(self.rotors))}

    def metrics(self):
        return {"physical_sim_time_s":self.t, "physical_obstacle_contact":self.collision,
                "follow_rms_xy_m":math.sqrt(float(np.mean(self.xy_error_squares))) if self.xy_error_squares else None,
                "follow_max_xy_m":self.max_error_m,"height_transitions":self.height_transitions,
                "trace":self.trace,"explore_steps_phys":sum(x[1] for x in self.duration_edge),
                "phase_at_exit":self.last_mode}

    def close(self):
        pb.disconnect(self.client)


def flight(task):
    layout,seed,method,wind,guard,compensate = task
    scenario=create_layout(layout,seed)
    plant=QuadrotorPlant(scenario,seed,wind,guard,compensate=compensate)
    status="verified_contact"
    output={}
    try:
        run=execute(layout,seed,method,sensor=Sensor(scenario,9),plant=plant)
        output={k:run[k] for k in ("all_rooms","success","entered_rooms","coverage_pct","touchdown","status")}
        if not run["trajectory_home"]:
            status=run["status"]
        room_poses=set()
        first_events={}
        for (ts,x,y,z,_,_,_,phase) in plant.trace:
            if phase!="explore": continue
            p=(round(x/GRID_STEP_M),round(y/GRID_STEP_M))
            for i,room in enumerate(scenario.rooms):
                if p in room:
                    room_poses.add(i);first_events.setdefault(i,ts)
        output["continuous_sample_room_count"]=len(room_poses)
        output["first_room_times_s"]=first_events
        output["success"]=bool(run["success"] and len(room_poses)==5 and run["touchdown"]["ground_contact"])
    except InvalidFlight as exc:
        status=str(exc)
        output.update(success=False,touchdown=None)
    finally:
        output.update(layout=layout,seed=seed,method=method,wind=wind,guard=guard,
                      physical_status=status,compensate=compensate,**plant.metrics())
        plant.close()
    return output


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", type=int, default=8)
    cli.add_argument("--workers", type=int, default=10)
    cli.add_argument("--out",type=Path,default=Path("results-3d"))
    cli.add_argument("--preflight",action="store_true")
    args=cli.parse_args()
    if args.preflight:
        tasks=[("shallow",0,"near_entry",False,True,True),("shallow",0,"near_entry",False,False,True),("shallow",0,"near_entry",True,True,True),("shallow",0,"near_entry",True,True,False)]
    else:
        tasks=[(layout,seed,method,wind,True,True) for layout in LAYOUTS
               for seed in range(args.seeds) for method in ("near","near_entry") for wind in (False,True)]
        tasks.extend((layout,seed,"near_entry",False,False,True) for layout in LAYOUTS for seed in range(args.seeds))
        tasks.extend((layout,seed,method,True,True,False) for layout in LAYOUTS
                     for seed in range(args.seeds) for method in ("near","near_entry"))
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(flight,tasks))
    with gzip.open(args.out/"traces.json.gz","wt") as stream:
        json.dump(rows,stream,separators=(",",":"))
    summaries=[{k:v for k,v in row.items() if k not in ("trace",)} for row in rows]
    (args.out/"records.json").write_text(json.dumps(summaries,indent=2)+"\n")
    for row in summaries:
        print(row["layout"],row["seed"],row["method"],row["wind"],row["guard"],row["compensate"],
              row["physical_status"],row.get("entered_rooms"),row["success"],
              round(row["physical_sim_time_s"],2),flush=True)


if __name__=="__main__":
    main()
