"""Fit the number and locations of localized elastic deflections inside a finite track."""
import numpy as np

from finite_chains import factory
from local_interaction import direction_chart


def water_recoil(water, target, remaining, cosine):
    """Map the incoming range through a two-body recoil in the target rest frame."""
    rg=float(np.clip(1000.*remaining,0.,water['maximum_range_mm']))
    m=water['mass'];E=m+float(water['energy_at'](rg))
    pa=np.sqrt(max(1.e-15,(E-m)*(E+m)))
    A=E+target;B=pa*cosine;D=m*m+target*E
    denom=A*A-B*B
    pb=(B*D+A*np.sqrt(max(0.,D*D-m*m*denom)))/denom
    Eb=np.hypot(m,pb)
    if Eb-m<=water['energy'][0]:
        return 1.e-7,0.,0.
    r=float(water['range_at'](Eb-m))*.001
    slope=float(water['range_at'](Eb-m,1))*.001
    dg=A-pa*Eb/max(pb,1.e-14)*cosine
    dE=(target-Eb+E/pa*pb*cosine)/dg
    dcos=pa*pb/dg
    return r,slope*dE*float(water['energy_at'](rg,1))*1000.,slope*dcos


class ElasticPath:
    """Share one width and propagate energy through CSDA loss and a two-body recoil."""
    def __init__(self,model,start,target=None):
        from material import material
        from conservation import ISOBARS,U,ELECTRON
        self.water=material(model.particles[0])
        self.target=ISOBARS[16][0]*U-8.*ELECTRON if target is None else target
        self.model=model
        self.z=start[2]
        self.directions=[]
        self.frames=[]
        self.cached=None
        points=[*start[:2],np.log(start[9]),start[11],*start[-2:]]
        limits=[*model.bounds[:2],tuple(np.log(model.bounds[9])),model.bounds[11],*model.bounds[-2:]]
        remaining=start[9]
        for i in range(len(model.particles)):
            offset=3+9*i
            direction=start[offset:offset+3].copy()
            direction/=np.linalg.norm(direction)
            if i:
                remaining=self.recoil(remaining,float(direction@self.directions[-1]))[0]
            self.directions.append(direction)
            self.frames.append(direction_chart(direction))
            fraction=np.clip(start[offset+6]*start[offset+7]/max(remaining,.00001),.001,.995 if i+1<len(model.particles) else 1.)
            points.extend([0.,0.,fraction])
            limits.extend([(-1.5,1.5),(-1.5,1.5),(.0005,.997 if i+1<len(model.particles) else 1.)])
            remaining*=1.-fraction
        self.initial=np.asarray(points)
        self.bounds=np.asarray(limits)

    def recoil(self,remaining,cosine):
        # In the target rest frame (E+M)E' - p p' cos(theta) = m² + M E.
        return water_recoil(self.water,self.target,remaining,cosine)

    def full(self,y):
        if self.cached is not None and np.array_equal(y,self.cached[0]):
            return self.cached[1:]
        n=len(self.directions);d=len(y);x=np.zeros(5+9*n)
        J=np.zeros((len(x),d));marg=np.empty(n);dmargin=np.empty((n,d))
        x[:3]=[*y[:2],self.z];J[:2,:2]=np.eye(2)
        x[-2:]=y[4:6];J[-2:,4:6]=np.eye(2)
        remaining=np.exp(y[2]);der=np.zeros(d);der[2]=remaining
        previous=None
        for i,(direction,axes) in enumerate(zip(self.directions,self.frames)):
            a=6+3*i;j=3+9*i
            u=direction+y[a:a+2]@axes;norm=np.linalg.norm(u);u=u/norm
            du=np.zeros((3,d));du[:,a:a+2]=(axes-(axes@u)[:,None]*u[None,:]).T/norm
            if previous is not None:
                v,dv=previous
                co=u@v
                remaining,ds,dc=self.recoil(remaining,float(co))
                der=ds*der+dc*(u@dv+v@du)
            x[j:j+3]=u;J[j:j+3]=du
            x[j+6:j+9]=[remaining,y[a+2],y[3]]
            J[j+6]=der;J[j+7,a+2]=1.;J[j+8,3]=1.
            marg[i]=remaining-self.model.bounds[j+6][0];dmargin[i]=der
            der=der*(1.-y[a+2]);der[a+2]-=remaining
            remaining*=1.-y[a+2]
            previous=u,du
        self.cached=y.copy(),x,J,marg,dmargin
        return self.cached[1:]


def insert_leg(x,section,portion):
    a=3+9*section
    leg=x[a:a+9].copy()
    first=leg.copy();first[7]*=portion
    next_leg=leg.copy()
    next_leg[6]=leg[6]*(1.-leg[7]*portion)
    next_leg[7]=leg[6]*leg[7]*(1.-portion)/next_leg[6]
    return np.r_[x[:a],first,next_leg,x[a+9:]]


def scan(choice,model,base):
    """For each candidate junction, solve its two angular score equations after profiling common parameters."""
    from balanced_search import feasible
    from geometry import core_fraction_of_path
    from chain_sources import paths
    from value_only_receiver import seed_log_likelihood
    from photon_partition import photon_numbers
    x0=base
    pool=[]
    for i,(parent,_) in enumerate(paths(x0[:-2])):
        luminous=core_fraction_of_path(parent,model.particles[i])
        if luminous*parent[9]*parent[10]<.025:continue
        for fraction in (.18,.38,.60,.82):
            x=insert_leg(x0,i,fraction*luminous)
            chart=ElasticPath(model,x)
            z=chart.initial
            x,J,marg,_=chart.full(z)
            if min(marg)<0. or model.hardware_margin(x)<=0.:continue
            state=model(x,True)
            eff,bg=np.exp(x[-2:])
            _,signal,_,jac=model.primary_cache
            mu=np.maximum(eff*signal+bg*model.bg,1.e-12)
            h=np.column_stack([eff*jac,eff*signal,bg*model.bg])@J
            w=(1.-model.obs.r)/(1.+1/model.obs.shape)/np.maximum(mu,.02)
            newloc=6+3*(i+1)
            new=h[:,newloc:newloc+2].copy()
            # Under the no-jump hypothesis both tangents may move together.
            h[:,newloc-3:newloc-1]+=new
            keep=np.ones(len(z),dtype=bool);keep[newloc:newloc+3]=False
            common=h[:,keep]
            from local_interaction import projected
            new=projected(new,common,w)
            grad=new.T@(-model.obs.score(mu,model.ix)[1])
            shift=np.linalg.solve((new.T*w)@new+np.eye(2)/.5**2,grad)
            turn=np.linalg.norm(shift)
            shift*=min(1.,.85/max(turn,1.e-9))
            for scale in (.70,1.25):
                y=z.copy();y[newloc:newloc+2]=shift*scale
                x,_,marg,_=chart.full(y)
                if min(marg)<0. or not feasible(model,x) or model.hardware_margin(x)<=1.e-6:continue
                pool.append((seed_log_likelihood(model,x),x.copy()))
    return sorted(pool,key=lambda r:-r[0])


def compare(choice,particle,beam,existing,maximum=3):
    from balanced_search import feasible
    from lineage_support import compare as measure
    from track_coordinates import fit
    from value_only_receiver import seed_log_likelihood
    if beam[0] is None or beam[3]['count']!=1:return []
    x=beam[1]['parameters']
    result=[]
    for n in range(1,maximum+1):
        parts=(particle,)*n
        probe=factory(choice.event,choice.model.bg,parts,4)
        if n==1:candidates=[(0.,x)]
        else:
            candidates=scan(choice,probe,x)
        for trial in existing:
            if tuple(trial.get('particles',()))!=parts or trial.get('parameters') is None:continue
            original=np.asarray(trial['parameters'])
            ch=ElasticPath(probe,original);start,_,marg,_=ch.full(ch.initial)
            if np.min(marg)>=0. and feasible(probe,start) and probe.hardware_margin(start)>1.e-6:
                candidates.append((seed_log_likelihood(probe,start),start))
        if not candidates:break
        best=None
        for _,start in sorted(candidates,key=lambda r:-r[0])[:2]:
            m=factory(choice.event,choice.model.bg,parts,8)
            chart=ElasticPath(m,start)
            _,theta=fit(m,start,27,39,full_likelihood=True,chart=chart,check_initial=True)
            if not feasible(m,theta) or m.hardware_margin(theta)<=1.e-6:continue
            med=factory(choice.event,choice.model.bg,parts,16)
            state=med(theta,True)
            if abs(state['ll']-m(theta,True)['ll'])>.04:
                fine=factory(choice.event,choice.model.bg,parts,32)
                ref=fine(theta,True)
                if abs(ref['ll']-state['ll'])>.04:continue
                med,state=fine,ref
            if best is None or state['ll']>best[0]:
                best=(state['ll'],theta,med,state,len(chart.initial))
        if best is None:break
        _,x,med,state,dimension=best
        t=measure(choice,med,state)
        if t is not None:
            # The separately profiled response coordinate follows the same
            # convention as the other finite charged-transport models.
            cost=dimension-1
            t['dimension']=cost
            from dataclasses import replace
            t['_template']=replace(t['_template'],dimensions=cost)
            t['_hard_dimension']=cost
            t.update(label='elastic_changes_'+str(n),parameters=x,particles=parts,order=med.order//2)
            result.append(t)
    return result
