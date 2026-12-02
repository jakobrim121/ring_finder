"""Fit straight charged intervals with independent kinetic energies at nuclear interactions."""
import numpy as np
from local_interaction import direction_chart


class InelasticPath:
    """Two entrance coordinates, a common angular resolution, and a range and length per interval."""
    def __init__(self,model,start):
        self.z=start[2]
        self.frames=[]
        self.axes=[]
        count=len(model.particles)
        paths=np.asarray(start[3:-2]).reshape(count,9)
        width=np.average(paths[:,8],weights=np.maximum(paths[:,6]*paths[:,7],1.e-8))
        q=[*start[:2],width,*start[-2:]]
        limits=[*model.bounds[:2],model.bounds[11],*model.bounds[-2:]]
        for j,p in enumerate(paths):
            u=p[:3]/np.linalg.norm(p[:3])
            self.axes.append(u);self.frames.append(direction_chart(u))
            rb=model.bounds[9+9*j]
            q.extend([0.,0.,np.log(np.clip(p[6],*rb)),np.clip(p[7],.0001,1.)])
            limits.extend([(-1.6,1.6),(-1.6,1.6),np.log(rb),(.0001,1.)])
        self.initial=np.array(q);self.bounds=np.array(limits);self.cached=None

    def full(self,y):
        if self.cached is not None and np.array_equal(y,self.cached[0]):return self.cached[1:]
        k=len(self.axes);n=len(y);x=np.zeros(5+9*k)
        J=np.zeros((len(x),n));x[:3]=*y[:2],self.z
        J[:2,:2]=np.eye(2);x[-2:]=y[3:5];J[-2:,3:5]=np.eye(2)
        # The allowed CSDA fraction is bounded directly in the optimizer.
        # Return its remaining path as a physical nonnegative constraint.
        margin=np.empty(k);derivative=np.zeros((k,n))
        for i,(u,axes) in enumerate(zip(self.axes,self.frames)):
            j=5+4*i;col=3+9*i
            v=u+y[j:j+2]@axes;norm=np.linalg.norm(v);v/=norm
            r=np.exp(y[j+2]);f=y[j+3]
            x[col:col+3]=v
            x[col+6:col+9]=[r,f,y[2]]
            J[col:col+3,j:j+2]=(axes-(axes@v)[:,None]*v).T/norm
            J[col+6,j+2]=r;J[col+7,j+3]=1.;J[col+8,2]=1.
            margin[i]=r*(1.-f)
            derivative[i,j+2]=margin[i];derivative[i,j+3]=-r
        self.cached=y.copy(),x,J,margin,derivative
        return self.cached[1:]


def bridges(choice,trial,soft,optics):
    """Nominate a short emitting track connecting a fitted incoming/outgoing pair."""
    from chain_sources import paths
    from charge_starts import recoil_start
    from charge_probe import charge_state
    from material import material
    from finite_chains import factory
    from value_only_receiver import kernel
    from wcte.counting import track_counting
    parts,x=trial['_transport']
    if len(parts)!=2:return []
    x=np.asarray(x);m=choice.model
    before,after=[p for p,_ in paths(x[:-2])]
    common=np.asarray(before[:3])
    u=before[3:6];v=after[3:6]
    bl=before[9]*before[10];al=after[9]*after[10]
    models={};candidates=[]
    width=before[11]
    margin=track_counting.get().merge_cosine
    nuisance=soft[0].sum(1)
    # The external light beyond each contact supplies two attachment points.
    # Try the chord between them and the directions of observed conical ridges.
    observed=[]
    for geom,_ in optics.values():
        for ax,op in zip(geom['axes'],geom['openings_deg']):
            if ax@u>margin or ax@v>margin:continue
            if not any(ax@a>.975 for a,o in observed):observed.append((ax,np.radians(op)))
    for b in (.035,.085,.18):
        remaining=bl-b
        if remaining<.009:continue
        birth=common+remaining*u
        for a in (.035,.085,.18):
            if al-a<.009:continue
            target=common+bl*u+a*v
            delta=target-birth;length=np.linalg.norm(delta)
            if length<.012:continue
            contact=delta/length
            modes=[(contact,None)]
            modes.extend((ax,op) for ax,op in observed if ax@contact>.65)
            for axis,opening in modes:
                if axis@u>margin or axis@v>margin:continue
                for species in dict.fromkeys((parts[0],parts[1],'pion')):
                    table=material(species)
                    # Use the optical opening, or transport the incident speed
                    # to the new mass until the endpoint energies are profiled.
                    if opening is None:
                        incoming=material(parts[0])
                        e=incoming['energy_at'](max(0.,(before[9]-remaining)*1000.))
                        kinetic=e*table['mass']/incoming['mass']
                    else:
                        beta=np.clip(1./(table['index']*np.cos(min(.725,opening))),.05,.996)
                        kinetic=table['mass']*(1./np.sqrt(1.-beta*beta)-1.)
                    min_energy=table['energy_at'](table['margin_mm'])
                    energy=np.clip(max(kinetic,min_energy+5.),table['energy'][0]+.01,.995*table['energy'][-1])
                    ran=float(table['range_at'](energy))*.001
                    if not np.isfinite(ran) or ran<length:continue
                    final=after.copy();final[6:9]=0.
                    final[9]=max(.0002,after[9]-a);final[10]=(al-a)/final[9]
                    first=before.copy();first[6:9]=0.;first[10]=remaining/first[9]
                    interior=np.r_[axis,np.zeros(3),ran,length/ran,width]
                    masses=parts[0],species,parts[1]
                    proto=models.setdefault(masses,None)
                    if proto is None:
                        proto=factory(choice.event,m.bg,masses,3);models[masses]=proto
                    old=np.r_[common,first[3:],interior,final[3:],x[-2:]]
                    if np.any(old[10:-2:9]>1.):continue
                    # Run the full recoil/containment check only for the most
                    # promising measured starts. Retain the same length whenever
                    # the unseen residual nuclear energy shifts a fitted range.
                    mu=charge_state(proto,old,integrate=kernel)[1]+nuisance
                    candidates.append((m.obs.score(mu,m.ix)[0],masses,old))
    finalists=[]
    for score,parts,y in sorted(candidates,key=lambda item:-item[0]):
        if any(parts==other[1] and abs(y[9]*y[10]-other[2][9]*other[2][10])<.035 for other in finalists):continue
        m0=models[parts];y=recoil_start(m0,y)
        if y is None or m0.hardware_margin(y)<=1.e-5:continue
        mu=charge_state(m0,y,integrate=kernel)[1]+nuisance
        finalists.append((m.obs.score(mu,m.ix)[0],parts,y))
        if len(finalists)>=4:break
    return sorted(finalists,key=lambda row:-row[0])[:1]
