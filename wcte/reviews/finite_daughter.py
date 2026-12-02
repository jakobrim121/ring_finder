"""Fit competing charged-particle interpretations of an isolated optical ridge."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from scipy.optimize import minimize

from local_interaction import direction_chart
from simultaneous_turns import point


def seeds(choice,trial,column,geometry,particles=('electron','pion','proton')):
    from charge_starts import allowed_chord
    from material import material
    from optical_calorimeter import energy_yield,sensitivity
    from source import trajectory
    from value_only_receiver import receiver_values
    from geometry import hardware_margin
    m=choice.model
    g,index=geometry
    center=np.asarray(g['vertices'][index])*1.e-3
    axis=np.asarray(g['axes'][index]);axis=axis/np.linalg.norm(axis)
    opening=np.radians(g['openings_deg'][index])
    width=np.clip(np.log(np.radians(g['widths_deg'][index])),*m.bounds[11])
    chord=allowed_chord(center,axis)
    if chord is None:return []
    acceptance,_=sensitivity(m,g,index)
    grid,_,yield_curve=energy_yield()
    N=float(trial['ring_amplitudes'][column])
    ecal=float(np.interp(N/max(1.e-20,acceptance),yield_curve,grid))
    parent=trial.get('_transport')
    eff=np.exp(parent[1][-2]) if parent else m.response
    other=trial['_rates'].sum(1)-trial['_rates'][:,column]
    out=[]
    for species in particles:
        w=material(species)
        flo=float(w['energy'][0]+.2);lo=float(w['energy_at'](w['margin_mm']))
        beta=min(.999,1./(w['index']*np.cos(min(.73,opening))))
        kinetic=w['mass']*(1./np.sqrt(1.-beta**2)-1.)
        if species=='electron':
            energies=[max(flo,ecal),max(lo+2.,ecal)]
        else:
            energies=[max(lo+5.,kinetic),max(flo,kinetic*.82),max(lo+10.,kinetic*1.18)]
        vals=[]
        for e in energies:
            if e>w['energy'][-1]*.99:continue
            ran=float(w['range_at'](e))*.001
            if ran<.002:continue
            # Determine the local PE per unit length at this speed and acceptance.
            small=np.r_[center,axis,np.zeros(3),ran,min(.006,.003/ran),width]
            unit=eff*receiver_values(m.pos,m.normals,small,3,species).sum()*1000.
            inferred=N/max(1.e-12,unit)
            full=chord[1]-chord[0]
            sizes=[(min(ran,full*.995),True)]
            if species!='electron' or ran>full:
                sizes+=[(min(.996*ran,.995*full,max(.008,inferred)),False)]
            for length,stop in sizes:
                if length<.002:continue
                birth=center+np.clip(-.5*length,chord[0]+.0005,chord[1]-length-.0005)*axis
                path=np.r_[birth,axis,np.zeros(3),ran,min(length/ran,1.),width]
                if hardware_margin(path)<=1.e-6:continue
                flux=eff*length*1000.*receiver_values(m.pos,m.normals,path,6,species)
                ll=m.obs.score(other+flux.sum(0),m.ix)[0]
                vals.append((ll,path,bool(stop and length>=ran*.9999)))
        if vals:
            by_mode={}
            for v in vals:
                if v[2] not in by_mode or v[0]>by_mode[v[2]][0]:by_mode[v[2]]=v
            for ll,path,stop in by_mode.values():out.append((ll,species,path,stop))
    return sorted(out,key=lambda o:-o[0])


def geometry_fit(choice,trial,c,species,start,stop,*,below_margin=False,keep_clocks=False,guide=None):
    from fixed_pulse_field import prepare as prepare_pulse, profile as pulse_profile
    from geometry import hardware_margin
    from material import material
    from physical_pulse import wavefront
    from source import raw
    from timed_track_fit import interval_flight
    from value_only_receiver import receiver_values
    from wctering.likelihood.geometry import NORMALS,UPPER
    m=choice.model
    old=trial['_template'];base=trial['_rates']
    if (old.intensity_groups==old.intensity_groups[c]).sum()!=1:return None
    xclock=np.asarray(trial['clocks'])
    tbase=old.center+xclock[old.time_groups]
    tc=int(old.time_groups[c-1])
    if (old.time_groups==tc).sum()!=1:return None
    # A detached ridge gets its own fitted clock and intensity law. The
    # other sources, their individual clocks and the diffuse component stay
    # in the same likelihood throughout the comparison.
    other=np.delete(base,c,axis=1)
    ot=np.delete(tbase,c-1,axis=1)
    selection=choice.selection
    weights = choice.receiver_weights
    if weights is not None:
        from predictive_score import log_probabilities
    pulse_data=(selection.hit,selection.time,*selection.gate,selection.width,
                m.obs.offsets,m.obs.coefficients,m.obs.r,m.obs.p2)
    fixed_pulse=prepare_pulse(selection.hit,selection.time,*selection.gate,ot,other[:,1:],selection.width)
    other_total=other[:,1:].sum(1)
    parent=trial.get('_transport')
    gain=np.exp(parent[1][-2]) if parent else m.response
    directions=direction_chart(start[3:6])
    full_event=SimpleNamespace(pmt_positions_mm=m.pos)
    water=material(species)
    minr=max(.0008,float(water['range_at'](water['energy'][0]+.1))*.001)
    maxr=(.9999*water['margin_mm'] if below_margin else .998*water['maximum_range_mm'])*.001
    init=np.r_[start[:3],0.,0.,np.log(start[9]),np.log(max(.00011,start[10])),start[11],xclock[tc],0.,0.]
    bounds=[(-1.95,1.95)]*3+[(-1.5,1.5)]*2+[(np.log(minr),np.log(maxr)),
            (0.,0.) if stop else (np.log(.0001),0.),tuple(m.bounds[11]),(choice.selection.gate[0]-24.,choice.selection.gate[1]+1.),
            (-2.,1.),(-.7,.6)]
    if guide is not None:
        origin,axis,span=guide
        init[:3]=np.clip((start[:3]-origin)@axis,*span),0.,0.
        bounds[:3]=[span,(0.,0.),(0.,0.)]
    if stop:init[6]=0.
    if below_margin:init[5]=np.clip(init[5],*bounds[5])
    unit=start[3:6]
    def coordinates(z):
        p=start.copy();v=unit+z[3:5]@directions;n=np.linalg.norm(v);u=v/n
        p[:3]=z[:3];p[3:6]=u;p[9:11]=np.exp(z[5:7]);p[11]=z[7]
        J=np.zeros((12,8));J[:3,:3]=np.eye(3);J[3:6,3:5]=(directions-(directions@u)[:,None]*u).T/n
        if guide is not None:
            p[:3]=origin+z[0]*axis
            J[:3,:3]=0.
            J[:3,0]=axis
        J[9,5]=p[9];J[10,6]=p[10];J[11,7]=1.
        return p,J
    def evaluate(z,order=5,report=False):
        p,J=coordinates(z)
        if report:
            light=receiver_values(m.pos,m.normals,p,order,species)
        else:
            light,der=raw(m.pos,m.normals,p,order,False,species)
        length=1000.*p[9]*p[10];signal=gain*length*light
        shape=signal.sum(0)
        sky_scale, other_scale = np.exp(z[9:11])
        sky, fixed = sky_scale * other[:,0], other_scale * other_total
        total=sky+fixed+shape
        # Use one differentiable midpoint wavefront during optimization.
        # The final comparison restores separate time moments of the core and tail.
        arrive,dtime,_,_=interval_flight(full_event,p,species)
        joint,dmu,dt,d_sky,d_fixed=pulse_profile(*pulse_data,other[:,0],sky_scale,fixed_pulse,other_scale,
                                                 shape,arrive+z[8],weights)
        if weights is None:
            ll,ng=m.obs.score(total,m.ix)
        else:
            by_receiver, ng = log_probabilities(m.obs, total, m.ix)
            ll = weights @ by_receiver
            ng = weights * ng
        end=p[:3]+.001*length*p[3:6]
        viol=np.maximum(NORMALS@p[:3]-UPPER+.002,0.)
        v1=np.maximum(NORMALS@end-UPPER+.002,0.)
        score=.65*ll+.35*joint.sum()-2.e5*(viol@viol+v1@v1)
        if report:
            baseline=other*np.r_[sky_scale,np.full(other.shape[1]-1,other_scale)]
            return score,signal,z,p,baseline
        h=.35*dmu-.65*ng
        dx=(h@der.sum(0))*(gain*length)
        brightness=h@shape
        dx[9]+=brightness/p[9];dx[10]+=brightness/p[10]
        dx+=.35*dt@dtime
        gradient=np.r_[dx@J,.35*dt.sum(),.35*d_sky-.65*(ng@sky),.35*d_fixed-.65*(ng@fixed)]
        # Straight segment containment against the tank planes. The full
        # PMT-dome intersection is checked independently on the final path.
        de=(np.eye(3,8) if guide is None else J[:3])+length*.001*J[3:6]
        de[:,5]+=length*.001*p[3:6];de[:,6]+=length*.001*p[3:6]
        if guide is None:
            gradient[:3]-=4.e5*viol@NORMALS
        else:
            gradient[:8]-=4.e5*(viol@NORMALS)@J[:3]
        gradient[:8]-=4.e5*(v1@NORMALS)@de
        return -score/m.total,-gradient/m.total
    opt=minimize(evaluate,init,jac=True,method='L-BFGS-B',bounds=bounds,
                 options=dict(maxiter=36,maxls=17,ftol=2.e-8,gtol=1.e-5))
    preferred=opt.x
    if not np.isfinite(opt.fun) or opt.fun>evaluate(init)[0] or hardware_margin(coordinates(preferred)[0])<=1.e-6:
        preferred=init
    ll,signal,z,p,b=evaluate(preferred,16,True)
    ll2,signal2,*_=evaluate(preferred,32,True)
    if not np.isfinite(ll2) or abs(ll2-ll)>.075:return None
    arrival=wavefront(m.pos,m.normals,p,species,order=8)[0]
    # Replacing one free optical geometry by a stopping path costs seven
    # shape coordinates (xyz, direction, range, width). An interrupted path
    # also fits its travelled fraction. Absolute response supplies its yield.
    mass=signal2.sum(1)
    if mass.sum()<1.:return None
    shapes=old.shapes.copy()
    center=old.center.copy()
    ag=old.intensity_groups[c];limits=dict(old.limits);limits[ag]=(mass.sum(),mass.sum())
    depths=old.dimensions-2*int(guide is not None)
    g=trial.get('_kept',old.core_groups)
    if below_margin:
        shapes[c]=signal2.sum(0)/mass.sum()
        center[:,c-1]=arrival[1]
        new=replace(old,label='profiled_below_'+species+'_'+trial['label'],shapes=shapes,
                    amplitudes=np.insert(b.sum(0),c,mass.sum()),center=center,core_groups=g,
                    dimensions=depths-int(stop),limits=limits)
    else:
        shapes[c]=signal2[0]/max(mass[0],1.e-300)
        shapes=np.vstack([shapes,signal2[1]/max(mass[1],1.e-300)])
        center[:,c-1]=arrival[0];center=np.column_stack([center,arrival[1]])
        amp=np.insert(b.sum(0),c,mass[0]);amp=np.r_[amp,mass[1]]
        if (c,) not in g:g=(*g,(c,))
        new=replace(old,label='profiled_'+species+'_'+trial['label'],shapes=shapes,amplitudes=amp,
                    center=center,time_groups=np.r_[old.time_groups,tc],core_groups=g,
                    intensity_groups=np.r_[old.intensity_groups,ag],dimensions=depths-int(stop),limits=limits)
    clocks = xclock.copy() if keep_clocks else None
    if clocks is not None:
        clocks[tc] = z[8]
    out=choice.fit(new,iterations=24,initial_clocks=clocks)
    if out is None:return None
    ix=[i for i,row in enumerate(out['neighborhoods']) if row['gate_pmt_support']>=choice.minimum]
    out['_kept']=tuple(g[i] for i in ix);out['count']=len(ix);out['neighborhoods']=[out['neighborhoods'][i] for i in ix]
    for name,f in out['fractions'].items():
        keep=f[:,1+np.asarray(ix,int)];out['fractions'][name]=np.column_stack([1.-keep.sum(1),keep])
    out.update(daughter_particle=species,daughter_range_mev=float(water['energy_at'](1000.*p[9])),
               daughter_path=p,
               _base_sections=trial.get('_base_sections',len(parent[0]) if parent else 0),
               scattering_cost=trial.get('scattering_cost',0.))
    paths=[(g,y) for g,y in trial.get('_electron_paths',[]) if c not in g]
    if species=='electron' and not below_margin:
        paths.append(((c,),p.copy()))
    out['_electron_paths']=paths
    out['_ridge_paths']={**trial.get('_ridge_paths',{}),c:(species,p.copy(),7 if stop else 8)}
    branch = trial.get('_retained_branch')
    if branch is not None and c not in (branch[0], branch[0] + 1):
        out['_retained_branch'] = branch
    if parent and c>=1+2*len(parent[0]):
        out['_transport']=parent
        out['_hard_dimension']=trial.get('_hard_dimension',7*len(parent[0])+3)
    return out


def interrupted_electron(choice, reference, column, hadron):
    """Test abrupt electron emission loss for a short, near-saturated cone."""
    from material import material

    species = hadron['daughter_particle']
    if species not in ('pion', 'proton'):
        return None
    hadron_water = material(species)
    gamma = 1. + hadron['daughter_range_mev'] / hadron_water['mass']
    path = hadron['daughter_path'].copy()
    if gamma < 5. or path[10] >= 1./3.:
        return None
    distance = path[9]*path[10]
    electron = material('electron')
    remaining = min(.998*electron['maximum_range_mm']*.001, electron['margin_mm']*.001+1.35*distance)
    if distance >= remaining:
        return None
    # A large bremsstrahlung loss or deflection can end the initial visible
    # arc while its pre-interaction energy would allow a much longer range.
    path[9:11] = remaining, distance/remaining
    trial = geometry_fit(choice, reference, column, 'electron', path, False)
    if trial is not None:
        trial['label'] = 'interrupted_' + trial['label']
    return trial


def compare(choice,trials,geometries):
    best={}
    for t in trials:
        if '_template' not in t:continue
        temp=t['_template']
        available=[]
        for group in t.get('_kept',temp.core_groups):
            if len(group)!=1:continue
            c=group[0];g=geometries.get(temp.shapes[c].tobytes())
            if g is not None:available.append((c,g))
        if not available:continue
        k=t['count']
        if k not in best or point(t,choice.event)>point(best[k][0],choice.event):best[k]=t,available
    out=[]
    for t,available in best.values():
        # The least luminous independent ridge carries the uncertain count.
        c,g=min(available,key=lambda cg:t['ring_amplitudes'][cg[0]])
        starts=seeds(choice,t,c,g)
        seen=set()
        for _,species,p,stop in starts:
            if species in seen:continue
            seen.add(species)
            trial=geometry_fit(choice,t,c,species,p,stop)
            if trial is not None:out.append(trial)
    return out
