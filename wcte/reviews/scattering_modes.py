"""Transport correlated Coulomb deflections through finite, counted charged paths."""
import math
import numpy as np
from numba import njit
from wctering.receiver.point_source import cap

@njit(cache=True)
def response(pos,normals,points,axes,optics,weights,gradient):
    n=len(points);m=len(pos);values=np.zeros((n,m));gp=np.zeros((n,m,3));ga=np.zeros((n,m,3))
    for j in range(n):
        ux,uy,uz=axes[j];theta,ft=optics[j,:2];iv=1./optics[j,6]
        for i in range(m):
            x,y,z=pos[i,0]-points[j,0],pos[i,1]-points[j,1],pos[i,2]-points[j,2]
            dist2=x*x+y*y+z*z; dist=math.sqrt(max(dist2,.01));rx,ry,rz=x/dist,y/dist,z/dist
            co=min(.999999999,max(-.999999999,ux*rx+uy*ry+uz*rz));dt=math.acos(co)-theta
            exponent=.5*dt*dt*iv
            if exponent>30.:continue
            nx,ny,nz=normals[i];mu=-nx*rx-ny*ry-nz*rz;ap,da=cap(mu)
            if ap<=1.e-10:continue
            v=weights[j]*ft*ap*math.exp(-exponent)/(dist2+1.e4);values[j,i]=v
            if not gradient:continue
            angle=dt*iv/math.sqrt(max(1.e-12,1.-co*co));inc=da/(dist*ap);rad=2.*dist/(dist2+1.e4)
            gp[j,i,0]=v*(inc*(nx+mu*rx)+rad*rx-angle*(ux-co*rx)/dist)
            gp[j,i,1]=v*(inc*(ny+mu*ry)+rad*ry-angle*(uy-co*ry)/dist)
            gp[j,i,2]=v*(inc*(nz+mu*rz)+rad*rz-angle*(uz-co*rz)/dist)
            ga[j,i,0]=v*angle*(uy*rz-uz*ry);ga[j,i,1]=v*angle*(uz*rx-ux*rz);ga[j,i,2]=v*angle*(ux*ry-uy*rx)
    return values,gp,ga


def transport(choice, particles, parameters):
    from chain_sources import paths
    from finite_chains import factory
    from local_interaction import direction_chart
    from material import material
    from source import trajectory, material_panels, states, angular_rule, moment_table, rule
    from wcte.counting import track_counting

    m=factory(choice.event,choice.model.bg,particles,8)
    state=m(parameters,True)
    arcs=[]
    for (path,_),particle in zip(paths(parameters[:-2]),particles,strict=True):
        water=material(particle)
        r=1000.*path[9]
        length=r*path[10]
        edge=float(np.clip((r-water['margin_mm'])/length,0.,1.))
        intervals=min(8,max(1,int(np.ceil(edge*length/70.))))
        boundaries=np.linspace(0.,edge,intervals+1)
        impulses=.5*(boundaries[:-1]+boundaries[1:]) if edge>0. else np.array([])
        # Each slice contains a sum of independent one-centimetre deflections
        # conditional on remaining below the configured local scattering cut.
        steps=length*np.diff(boundaries)/10.
        ranges=np.clip(r-length*boundaries,0.,water['maximum_range_mm'])
        variance=np.maximum(0.,np.diff(water['scatter_at'](ranges)))
        var_cm=variance/np.maximum(steps,1.e-9)
        z=track_counting.get().merge_angle_rad**2/(2.*np.maximum(var_cm,1.e-14))
        var_cm*=1.-z/np.maximum(np.expm1(np.minimum(z,100.)),1.e-300)*np.where(z<100.,1.,0.)
        stdev=np.sqrt(np.maximum(0.,steps*var_cm))

        cuts=np.unique(np.r_[material_panels(path,edge,water),impulses])
        lo=cuts[:-1];delta=np.diff(cuts);nodes,weights=rule(4)
        u=(lo[:,None]+delta[:,None]*nodes).ravel()
        w=(delta[:,None]*weights).ravel()*length*state['response']
        points, axes, _, _=trajectory(path,u)
        optics=states(path,u,water['distance'],water['energy_at'].c,water['scatter_at'].c,
                      *angular_rule(),False,water['mass'],water['index'],*moment_table(),water['margin_mm'])
        value,gp,ga=response(m.pos,m.normals,points,axes,optics,w,True)
        end=trajectory(path,np.ones(1))[0][0]
        pivots,tangents,*_=trajectory(path,impulses) if len(impulses) else (np.empty((0,3)),np.empty((0,3)))
        bases=[direction_chart(a) for a in tangents]
        arcs.append(dict(points=points,axes=axes,optics=optics,w=w,value=value,gp=gp,ga=ga,
                         u=u,core=u<edge,pivots=pivots,where=impulses,bases=bases,sigma=stdev,
                         steps=steps,end=end))
    columns=[]
    for i,a in enumerate(arcs):
        downstream=sum((b['gp'].sum(0) for b in arcs[i+1:]),start=np.zeros((len(m.pos),3)))
        for cut,pivot,frame,sigma in zip(a['where'],a['pivots'],a['bases'],a['sigma']):
            mask=a['u']>cut
            derivative=np.cross(a['points'][mask,None]-pivot,a['gp'][mask])+a['ga'][mask]
            rotation=derivative.sum(0)+np.cross(a['end']-pivot,downstream)
            columns.append(rotation@frame.T*sigma)
    if not columns:
        return None
    return m,arcs,np.column_stack(columns)


def linear_step(m, design, mu, residual):
    # Account for uncertainty in the unperturbed measured track when adding a
    # scattering mode. Orthogonalization keeps a change of overall light yield,
    # vertex, mean angle or range from being rewarded a second time.
    from local_interaction import projected
    _x,signal,_,jac=m.primary_cache
    nuisance=np.column_stack([m.bg,signal,jac])
    w=(1.-m.obs.r)/(1.+1./m.obs.shape)/np.maximum(mu,.01)
    d=projected(design,nuisance,w)
    H=np.eye(d.shape[1])+(d.T*w)@d
    mode=np.linalg.solve(H,d.T@residual)
    return mode,float(np.linalg.slogdet(H)[1])


def bent_light(model, arcs, coordinates):
    from scipy.spatial.transform import Rotation
    from wctering.likelihood.geometry import NORMALS,UPPER
    from wcte.counting import track_counting

    fields=[]
    offset=np.zeros(3)
    z=0
    cost=0.
    for a in arcs:
        pts=a['points'].copy()+offset
        axes=a['axes'].copy()
        end=a['end'].copy()+offset
        R=np.eye(3)
        previous=np.zeros(3)
        translated=offset.copy()
        for threshold,pivot,basis,sigma,steps in zip(a['where'],a['pivots'],a['bases'],a['sigma'],a['steps']):
            step=coordinates[z:z+2].copy()
            z+=2
            # An integrated, unresolved bend cannot exceed the local cut in
            # each traversed centimetre of the material.
            max_turn=min(.8,track_counting.get().merge_angle_rad*max(steps,1.e-6))
            step*=min(1.,max_turn/max(sigma*np.linalg.norm(step),1.e-12))
            cost+=step@step
            vector=R@(sigma*(step@basis))
            pivot_new=translated+R@(pivot-previous)
            twist=Rotation.from_rotvec(vector).as_matrix()
            mask=a['u']>=threshold
            pts[mask]=pivot_new+(pts[mask]-pivot_new)@twist.T
            axes[mask]=axes[mask]@twist.T
            end=pivot_new+twist@(end-pivot_new)
            R=twist@R
            previous,translated=pivot,pivot_new
        if np.any(pts@NORMALS.T>1000.*UPPER+.01):
            return None
        values,_,_=response(model.pos,model.normals,pts,axes,a['optics'],a['w'],False)
        fields.extend((values[a['core']].sum(0),values[~a['core']].sum(0)))
        offset=end-a['end']
    return np.stack(fields),cost


def alternatives(choice,trials):
    from dataclasses import replace
    from predictive_score import log_probabilities
    from threshold_light import fit_replacement

    buckets={}
    for t in trials:
        if '_transport' not in t or not t.get('time_fit'):
            continue
        key=t['count']
        point=2*(t['charge']+.35*(t['joint']-t['charge']))-(t['dimension']+len(t['clocks']))*np.log(max(2,len(choice.event.pmt_ids)))
        buckets.setdefault(key,[]).append((point,t))
    cache={}
    extra=[]
    for rows in buckets.values():
        for _,t in sorted(rows,key=lambda pair:-pair[0])[:2]:
            particles,x=t['_transport']
            key=tuple(particles),tuple(x)
            if key not in cache:
                cache[key]=transport(choice,particles,np.asarray(x))
            if cache[key] is None:
                continue
            model,arcs,design=cache[key]
            template=t['_template']
            rates=t['_rates'];fields=rates[:,1:1+2*len(arcs)].T
            default=np.stack([b['value'][where].sum(0) for b in arcs for where in (b['core'],~b['core'])])
            scale=fields.sum()/max(default.sum(),1.e-12)
            mu=rates.sum(1)
            _,negative=log_probabilities(model.obs,mu,model.ix)
            coordinate,volume=linear_step(model,scale*design,mu,-negative)
            fitted=bent_light(model,arcs,coordinate)
            if fitted is None:
                continue
            bent,cost=fitted
            # Preserve the independently calibrated nominal normalization.
            # Only the change of detector exposure from the bent track moves
            # signal between PMTs.
            change=scale*(bent-default)
            new=np.maximum(fields+change,0.)
            shapes=template.shapes.copy()
            totals=new.sum(1);active=totals>1.e-12
            shapes[1:1+len(new)][active]=new[active]/totals[active,None]
            amplitude=t['ring_amplitudes'].copy()
            amplitude[1:1+len(new)]=totals
            rival=replace(template,label='scattered_'+t['label'],shapes=shapes,amplitudes=amplitude)
            v=fit_replacement(choice,rival,t.get('_kept',rival.core_groups))
            if v is not None and all(s['gate_pmt_support']>=choice.minimum for s in v['neighborhoods']):
                v['_transport']=t['_transport']
                v['_hard_dimension']=t.get('_hard_dimension',7*len(particles)+3)
                v.update(scattering_cost=float(cost+volume),scattering_modes=len(coordinate))
                extra.append(v)
    return extra
