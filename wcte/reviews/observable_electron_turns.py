"""Infer local countable turns of an outgoing electron from its fitted light and water transport."""
from functools import lru_cache
import math
import numpy as np
from numba import njit
from scipy.special import ndtri, logsumexp
from scipy.stats import qmc

from local_interaction import direction_chart
from lookup import cap
from material import bounded_path, material
from wcte.counting import track_counting


@lru_cache(maxsize=256)
def scattering_nodes(n):
    # The integration domain and sequence are identical for every track.
    u=qmc.Sobol(d=2*n,scramble=True,seed=71293).random_base2(6)
    return ndtri(np.clip(u,1.e-10,1.-1.e-10)).reshape(len(u),n,2)


def kinematics(particle,p):
    from source import trajectory, moment_table, polynomial
    table=material(particle)
    try:
        p=bounded_path(p,table['maximum_range_mm'])
    except ValueError:
        return None
    ran=1000.*p[9]
    length=min(ran*p[10],max(0.,ran-table['margin_mm']))
    if length<10.:return None
    n=int(np.ceil(length/5.));step=length/n
    edges=np.linspace(0.,length,n+1)
    mid=.5*(edges[:-1]+edges[1:])
    scatter=table['scatter_at'](ran-edges)
    sigma=np.sqrt(np.maximum(0.,np.diff(scatter)))
    e=table['energy_at'](ran-mid)
    beta=1.-(1.+e/table['mass'])**-2
    grid,*coeff=moment_table()
    light=np.array([[polynomial(b,grid,a)[0] for a in coeff] for b in beta])
    theta=light[:,1]/np.maximum(light[:,0],1.e-15)
    chromatic=np.maximum(0.,light[:,2]/np.maximum(light[:,0],1.e-15)-theta**2)
    # The finite photocathode term is applied to each path element at its
    # actual PMT distance. Local angular diffusion within the element is integrated.
    variance=np.radians(1.2)**2+chromatic+sigma**2/6.
    points,axis,_,_=trajectory(p,mid/max(.0001,1000.*p[9]*p[10]))
    return points,axis,theta,variance,light[:,0]*step,sigma,step


@njit(cache=True)
def draw_paths(reference,axis,theta,var,lum,sigma,step,random,frame,cut):
    m,n,_=random.shape
    tangent=np.zeros((m,n,3));point=np.zeros_like(tangent)
    groups=np.zeros((m,n),np.int64)
    total=lum.sum()
    center=(reference.T@lum)/total
    lookback=int(math.floor(10./step+1.e-9))
    for h in range(m):
        drift=np.zeros((n+1,2))
        for j in range(n):drift[j+1]=drift[j]+sigma[j]*random[h,j]
        av=np.zeros(2)
        for j in range(n):av+=.5*lum[j]*(drift[j]+drift[j+1])/total
        endpoints=np.zeros((n+1,3))
        for j in range(n+1):
            ref=axis[min(j,n-1)]
            planar=(drift[j]-av)@frame
            planar-=np.dot(planar,ref)*ref
            r=np.linalg.norm(planar)
            endpoints[j]=math.cos(r)*ref+math.sin(r)/max(r,1.e-14)*planar
        reset=0;group=0
        for j in range(n):
            tangent[h,j]=endpoints[j]+endpoints[j+1]
            tangent[h,j]/=max(1.e-12,np.linalg.norm(tangent[h,j]))
            if j:point[h,j]=point[h,j-1]+.5*step*(tangent[h,j-1]+tangent[h,j])
            groups[h,j]=group
            left=max(reset,j+1-lookback)
            cos=min(endpoints[j]@endpoints[j+1],endpoints[left]@endpoints[j+1])
            if cos<cut:group+=1;reset=j+1
        cen=point[h].T@lum/total
        for j in range(n):point[h,j]+=center-cen
    return point,tangent,groups


@njit(cache=True)
def flux(pos,norm,points,axes,theta,var,lum,labels,partition=False):
    m,n,_=points.shape;nr=len(pos)
    groups=int(labels.max())+1 if partition else 1
    values=np.zeros((m,groups,nr))
    for h in range(m):
        for j in range(n):
            direction=axes[h,j]
            group=labels[h,j] if partition else 0
            for i in range(nr):
                dx=pos[i,0]-points[h,j,0];dy=pos[i,1]-points[h,j,1];dz=pos[i,2]-points[h,j,2]
                r2=dx*dx+dy*dy+dz*dz
                inv=1./math.sqrt(max(r2,1.e-9))
                co=min(1.,max(-1.,(dx*direction[0]+dy*direction[1]+dz*direction[2])*inv))
                v=var[j]+360./max(r2,1.e4)
                res=math.acos(co)-theta[j]
                if res*res>38.*v:continue
                acceptance=cap(-(norm[i,0]*dx+norm[i,1]*dy+norm[i,2]*dz)*inv)[0]
                normal=math.sqrt(v)*max(.05,math.sin(theta[j]))*math.exp(-.5*v)
                values[h,group,i]+=lum[j]*acceptance*math.exp(-.5*res*res/v)/(normal*(r2+1.e4))
    return values


def estimate(choice,t,g,path,signal_share):
    from photon_partition import photon_numbers
    from profiled_pulse import orientation_scores, measurement
    rules=track_counting.get();model=choice.model
    info=kinematics('electron',path)
    if info is None:return None
    ref,ax,theta,var,lum,sigma,step=info
    if np.sum(lum)<=1.e-8:return None
    from electron_elastic_scattering import stratified_increments
    random,prior=stratified_increments(path,sigma,step,rules.merge_angle_rad)
    pts,tan,labels=draw_paths(ref,ax,theta,var,lum,sigma,step,random,
                              direction_chart(path[3:6]),rules.merge_cosine)
    if labels.max()==0:return None
    nr=len(model.pos)
    # Preserve the fitted mean charge envelope while resolving fluctuations
    # of one electron in that envelope, a conditional Fermi–Eyges trajectory.
    total=flux(model.pos,model.normals,pts,tan,theta,var,lum,labels)[:,0]
    field=t['_rates'];template=t['_template'];comp=field[:,list(g)].sum(1)
    expectation=prior@total
    mean_scale=np.divide(comp,expectation,out=np.zeros(nr),where=expectation>1.e-17)
    samples=total*mean_scale
    dark=expectation<=1.e-17
    samples[:,dark]=comp[dark]
    centers=template.center+np.asarray(t['clocks'])[template.time_groups]
    tau=(field[:,list(g)]*centers[:,np.asarray(g)-1]).sum(1)/np.maximum(1.e-20,comp)
    rest=[i for i in range(field.shape[1]) if i not in g]
    base=np.column_stack([field[:,rest],comp])
    center=np.column_stack([centers[:,np.array(rest[1:],dtype=int)-1],tau])
    # The tube pattern and charge are allowed to favor one scattering history.
    # The pulse times carry their fitted common-clock calibration in this test.
    loglik=orientation_scores(samples,base,center,*measurement(choice.selection),choice.time_weight)
    weighted=loglik+np.log(prior)
    post=np.exp(weighted-logsumexp(weighted))
    # Recompute the separate interval fields only for trajectories that carry
    # appreciable posterior probability and only on measured receivers.
    order=np.argsort(-post);upto=np.searchsorted(np.cumsum(post[order]),.9999)+1
    sel=order[:upto];weight=post[sel];weight/=weight.sum()
    deposits=flux(model.pos[model.ix],model.normals[model.ix],pts[sel],tan[sel],theta,var,lum,labels[sel],True)
    nphot=photon_numbers(model.q)
    result=[]
    for j,h in enumerate(sel):
        bins=int(labels[h].max())+1
        rates=deposits[j,:bins]
        sums=rates.sum(0)
        lengths=np.bincount(labels[h],weights=lum,minlength=bins)
        rel=np.broadcast_to((lengths/lengths.sum())[:,None],rates.shape).copy()
        np.divide(rates,sums,out=rel,where=sums>1.e-16)
        # Compute conditional occupancy under the measured pulse's PE count.
        # PMT fractions at overlapping intersections still sum to the incoming share.
        shares=np.clip(rel*signal_share[None,:],0.,1.)
        support=(-np.expm1(nphot[None,:]*np.log1p(-np.minimum(shares,1.-1.e-15)))).sum(1)
        keep=support>=rules.min_track_pmts
        result.append((weight[j],int(keep.sum()),shares[keep].T,support[keep]))
    counts=np.bincount([k for _,k,_,_ in result],weights=[w for w,_,_,_ in result])
    mode=int(np.argmax(counts))
    resolved_counts=counts.copy()
    if mode >= 2:
        from visible_probability import joint_tail, tail

        threshold=rules.min_unique_pmts
        for weight, count, shares, support in result:
            if count < 2 or min(support) >= 2. * threshold:
                continue
            first, second, *others=np.argsort(support)
            success=joint_tail(shares[:,first],shares[:,second],nphot,threshold)
            # A union bound also covers histories with more than two intervals.
            for other in others:
                presence=-np.expm1(nphot*np.log1p(-np.minimum(shares[:,other],1.-1.e-15)))
                success-=1.-tail(presence,threshold)
            lost=weight*(1.-max(0.,success))
            resolved_counts[count]-=lost
            resolved_counts[1]+=lost
        mode=int(np.argmax(resolved_counts))
    norm=counts[mode]
    if mode<1:return None
    if mode==1 and norm==0.:
        support=-np.expm1(nphot*np.log1p(-np.minimum(signal_share,1.-1.e-15))).sum()
        return signal_share[:,None],np.asarray([support]),resolved_counts
    shares=sum(w*s for w,k,s,u in result if k==mode)/norm
    support=sum(w*u for w,k,s,u in result if k==mode)/norm
    return shares,support,resolved_counts


def electron_fields(t):
    """Yield the emitting electron columns inside each reported group."""
    from chain_sources import paths
    found=list(t.get('_electron_paths',()))
    hadron_columns = set()
    if '_transport' in t:
        particles,x=t['_transport']
        for h,((p,_),species) in enumerate(zip(paths(np.asarray(x)[:-2]),particles)):
            column = 1 + 2*h
            if species == 'electron':
                found.append(((column,), p))
            else:
                hadron_columns.add(column)
    hadron_columns.update(c for c, (species, _) in t.get('_wall_direct_geometry', {}).items() if species != 'electron')
    if t.get('branch_particle')=='electron' and 'branch_path' in t:
        found.append(((t['_rates'].shape[1]-2,),t['branch_path']))
    done=set();groups=t.get('_kept',t['_template'].core_groups)
    for g,p in found:
        ids=set(g).difference(hadron_columns)
        if not ids:
            continue
        for i,group in enumerate(groups):
            if i not in done and ids.issubset(group):
                done.add(i)
                yield i,tuple(c for c in group if c in ids),np.asarray(p)
                break


def electron_share(choice, row, columns, pooled):
    from prompt_ownership import ownership

    t = row['_template']
    selection = choice.selection
    ix = choice.model.ix
    phases = t.center + np.asarray(row['clocks'])[t.time_groups]
    mask = np.array([sum(1 << int(column) for column in columns)], dtype=np.int64)
    fractions, _ = ownership(selection.time, selection.gate, row['_rates'][ix], phases[ix], selection.width[ix],
                             selection.obs.offsets, selection.obs.coefficients, mask)
    return np.minimum(pooled, fractions[:, columns].sum(1))


def partition(choice,t):
    if not t['count'] or '_template' not in t:return t
    from photon_partition import photon_numbers

    old=t['fractions']['prompt']
    sets={};posterior={};unresolved=set()
    groups = t.get('_kept', t['_template'].core_groups)
    wall_start = t.get('_wall_return_start', t['_rates'].shape[1])
    photons = None
    for i,columns,p in electron_fields(t):
        g = tuple(groups[i])
        if g == t.get('_shared_residual_group'):
            continue
        # An unresolved charged path can pool more than one emitter. Its
        # companions stay in the original ring when testing electron turns.
        rest = [c for c in g if c < wall_start and c not in columns]
        pooled = old[:, i + 1]
        signal = electron_share(choice, t, columns, pooled) if rest else pooled
        if photons is None:
            photons = photon_numbers(choice.model.q)
        if signal @ photons < 2*choice.minimum:
            continue
        out=estimate(choice,t,columns if rest else g,p,signal)
        if out is None:continue
        s,u,c=out;posterior[i]=c
        if s.shape[1]<=1:
            continue
        if rest:
            # Keep the electron interval next to its companions in the
            # existing ring. Only separately measured electron light moves.
            extra = s[:, :-1] if max(columns) < min(rest) else s[:, 1:]
            anchor = np.maximum(0., pooled - extra.sum(axis=1))
            s = np.column_stack([anchor, extra])
            unique = np.maximum(0., 2.*s - pooled[:, None])
            separate = -np.expm1(photons[:, None] * np.log1p(-np.minimum(unique, 1.-1.e-14))).sum(axis=0)
            if np.any(separate < choice.minimum):
                continue
            u = -np.expm1(photons[:, None] * np.log1p(-np.minimum(s, 1.-1.e-14))).sum(axis=0)
            sets[i] = s, u
            continue
        new_section = g == (t.get('_recovered_section_column'),)
        disputed = t['count'] <= 2 and c[s.shape[1]] < 2. * c[1]
        if new_section or disputed:
            # Require a separately measured part of every proposed interval
            # before subdividing the newly recovered electron's light.
            unique = np.maximum(0.,2.*s - s.sum(axis=1,keepdims=True))
            separate = -np.expm1(photons[:,None]
                                 * np.log1p(-np.minimum(unique,1.-1.e-14))).sum(axis=0)
            if np.any(separate<choice.minimum):
                if new_section:
                    continue
                unresolved.add(i)
        sets[i]=(s,u)
    if not sets:return t
    rings=[];support=[];unions=[]
    for j,r in enumerate(t['neighborhoods']):
        if j not in sets:rings.append(old[:,j+1]);support.append(r)
        else:
            a,b=sets[j]
            if j in unresolved:
                unions.append((len(rings),len(rings)+len(b),r))
            rings.extend(a.T);support.extend(dict(gate_pmt_support=float(z)) for z in b)
    share=np.column_stack(rings)
    return dict(t,label='electron_turns_'+t['label'],count=len(rings),neighborhoods=support,
                fractions={'prompt':np.column_stack([1.-share.sum(1),share])},electron_turn_posterior=posterior,
                _unresolved_electron_turns=tuple(unions) if len(rings)<=4 else ())


def consolidate_reported_turns(row):
    """Recombine an unresolved interval in the already selected charge model."""
    unions = row.get('_unresolved_electron_turns', ())
    if not unions:
        return row
    before = row['fractions']['prompt']
    shares, support = [before[:,0]], []
    original = row['neighborhoods']
    start = 0
    for first, stop, neighborhood in unions:
        shares.extend(before[:,start+1:first+1].T)
        support.extend(original[start:first])
        shares.append(before[:,first+1:stop+1].sum(1))
        support.append(neighborhood)
        start = stop
    shares.extend(before[:,start+1:].T)
    support.extend(original[start:])
    return dict(row, label='consolidated_'+row['label'], count=len(support), neighborhoods=support,
                fractions={'prompt':np.column_stack(shares)}, _unresolved_electron_turns=())
