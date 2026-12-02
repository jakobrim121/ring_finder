"""Test a localized change of direction, energy and range on a measured charged path."""
import numpy as np


def direction_chart(axis):
    t = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    t /= np.linalg.norm(t)
    return np.stack([t,np.cross(axis,t)])


def projected(source, reference, weight):
    """Remove response, background and common trajectory changes in the Fisher metric."""
    root = np.sqrt(weight)
    common = reference*root[:,None]
    norms = np.linalg.norm(common, axis=0)
    common = common[:,norms>1.e-10] / norms[norms>1.e-10]
    u, s, _ = np.linalg.svd(common, full_matrices=False)
    u = u[:,s>max(s.max(initial=0.)*1.e-5,1.e-8)]
    a = root[:,None]*source
    return (a-u@(u.T@a))/root[:,None]


def split_candidates(choice, particles, x):
    from balanced_search import feasible
    from chain_sources import paths
    from chain_soft_search import split
    from charge_probe import charge_state
    from finite_chains import factory
    from geometry import core_fraction_of_path
    from material import material
    from source import trajectory
    from value_only_receiver import kernel
    from wcte.counting import track_counting

    receiver = choice.model
    parent = factory(choice.event, receiver.bg, particles, 6)
    state = parent(x, True)
    efficiency, diffuse = np.exp(x[-2:])
    _, light, _, jac = parent.primary_cache
    mu=np.maximum(efficiency*light+diffuse*parent.bg,1.e-12)
    _, negative_score=parent.obs.score(mu,parent.ix)
    weight=(1.-parent.obs.r)/(1.+1./parent.obs.shape)/np.maximum(mu,.02)
    common=np.column_stack([parent.bg,light,jac])
    arcs=[a for a,_ in paths(x[:-2])]
    cut=track_counting.get()
    records=[]
    for index,(arc,mass) in enumerate(zip(arcs,particles,strict=True)):
        occupancy=(1.-parent.obs.no_source(state['means_hit'],state['posterior'][index+1].clip(0.,1.))).sum()
        if occupancy < cut.min_track_pmts:
            continue
        edge=core_fraction_of_path(arc,mass)
        if edge*arc[9]*arc[10] < .016:
            continue
        masses=tuple(particles[:index+1])+(mass,)+tuple(particles[index+1:])
        model=factory(choice.event,receiver.bg,masses,4)
        for loc in (.25,.5,.75):
            halves=split(arc,loc*edge,mass,mass,1.)
            if halves is None:
                continue
            prefix, child=halves
            frame=direction_chart(child[:3])
            sections=[p[3:] for p in arcs[:index]]+[prefix,child]+[p[3:] for p in arcs[index+1:]]
            start=np.r_[x[:3],*sections,x[-2:]]
            offset=3+9*(index+1)
            def coordinates(step):
                result=start.copy()
                leg=result[offset:offset+9]
                axis=child[:3]+step[:2]@frame
                leg[:3]=axis/np.linalg.norm(axis)
                leg[3:6]=child[3:6]-(child[3:6]@leg[:3])*leg[:3]
                length=child[6]*child[7]*np.exp(step[3])
                leg[6]=np.clip(child[6]*np.exp(step[2]),.001*material(mass)['margin_mm']*.5,
                               .001*material(mass)['maximum_range_mm']*.999999)
                leg[7]=np.clip(length/leg[6],.0001,1.)
                return result
            def render(y):
                return charge_state(model,coordinates(y),integrate=kernel)[1]
            # Tilts are in the fitted tangent plane. Log-range and log-length
            # allow the outgoing charged particle to lose kinetic energy.
            displacement=np.array([.035,.035,.08,.08])
            units=np.eye(4)*displacement
            design=np.column_stack([(render(s)-render(-s))/(2.*h) for s,h in zip(units,displacement)])
            design=projected(design,common,weight)
            hessian=(design.T*weight)@design
            # Local scales regularize directions that this event cannot measure.
            prior=np.diag(1./np.array([.7,.7,.65,.65])**2)
            gradient=design.T@(-negative_score)
            step=np.linalg.solve(hessian+prior,gradient)
            step[:2]*=min(1.,.9/max(np.linalg.norm(step[:2]),1.e-12))
            step[2:]=np.clip(step[2:],-.9,.7)
            if np.arctan(np.linalg.norm(step[:2])) < .5*cut.merge_angle_rad:
                continue
            for factor in (.5,1.):
                candidate=coordinates(factor*step)
                if not feasible(model,candidate) or model.hardware_margin(candidate)<=1.e-5:
                    continue
                ll,mean,cores=charge_state(model,candidate,integrate=kernel)
                probabilities=[(1-model.obs.no_source(mean[model.ix],
                                np.clip(c[model.ix]/mean[model.ix],0.,1.))).sum() for c in cores]
                if min(probabilities) < cut.min_track_pmts:
                    continue
                records.append((float(ll),masses,candidate,index,loc))
    return sorted(records,key=lambda record:-record[0])


def interactions(choice, particle, beam, pair):
    from balanced_search import feasible
    from finite_chains import factory
    from lineage_support import compare
    from track_coordinates import fit

    parents=[]
    if beam[0] is not None and beam[3]['count']==1:
        parents.append(((particle,),np.asarray(beam[1]['parameters'])))
    if pair is not None:
        parents.append((tuple(pair['particles']),np.asarray(pair['parameters'])))
    results=[]
    for particles,x in parents:
        candidates=split_candidates(choice,particles,x)
        if not candidates:
            continue
        _,masses,start,section,location=candidates[0]
        model=factory(choice.event,choice.model.bg,masses,8)
        _,theta=fit(model,start,20,29,full_likelihood=True,check_initial=True)
        if not feasible(model,theta) or model.hardware_margin(theta)<=1.e-5:
            theta=start
        fine=factory(choice.event,choice.model.bg,masses,16)
        state=fine(theta,True)
        if abs(model(theta,True)['ll']-state['ll'])>.03:
            finer=factory(choice.event,choice.model.bg,masses,32)
            better=finer(theta,True)
            if abs(better['ll']-state['ll'])>.03:
                continue
            fine,state=finer,better
        result=compare(choice,fine,state)
        if result is not None:
            result.update(label='localized_interaction',parameters=theta,particles=masses,
                          section=section,seed_fraction=location,order=fine.order//2)
            results.append(result)
    return results
