"""Fit one or two hard deflections together while preserving other measured light sources."""
from itertools import combinations
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.linalg import solve

from finite_chains import factory
from light_competition import Template
from wcte.counting import track_counting


class WithSoftLight:
    """Evaluate derivatives of the charged track in the presence of the same nuisance light."""
    def __init__(self,original,offset):
        self.original=original
        self.offset=offset

    def score(self,mu,ix):
        return self.original.score(mu+self.offset,ix)

    def __getattr__(self,name):
        return getattr(self.original,name)


def point(r,event):
    return (2.*(.65*np.asarray(r['charge_by_module'])+.35*np.asarray(r['joint_by_module'])).sum()
            -(r['dimension']+len(r['clocks']))*np.log(max(2,len(event.pmt_ids)))
            -r.get('scattering_cost',0.)+r.get('visible_charge_credit',0.)+r.get('resolved_ring_credit',0.))


def nuisance(trial):
    parts,x=trial['_transport']
    boundary=1+2*len(parts)
    t=trial['_template']
    keep=trial.get('_kept',t.core_groups)
    if any(min(g)<boundary<=max(g) for g in keep) or t.shapes.shape[0]<boundary:
        return None
    detached=tuple(tuple(i-boundary for i in g) for g in keep if min(g)>=boundary)
    selected=np.arange(boundary,len(t.amplitudes))
    base_dim=trial.get('_hard_dimension',7*len(parts)+3)
    extra=max(0,t.dimensions-base_dim)
    rates=trial['_rates'][:,selected]
    ctr=t.center[:,selected-1] if len(selected) else np.empty((len(t.shapes[0]),0))
    clocks=np.unique(t.time_groups[selected-1],return_inverse=True)[1] if len(selected) else np.zeros(0,int)
    amps=np.unique(t.intensity_groups[selected],return_inverse=True)[1] if len(selected) else np.zeros(0,int)
    limits={}
    for j,group in enumerate(np.unique(t.intensity_groups[selected])):
        if group in t.limits:
            limits[2+j]=t.limits[group]
    return rates,ctr,clocks,amps,limits,extra,detached,t.shapes[selected]


def candidates(choice,trial,soft,limit=2):
    from chain_sources import paths
    from local_interaction import projected
    from scattering_modes import transport
    from joined_segments import arc
    from charge_starts import recoil_start
    from value_only_receiver import kernel
    from charge_probe import charge_state
    from balanced_search import feasible
    parts,params=trial['_transport'];params=np.asarray(params)
    data=transport(choice,parts,params)
    if data is None:return {}
    m,arcs,_=data
    qscale=np.exp(params[-2])
    mu=qscale*m.primary_cache[1]+np.exp(params[-1])*m.bg+soft[0].sum(1)
    _,gradient=m.obs.score(mu,m.ix)
    common=np.column_stack([m.primary_cache[3],m.bg,m.primary_cache[1],soft[0]])
    w=(1.-m.obs.r)/(1.+1./m.obs.shape)/np.maximum(mu,.035)
    cols=[];features=[]
    for h,a in enumerate(arcs):
        if not a['core'].any():continue
        tail=sum((b['gp'].sum(0) for b in arcs[h+1:]),start=np.zeros((len(m.pos),3)))
        for dep,pivot,basis in zip(a['where'],a['pivots'],a['bases']):
            later=a['u']>dep
            if not later.any():continue
            D=[]
            for g in basis:
                motion=np.cross(g,a['points'][later]-pivot)
                col=np.einsum('ijk,ik->j',a['gp'][later],motion)+a['ga'][later].sum(0)@g
                col+=tail@np.cross(g,a['end']-pivot)
                D.append(col)
            features.append((h,dep,basis));cols.extend(D)
    if not features:return {}
    d=projected(np.column_stack(cols),common,w)
    # Simultaneously fit deflections at all proposed break locations. Opposite
    # successive deflections can be nearly invisible when scanned one at a time.
    H=(d.T*w)@d;G=d.T@(-gradient)
    paths0=[p for p,_ in paths(params[:-2])]
    model_cache={};out={}
    for k in (1,2):
        if len(parts)+k>4:continue
        plans=[]
        for active in combinations(range(len(features)),k):
            if any(features[l][0]==features[r][0] and abs(features[l][1]-features[r][1])<.11 for l,r in combinations(active,2)):continue
            ix=np.array([s for i in active for s in (2*i,2*i+1)])
            # A broad prior prevents an unobserved rotation from choosing the
            # direction of a charged daughter. The parent geometry was profiled above.
            precision=H[np.ix_(ix,ix)]+np.eye(2*k)/(.5**2)
            u=np.linalg.solve(precision,G[ix])
            z=u.reshape(k,2)
            norms=np.linalg.norm(z,axis=1)
            if np.min(norms)<.45*track_counting.get().merge_angle_rad:continue
            z=z*np.minimum(1.,.85/np.maximum(norms,1.e-8))[:,None]
            v=z.ravel()
            merit=float(G[ix]@v-.5*v@precision@v)
            plans.append((merit,active,z))
        for _,which,steps in sorted(plans,key=lambda p:-p[0])[:7]:
            for scale in (.65,1.15):
                legs=[];masses=[]
                for h,(parent,sp) in enumerate(zip(paths0,parts)):
                    changes=[(features[i][1],features[i][2],step) for i,step in zip(which,steps) if features[i][0]==h]
                    R=np.eye(3);prev=0.
                    for end,basis,step in [*changes,(1.,None,None)]:
                        leg=arc(parent,prev,end)
                        if leg is None:break
                        leg[3:6]=R@leg[3:6];leg[6:9]=R@leg[6:9]
                        legs.append(leg[3:]);masses.append(sp)
                        if basis is not None:R=R@Rotation.from_rotvec(scale*(step@basis)).as_matrix()
                        prev=end
                    if prev<1.:break
                if len(legs)!=len(parts)+k:continue
                masses=tuple(masses)
                if masses not in model_cache:model_cache[masses]=factory(choice.event,choice.model.bg,masses,4)
                test=model_cache[masses]
                x=recoil_start(test,np.r_[params[:3],*legs,params[-2:]])
                if x is None or not feasible(test,x) or test.hardware_margin(x)<=1.e-6:continue
                ll,rate,cores=charge_state(test,x,integrate=kernel)
                corrected=rate+soft[0].sum(1)
                val=test.obs.score(corrected,test.ix)[0]
                out.setdefault(k,[]).append((val,masses,x))
    return {k:sorted(r,key=lambda o:-o[0])[:limit] for k,r in out.items()}


def fit_joint(choice,parts,start,soft,restricted,*,elastic_chart=None,inelastic_chart=None,
              track_chart=None,model_factory=factory):
    from track_coordinates import fit
    from elastic_changes import ElasticPath
    from balanced_search import feasible
    from physical_pulse import components
    from chain_sources import paths
    from lineage_support import group_sections
    from threshold_light import fit_replacement
    from dataclasses import replace

    offset=soft[0].sum(1)
    m=model_factory(choice.event,choice.model.bg,parts,8)
    m.obs=WithSoftLight(m.obs,offset)
    from inelastic_path import InelasticPath
    if track_chart is not None:
        chart = track_chart(m,start)
    elif restricted == 'inelastic':
        chart = (inelastic_chart or InelasticPath)(m,start)
    else:
        chart = (elastic_chart or ElasticPath)(m,start) if restricted else None
    _,x=fit(m,start,30,43,full_likelihood=True,chart=chart,check_initial=True)
    if not feasible(m,x) or m.hardware_margin(x)<=1.e-6:return None
    fine=model_factory(choice.event,choice.model.bg,parts,16)
    # Compare the two transport integrals on the same charge likelihood.
    fine.obs=WithSoftLight(fine.obs,offset)
    state=fine(x,True)
    delta=abs(state['ll']-m(x,True)['ll'])
    if delta>.045:
        higher=model_factory(choice.event,choice.model.bg,parts,32);higher.obs=WithSoftLight(higher.obs,offset)
        next_state=higher(x,True)
        if abs(next_state['ll']-state['ll'])>.045:return None
        fine,state=higher,next_state
    rates,times=components(choice.event,fine,state,separate_knockon=True,all_receivers=True)
    nh=rates.shape[1]-1
    mu=np.column_stack([rates,soft[0]])
    clocks=np.column_stack([times,soft[1]])
    mass=mu.sum(0)
    outside=tuple(tuple(nh+1+i for i in g) for g in soft[6])
    sections=tuple((1+2*i,) for i in range(len(parts)))+outside
    # The aperture chart constrains the full model through bounds.
    dim=len(chart.initial)-1 if chart is not None and track_chart is None else fine.dimension
    shapes=mu.T/np.maximum(mass[:,None],1.e-300)
    shapes[nh+1:]=soft[7]
    family=('inelastic_intervals' if restricted=='inelastic' else 'joint_elastic' if restricted else 'joint_charged')
    if outside:family='detached_and_'+family
    template=Template(family,shapes,clocks,mass,sections,
             np.r_[np.zeros(nh,int),1+soft[2]],dim+soft[5],soft[4],
             np.r_[0,np.ones(nh,int),2+soft[3]])
    initial=choice.fit(template,iterations=20)
    if initial is None:return None
    support=[r['gate_pmt_support'] for r in initial['neighborhoods']]
    sets=group_sections([p for p,_ in paths(x[:-2])],support[:len(parts)])
    if not sets and not outside:return None
    groups=tuple(tuple(1+2*i for i in g) for g in sets)+outside
    if groups!=tuple(sections):
        template=replace(template,core_groups=groups)
        initial=choice.fit(template,iterations=18)
        if initial is None:return None
    kept=[j for j,v in enumerate(initial['neighborhoods']) if v['gate_pmt_support']>=choice.minimum]
    initial['count']=len(kept)
    initial['neighborhoods']=[initial['neighborhoods'][i] for i in kept]
    for key,f in initial['fractions'].items():
        remain=f[:,1+np.asarray(kept,int)]
        initial['fractions'][key]=np.column_stack([1.-remain.sum(1),remain])
    initial.update(parameters=x,particles=parts,order=fine.order//2,_transport=(parts,x),_hard_dimension=dim,
                   _kept=tuple(groups[j] for j in kept),label=template.label+'_'+str(len(parts)))
    return initial


def compare(choice,trials,optics=None):
    from inelastic_path import bridges
    records={}
    for t in trials:
        if '_transport' not in t or t['count'] not in (1,2):continue
        parts,_=t['_transport']
        if len(parts)>2:continue
        s=nuisance(t)
        if s is None:continue
        idx=t['count'],bool(s[6])
        if idx not in records or point(t,choice.event)>point(records[idx][0],choice.event):records[idx]=t,s
    out=[]
    for t,soft in records.values():
        parts,x=t['_transport']
        if soft[0].shape[1]:
            base=fit_joint(choice,parts,np.asarray(x),soft,False)
            if base is not None:
                out.append(base)
                if point(base,choice.event)>point(t,choice.event):t=base
        additions=candidates(choice,t,soft)
        if len(parts)==2 and optics is not None:
            gaps=bridges(choice,t,soft,optics)
            if gaps:
                _,masses,theta=gaps[0]
                extra=fit_joint(choice,masses,theta,soft,'inelastic')
                if extra is not None:out.append(extra)
        if len(parts)>=2:
            simple=fit_joint(choice,parts,np.asarray(x),soft,'inelastic')
            if simple is not None:out.append(simple)
        for basins in additions.values():
            for _,parts,x in basins[:1]:
                rival=fit_joint(choice,parts,x,soft,False)
                if rival is not None:out.append(rival)
                if rival is not None and len(parts)<=3:
                    simple=fit_joint(choice,parts,rival['parameters'],soft,'inelastic')
                    if simple is not None:out.append(simple)
    return out
