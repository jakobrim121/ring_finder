"""Compete directly emitting cones with sub-margin charged light in the same event."""
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp


def shapes_for_ring(model, receiver, optical, geometry, ring):
    from charge_starts import allowed_chord
    from directional_shower import geometry_modes, shower
    from material import material
    from residual_joint_optics import path_from_geometry
    from timed_charged_light import projected_aperture
    from wctering.seeding.coherent_timing import C, N_GROUP

    try:
        path = path_from_geometry(geometry,ring-1)
    except ValueError:
        path = None
    water = material('electron')
    response_high=float(np.exp(model.bounds[-2][1]))
    # The maximum coherent path and light output of a lepton whose birth energy
    # is below the margin. Compare three energy quadrature points and marginalize
    # the alternatives as different views of the same uncounted emission.
    options=[]
    for birth,axis in (geometry_modes(path,water['margin_mm']/1000.) if path is not None else ()):
        for fraction in (.32,.68,.99):
            values,clock=shower(receiver,birth,axis,fraction,12)
            strength=float(values.sum())
            if strength>1.e-15:
                options.append(dict(shape=values/strength,time=clock,cap=response_high*strength,
                                    kind='soft',npar=6,scale=model.response*strength))
    vertex=np.asarray(geometry['vertices'][ring-1])
    delta=model.pos-vertex
    radius=np.maximum(np.linalg.norm(delta,axis=1),1.)
    incidence=-np.sum(delta*model.normals,axis=1)/radius
    diffuse=projected_aperture(incidence[:,None])[:,0]/(radius**2+10000.)
    amplitude=float(optical.amplitudes[ring])
    diffuse=np.maximum(diffuse,0.); diffuse/=max(diffuse.sum(),1.e-30)
    options.append(dict(shape=diffuse,time=N_GROUP*radius/C,cap=np.inf,kind='diffuse',npar=4,scale=amplitude))
    options.append(dict(shape=optical.shapes[ring],time=optical.center[:,ring-1],cap=np.inf,
                        kind='ring',npar=8,scale=amplitude))
    return options


def study(event, particle, bank):
    from coupled_model import Model
    from light_competition import Competition,optical_template,Template
    from wctering.likelihood.geometry import common_background
    from wcte.counting import optical_sources_resolved,track_counting
    from value_seed_beam_candidate import fit as beam_fit
    from physical_pulse import components
    from short_kink import matched

    if 1 not in bank or len(event.pmt_ids)!=len(np.unique(event.pmt_ids)) or not event.timing_selection.get('prompt_window_ns'):
        return []
    bg=common_background(np.asarray(bank[1]['vertices'][0]))
    model=Model(event.pmt_ids,event.charges_pe,bg,('muon',),4,2)
    full=SimpleNamespace(pos=model.pos,normals=model.normals,ix=np.arange(len(model.pos)))
    choice=Competition(event,model,prompt=True,module_charge=True)
    beam,state,_,beam_record=beam_fit(event,bg,particle,budget=56,delta_scale=0.)
    trials=[]
    def add(trial, label, families, npar, nsoft=0):
        if trial is None:return
        support=[float(r['gate_pmt_support']) for r in trial['neighborhoods']]
        if any(s<track_counting.get().min_track_pmts for s in support): return
        trials.append(dict(k=len(support),family=label,types=families,d=npar,
                       q=trial['charge_by_module'].tolist(),j=trial['joint_by_module'].tolist(),
                       support=support,clocks=trial['clocks'].tolist(),shapes=len(families),soft=nsoft))
    if beam is not None and beam_record['count']==1:
        btrial=matched(choice,beam,state,((0,),),'finite beam')
        if btrial is not None:add(btrial,'finite beam',['beam'],int(beam.dimension)+1)
        rates,ct=components(event,beam,state,separate_knockon=True,all_receivers=True)
        ba=rates.sum(0);bs=rates.T/np.maximum(ba[:,None],1.e-300)
    else: beam=None
    for k,geometry in bank.items():
        optical=optical_template(model,geometry,'optical')
        if optical is None:continue
        nrec=len(model.active)
        own=[]
        for r in range(1,k+1):
            raw=shapes_for_ring(model,full,optical,geometry,r)
            # Nominate the best soft location and energy with calibrated all-PMT charge.
            others = optical.amplitudes@optical.shapes-optical.amplitudes[r]*optical.shapes[r]
            def initial(v):
                return model.obs.score(others+min(optical.amplitudes[r],v['cap'])*v['shape'],model.ix)[0]
            opts=[]
            for kind in ('soft','diffuse','ring'):
                sub=[v for v in raw if v['kind']==kind]
                if sub:opts.append(max(sub,key=initial))
            own.append(opts)
        collections=[]
        for combination in product(*own):
            idx=[i for i,v in enumerate(combination) if v['kind']=='ring']
            if len(idx)>1 and not optical_sources_resolved(np.asarray(geometry['axes'])[idx],np.asarray(geometry['vertices'])[idx]):continue
            # Keep active-channel likelihood on all tubes. Missing pulses carry evidence.
            shapes=np.vstack([optical.shapes[0],*[v['shape'] for v in combination]])
            caps={i+1:v['cap'] for i,v in enumerate(combination) if np.isfinite(v['cap'])}
            amps=optical.amplitudes.copy()
            for i,cap in caps.items():amps[i]=min(amps[i],cap)
            center=np.column_stack([v['time'] for v in combination])
            groups=tuple((i+1,) for i in idx)
            kinds=tuple(x['kind'] for x in combination)
            par=sum(v['npar'] for v in combination)+1
            templ=Template('mixture',shapes,center,amps,groups,np.arange(k),par,caps)
            collections.append((len(groups),'optical',kinds,par+k,templ))
            # A candidate optical ridge may be the entrance track. Tie its
            # indirect light and clock to the surveyed charged trajectory.
            if beam is not None:
                closest=int(np.argmax(np.sqrt(bs[1])@np.sqrt(optical.shapes[1:].T)))
                if closest in idx:
                    others_idx=[i for i in range(k) if i!=closest]
                    parts=[combination[i] for i in others_idx]
                    btypes=('beam',*(v['kind'] for v in parts))
                    nsh=len(bs)
                    bshapes=np.vstack([bs,*[v['shape'] for v in parts]]) if parts else bs
                    bcent=np.column_stack([ct,*[v['time'] for v in parts]]) if parts else ct
                    bamp=np.r_[ba,[amps[i+1] for i in others_idx]]
                    bgroups=((1,),*[(nsh+j,) for j,v in enumerate(parts) if v['kind']=='ring'])
                    # When intensities are grouped the cap indexes correspond to fitted amplitude groups.
                    blim={2+j:v['cap'] for j,v in enumerate(parts) if np.isfinite(v['cap'])}
                    bpar=beam.dimension+sum(v['npar'] for v in parts)
                    btemp=Template('beam mixture',bshapes,bcent,bamp,bgroups,
                         np.r_[np.zeros(nsh-1,dtype=int),np.arange(1,len(parts)+1)],bpar,blim,
                         intensity_groups=np.r_[0,np.ones(nsh-1,dtype=int),np.arange(2,2+len(parts))])
                    collections.append((len(bgroups),'beam',btypes,bpar+1+len(parts),btemp))
        # Use the cheap count-independent charge fit to limit expensive pulse-clock fits.
        from scipy.optimize import minimize
        ranked={}
        for count,label,kinds,d,temp in collections:
            mat=temp.shapes
            ag=np.arange(len(mat)) if temp.intensity_groups is None else temp.intensity_groups
            weights=np.bincount(ag,weights=temp.amplitudes)
            norm=temp.amplitudes/np.maximum(weights[ag],1.e-30)
            basis=np.zeros((len(weights),nrec));np.add.at(basis,ag,norm[:,None]*mat)
            bounds=[(1.e-8,None) for _ in weights]
            for j,mx in temp.limits.items():bounds[j]=(1.e-8,mx/model.total)
            def fn(a):
                value,grad=model.obs.score((a*model.total)@basis,model.ix)
                return -value,-model.total*(basis@grad)
            res=minimize(fn,weights/model.total,method='L-BFGS-B',jac=True,bounds=bounds,
                         options=dict(maxiter=28,ftol=1.e-9))
            charge=-res.fun
            item=(float(2*charge-d*np.log(nrec)),label,kinds,d,temp)
            ranked.setdefault((count,label),[]).append(item)
        for key,group in ranked.items():
            for _,label,kinds,d,templ in sorted(group,key=lambda r:-r[0])[:2]:
                if not templ.core_groups:
                    trial=choice.fit(templ,score_only=True)
                    if trial is not None:
                        trials.append(dict(k=0,family=label,types=kinds,d=d,q=[trial['charge']],j=[trial['joint']],
                                           support=[],clocks=[],shapes=len(kinds),soft=kinds.count('soft')))
                else:
                    add(choice.fit(templ),label,kinds,d,kinds.count('soft'))
    return trials
