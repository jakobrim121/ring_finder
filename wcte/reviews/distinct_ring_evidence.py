"""Recognize independently illuminated contours inside one fitted light field."""

import numpy as np

from chain_sources import paths
from shared_residual_ring import cone_distance
from simultaneous_turns import point
from wcte.counting import track_counting


def contour_masks(choice, row, positions):
    transport = row.get('_transport')
    template = row.get('_template')
    if transport is None or template is None:
        return None
    kinds, state = transport
    tracks = {1+2*i:(path,kind) for i,((path,_),kind) in enumerate(zip(paths(np.asarray(state)[:-2]),kinds,strict=True))}
    groups = row.get('_kept',template.core_groups)
    if len(groups)!=row['count'] or not groups or any(not any(c in tracks for c in group) for group in groups):
        return None
    width = track_counting.get().merge_angle_rad/np.sqrt(2.)
    masks = []
    for group in groups:
        distances = [cone_distance(positions,*tracks[c]) for c in group if c in tracks]
        masks.append(np.minimum.reduce(distances)<=width)
    return np.column_stack(masks)


def compare(choice, records):
    lead = max(records,key=lambda r:point(r,choice.event))
    if lead['count']!=1:
        return records
    charge = choice.model.q
    cap = np.minimum(charge,2.)
    minimum = choice.minimum
    before = lead['fractions']['prompt'][:,1]
    positions = choice.model.pos[choice.model.ix]
    modules = choice.event.pmt_ids//100
    score = point(lead,choice.event)
    parent = contour_masks(choice,lead,positions)
    updated = []
    for row in records:
        value = point(row,choice.event)
        count = row['count']
        if count not in (2, 3):
            updated.append(row)
            continue
        ceiling = 2.*(count-1)*np.log(max(1.,charge.sum()/(count*minimum)))
        if score-value>=ceiling or min(r['gate_pmt_support'] for r in row['neighborhoods'])<2.*minimum:
            updated.append(row)
            continue
        groups = row['fractions']['prompt'][:,1:]
        if cap@np.minimum(before,groups.sum(1))<.90*(cap@before):
            updated.append(row)
            continue
        contours = contour_masks(choice,row,positions)
        if contours is None:
            updated.append(row)
            continue
        masses = cap@groups
        agreement = (contours.T @ (cap[:,None]*groups))/np.maximum(1.e-30,masses[None])
        overlaps = agreement.copy()
        np.fill_diagonal(overlaps, 0.)
        if count == 3:
            # Another branch may borrow part of a long contour. Require a
            # separately observed part of each branch in that case.
            overlaps = np.minimum(overlaps, overlaps.T)
        if min(np.diag(agreement))<.75 or overlaps.max()>.55:
            updated.append(row)
            continue
        if parent is not None and np.all((parent[:,0]*cap)@groups>=.75*masses):
            updated.append(row)
            continue
        exclusive = groups*contours*(contours.sum(1)==1)[:,None]
        raw = charge@exclusive
        capped = cap@exclusive
        spread = [np.bincount(modules,weights=cap*per_ring) for per_ring in exclusive.T]
        effective = np.square(capped)/np.maximum(1.e-30,np.asarray([p@p for p in spread]))
        independent = all(np.count_nonzero(p>2.)>=3 for p in spread)
        broad = min(effective)>=3. if count==2 else independent
        credit = 2.*np.log(np.maximum(1.,np.sort(raw)[:-1]/minimum)).sum()
        if min(capped)>=minimum and broad and score-value<credit:
            row = dict(row,resolved_ring_credit=float(credit),resolved_ring_evidence={
                'exclusive_pe':raw.tolist(),'exclusive_capped_pe':capped.tolist(),
                'effective_modules':effective.tolist(),'angular_overlap':agreement.tolist()})
        updated.append(row)
    return updated
