"""Researcher provenance in existing comparison_metadata; no sensor/CSV changes."""
from copy import deepcopy


def association(sampler):
    pending=sampler.pending
    if not pending or not pending.analysis:return None
    event=sampler._event(pending,'accepted')  # Read-only projection; never draws a sensor result.
    position=[event.x,event.y] if event.x is not None else None
    result=dict(component={'id':event.food_component_id,'label':event.food_component_label},position=position)
    context=event.comparison_metadata.get('ground_truth_snapshot')
    if context:
        from .subregion_ground_truth import subregion_at
        result['subregion_id']=subregion_at(context,event.food_component_id,position,event.comparison_metadata.get('subregion_override'))[0]
    return result


def remember_automatic(sampler):
    p=sampler.pending
    if not p or not p.analysis:return
    if 'researcher_review' not in p.analysis.metadata:
        auto=association(sampler)
        p.analysis.metadata['researcher_review']=dict(automatic_component=deepcopy(auto['component']),
            final_component=deepcopy(auto['component']),component_source='automatic',
            automatic_position=deepcopy(auto['position']),final_position=deepcopy(auto['position']),
            position_source='automatic',overrides=[])
        if 'subregion_id' in auto:p.analysis.metadata['researcher_review'].update(automatic_subregion_id=auto['subregion_id'],final_subregion_id=auto['subregion_id'])
        sampler.logger.event('researcher_sample_automatic_assignment',sample_id=p.sample_id,
                             **deepcopy(p.analysis.metadata['researcher_review']))
        sampler._sync()


def record_override(sampler):
    p=sampler.pending;final=association(sampler)
    review=p.analysis.metadata['researcher_review']
    review.update(final_component=deepcopy(final['component']),final_position=deepcopy(final['position']),
        component_source='researcher_override' if final['component']!=review['automatic_component'] else 'automatic',
        position_source='researcher_override')
    if 'subregion_id' in final:review['final_subregion_id']=final['subregion_id']
    review['overrides'].append(deepcopy(final))
    sampler.logger.event('researcher_sample_override',sample_id=p.sample_id,**deepcopy(review))
    sampler._sync()


def sample_review_state(sampler):
    p=sampler.pending
    if not p or not p.analysis:return None
    final=association(sampler)
    state=dict(sample_id=p.sample_id,component=final['component'],position=final['position'],
                location_status='RESEARCHER_SPECIFIED' if p.researcher_corrected else p.analysis.metadata.get('location_status'),
                automatic=deepcopy(p.analysis.metadata.get('researcher_review',{})),
                status=p.analysis.status,
                components=[dict(id=c.component_id,label=c.label,available=bool(c.area)) for c in p.after.components])
    context=p.analysis.metadata.get('ground_truth_snapshot')
    if context:state['subregions']=[{k:r.get(k) for k in ('subregion_id','component_id','component_label','number','status','visible','display_name')} for r in context.get('subregions',[])]
    return state
