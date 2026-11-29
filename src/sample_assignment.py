"""One pending assignment card; edits never draw or publish a sensor result.

The click fallback uses captured BEFORE evidence: an extracted piece may no
longer exist in AFTER. Automatic assignments retain their original AFTER map.
"""
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from .sampling import component_at
from .subregion_ground_truth import subregion_at


class SampleAssignmentReview:
    def __init__(self, sampler, assisted=False, tracking_warning=False):
        from .researcher_sampling import association, remember_automatic
        remember_automatic(sampler)
        self.sampler = sampler
        self.pending = sampler._review_pending()
        self.automatic = deepcopy(association(sampler))
        self.component = deepcopy(self.automatic['component'])
        self.position = deepcopy(self.automatic['position'])
        self.subregion_id = self.automatic.get('subregion_id')
        self.snapshot = self.pending.after
        self.context = deepcopy(self.pending.analysis.metadata.get('ground_truth_snapshot'))
        self.after_context = deepcopy(self.context)
        self.source = 'after'
        self.editing_location = False
        self.food_changed = self.location_changed = False
        self.revision = 0
        self.identity_override = None
        self.identity_resolution = None
        self._reference_images = {}
        self.assisted = assisted
        self.tracking_warning = tracking_warning
        if assisted:self.use_verified_before_owner()
        if assisted:self.pending.analysis.metadata['researcher_review']['automatic_position_evidence']=self.source
        self.review_reasons = self.automatic_reasons() if assisted else ['Researcher confirmation configured']
        self.review_required = bool(self.review_reasons)
        self.pending.analysis.metadata['researcher_review'].update(
            review_required=self.review_required,
            assignment_status='NEEDS_REVIEW' if self.review_required else 'AUTOMATIC_READY',
            review_reasons=list(self.review_reasons))
        sampler.logger.event('sample_assignment_policy',sample_id=self.pending.sample_id,
            review_required=self.review_required,review_reasons=list(self.review_reasons))
        sampler._sync()
        if not self.state()['location_ready']:
            self.change_location()

    def reference_image(self):
        context=self.context or {};reference=context.get('reference_image_reference')
        if not reference or not context.get('reference_regions'):return None
        path=Path(reference)
        if path.is_absolute() or '..' in path.parts:return None
        key=(reference,self.component['id'])
        if key not in self._reference_images:
            raw=cv2.imread(str(self.sampler.logger.path/path))
            if raw is not None and list(raw.shape[1::-1])==context.get('frame_size_wh'):
                from .sample_reference import reference_image
                self._reference_images[key]=reference_image(raw,context,self.component['id'])
            else:self._reference_images[key]=None
        return self._reference_images[key]

    def choose_reference(self, identifier):
        from .sample_reference import reference_choices
        if identifier is None:
            self.identity_override=None;self.identity_resolution=None
            self.subregion_id=self._region_id();self.revision+=1
            return
        if self.reference_image() is None or not any(r['subregion_id']==identifier for r in reference_choices(self.context,self.component['id'])):
            raise ValueError('Choose an original area from the displayed reference image')
        self.choose_identity(identifier);self.identity_resolution='reference_match'

    def use_verified_before_owner(self):
        """Removed pixels remain owned by BEFORE only for verified identity alignment.

        No new registration: reuse the detector's explicit same-coordinate proof.
        Nonidentity transforms continue through the researcher click fallback.
        """
        if self.position is None:return
        found,_=component_at(self.snapshot.components,*self.position)
        if found is not None and found.component_id==self.component['id']:return
        metadata=self.pending.analysis.metadata;identifier=self.component['id']
        alignment=metadata.get('alignments',{}).get(identifier,{})
        matrix=np.asarray(alignment.get('matrix',[]),dtype=float)
        if (metadata.get('association_strategy')!='owned_change_v2' or
            alignment.get('method')!='identity_appearance_verified' or not alignment.get('valid') or
            not metadata.get('localization_alignment_valid',{}).get(identifier) or
            matrix.shape!=(2,3) or not np.allclose(matrix,[[1,0,0],[0,1,0]],rtol=0,atol=1e-6)):return
        found,_=component_at(self.pending.before.components,*self.position)
        if found is None or found.component_id!=identifier:return
        metadata['detector_assignment_after']=deepcopy(self.automatic)
        metadata['automatic_before_owner_verified']=True
        self.source='before';self.snapshot=self.pending.before;self.context=deepcopy(self.pending.before_ground_truth)
        self.subregion_id=self._region_id()
        self.automatic['subregion_id']=self.subregion_id
        metadata['researcher_review']['automatic_subregion_id']=self.subregion_id

    def truth_state(self):
        sensor=self.sampler.sensor
        if getattr(sensor,'local_ground_truth',None) is None:
            known=not hasattr(sensor,'truth') or self.component['label'].strip().casefold() in sensor.truth
            return dict(ground_truth_status='RESOLVED' if known else 'UNRESOLVED')
        if sensor.local_ground_truth['mode']=='subregion_2d':
            from .subregion_ground_truth import moving_truth_at
            return moving_truth_at(sensor.local_ground_truth,self.context,self.component['label'],
                self.component['id'],self.position,override=self.identity_override)
        from .local_ground_truth import local_truth_at
        return local_truth_at(sensor.local_ground_truth,self.component['label'],self.component['id'],self.position)

    def automatic_reasons(self):
        """Reuse detector quality decisions and captured geometry, without a draw."""
        p=self.pending;analysis=p.analysis;metadata=analysis.metadata;reasons=[]
        if analysis.status!='DETECTED' or metadata.get('food_status','IDENTIFIED')!='IDENTIFIED':
            reasons.append('Food assignment needs review')
        if analysis.component_id!=self.component['id'] or self.component['id']=='UNKNOWN':
            reasons.append('Food assignment is not unique')
        if not self.state()['location_ready'] or metadata.get('location_status')!='ESTIMATED':
            reasons.append('Sample location needs review')
        if metadata.get('warnings') or metadata.get('blocking_warnings') or metadata.get('ground_truth_status')=='UNRESOLVED':
            reasons.append('Tracking or assignment evidence needs review')
        if any(c.uncertain or c.tracking_status in {'LOST','UNCERTAIN','AMBIGUOUS'} for c in [*p.before.components,*p.after.components]):
            reasons.append('Food tracking needs review')
        if any(r.component_id==self.component['id'] and r.status!='DETECTED' for r in analysis.regions):
            reasons.append('Change-region assignment needs review')
        if metadata.get('localization_alignment_valid',{}).get(self.component['id']) is False:
            reasons.append('Location registration needs review')
        if len(metadata.get('independently_moved_components',[]))>1:
            reasons.append('Several foods moved')
        if self.tracking_warning:reasons.append('Allergen region tracking needs review')
        if self.after_context is not None and (not self.after_context.get('confirmed') or
            any(v!='TRACKING' for v in self.after_context.get('tracking',{}).values())):
            reasons.append('Allergen region tracking needs review')
        if (getattr(self.sampler.sensor,'local_ground_truth',None) or {}).get('mode')=='subregion_2d' and self.after_context is None:
            reasons.append('Current truth snapshot is unavailable')
        # The detector already resolves some competing appearance scores with
        # persistent removal evidence. Preserve that existing decision rule.
        ranked=sorted((c for c in analysis.candidates if c.get('region_indices')),key=lambda c:c['score'],reverse=True)
        ratio=self.sampler.settings['ambiguity_ratio']
        if ranked and ranked[0]['component_id']!=analysis.component_id:
            reasons.append('Food candidates disagree')
        if len(ranked)>1 and ranked[1]['score']>=ranked[0]['score']*ratio:
            removed=sorted((c for c in ranked if c.get('removal_score',0)>0),key=lambda c:c['removal_score'],reverse=True)
            clear=bool(removed) and removed[0]['component_id']==analysis.component_id and (
                len(removed)==1 or removed[1]['removal_score']<removed[0]['removal_score']*ratio)
            if not clear:reasons.append('Several foods are plausible')
        if self.context is not None:
            if not self.context.get('confirmed') or self.tracking_warning or any(v!='TRACKING' for v in self.context.get('tracking',{}).values()):
                reasons.append('Allergen region tracking needs review')
            identifier,observed=subregion_at(self.context,self.component['id'],self.position)
            if identifier is None or observed is None:
                reasons.append('Food-piece identity needs review')
            else:
                from .subregion_ground_truth import decoded_mask
                changes=np.zeros(self.snapshot.frame.image.shape[:2],bool)
                for region,mask in zip(analysis.regions,analysis.region_masks):
                    if region.component_id==self.component['id']:changes|=mask
                hits=[]
                for region in self.context.get('subregions',[]):
                    if region['component_id']!=self.component['id'] or not region.get('visible'):continue
                    support=int((changes&decoded_mask(region,changes.shape)).sum())
                    if support:hits.append((support,region))
                hits.sort(key=lambda pair:pair[0],reverse=True)
                if (not hits or hits[0][1]['subregion_id']!=identifier or hits[0][1]['status']!='TRACKING' or
                    len(hits)>1 and hits[1][0]>=hits[0][0]*ratio):
                    reasons.append('Several food pieces are plausible or the source is unresolved')
        if self.truth_state()['ground_truth_status']!='RESOLVED':
            reasons.append('Sample truth is unresolved')
        return list(dict.fromkeys(reasons))

    def change_location(self):
        self.snapshot = self.pending.before
        self.context = deepcopy(self.pending.before_ground_truth)
        self.source = 'before'
        self.editing_location = True
        self.identity_override = None
        self.identity_resolution = None
        self.revision += 1

    def choose_food(self, component_id):
        component = next((c for c in self.snapshot.components if c.component_id == component_id), None)
        if component is None:
            raise ValueError('Choose a food from this meal')
        self.component = dict(id=component.component_id, label=component.label)
        if self.position is not None:
            found, _ = component_at(self.snapshot.components, *self.position)
            if found is None or found.component_id != component_id:
                self.position = None
            else:
                self.editing_location = False
        self.subregion_id = self._region_id()
        self.identity_override = None
        self.identity_resolution = None
        self.food_changed = True
        self.revision += 1
        if self.position is None:
            self.change_location()

    def _region_id(self):
        if self.context and self.position is not None:
            return subregion_at(self.context, self.component['id'], self.position)[0]
        return None

    def choose_identity(self, identifier):
        regions = [*self.context.get('subregions',[]),*self.context.get('reference_regions',[])] if self.context else []
        if not any(r['subregion_id'] == identifier and r['component_id'] == self.component['id'] for r in regions):
            raise ValueError('Choose a captured piece of the selected food')
        self.identity_override = identifier
        self.identity_resolution = 'expert_identity'
        self.subregion_id = identifier
        self.location_changed = True
        self.revision += 1

    def click(self, x, y):
        if not self.editing_location:
            raise ValueError('Choose Change location before clicking the meal')
        component, _ = component_at(self.snapshot.components, x, y)
        if component is None:
            raise ValueError('Click inside one food region in the captured BEFORE image')
        self.component = dict(id=component.component_id, label=component.label)
        self.position = [int(x), int(y)]
        self.subregion_id = self._region_id()
        self.identity_override = None
        self.identity_resolution = None
        self.location_changed = True
        self.editing_location = False
        self.revision += 1

    @property
    def assignment_source(self):
        if self.location_changed:
            return ('fully_manual' if self.automatic['component']['id'] == 'UNKNOWN'
                    or self.automatic['position'] is None else 'location_corrected')
        return 'food_corrected' if self.food_changed else 'researcher_confirmed' if self.assisted else 'automatic_confirmed'

    def state(self):
        regions = self.context.get('subregions', []) if self.context else []
        region = next((r for r in regions if r['subregion_id'] == self.subregion_id), None)
        reliable = (self.location_changed or self.pending.analysis.metadata.get('location_status') not in {None, 'UNCERTAIN', 'UNAVAILABLE'})
        ready = self.component['id'] != 'UNKNOWN' and self.position is not None and reliable and not self.editing_location
        if ready:
            found, _ = component_at(self.snapshot.components, *self.position)
            ready = found is not None and found.component_id == self.component['id']
        truth=self.truth_state() if ready else {}
        resolved=truth.get('ground_truth_status')=='RESOLVED'
        identity_review=bool(ready and not resolved and self.context and self.context.get('confirmed') and self.context.get('mode')=='subregion_2d')
        from .sample_reference import reference_choices
        show_reference=identity_review or self.identity_resolution=='reference_match'
        choices=reference_choices(self.context,self.component['id']) if show_reference else []
        reference_available=bool(show_reference and choices and self.reference_image() is not None)
        return dict(sample_id=self.pending.sample_id, guided=True, assisted=self.assisted, completed=False,
                    component=deepcopy(self.component), position=deepcopy(self.position),
                    display_name=region.get('display_name') if region else None,
                    components=[dict(id=c.component_id, label=c.label, available=bool(c.area)) for c in self.snapshot.components],
                    needs_location=not ready, editing_location=self.editing_location,
                    location_ready=ready,can_confirm=ready and resolved, evidence=self.source, revision=self.revision,
                    needs_identity_review=identity_review,reference_available=reference_available,
                    reference_choices=choices,reference_selected_id=self.identity_override,
                    truth_blocked=ready and not resolved,
                    automatic=deepcopy(self.automatic), subregion_id=self.subregion_id,
                    review_required=getattr(self,'review_required',True),
                    assignment_status='NEEDS_REVIEW',review_reasons=getattr(self,'review_reasons',[]),
                    subregions=[{k:r.get(k) for k in ('subregion_id','component_id','display_name','status','visible')} for r in regions],
                    assignment_source=self.assignment_source)

    def view(self):
        point = tuple(self.position) if self.position is not None and not self.editing_location else None
        return self.snapshot, point, self.pending.sample_id, self.revision, self.source

    def confirm(self, automatic=False):
        state=self.state()
        if not state['can_confirm'] and state['location_ready']:
            raise ValueError('The selected food piece needs review. Match it to an original area before confirming.')
        if not state['can_confirm']:
            raise ValueError('Sample location could not be determined automatically. Please click where the sample was taken.')
        p = self.pending
        if self.sampler.pending is not p:
            raise ValueError('This sample is no longer awaiting review')
        if automatic and (self.review_required or self.automatic_reasons() or self.food_changed or self.location_changed):
            raise ValueError('This sample needs researcher review before release')
        # Validate final truth before consuming a measurement or publishing history.
        if self.truth_state()['ground_truth_status']!='RESOLVED':
            raise ValueError('The selected food piece needs review. Use a reliable captured location or review its identity in Advanced / Diagnostics.')
        review = p.analysis.metadata['researcher_review']
        corrected = self.food_changed or self.location_changed
        intervention = not automatic if self.assisted else corrected
        if corrected:
            # Reuse the existing manual association path, on its explicit source.
            self.sampler.manual_select(self.component['id'], self.position, snapshot=self.snapshot)
        elif self.source=='before':
            p.manual_snapshot=self.snapshot;p.manual_point=tuple(self.position)
        p.analysis.metadata['ground_truth_snapshot'] = deepcopy(self.context)
        p.analysis.metadata['assignment_evidence'] = self.source
        if self.identity_override:p.analysis.metadata['subregion_override'] = self.identity_override
        else:p.analysis.metadata.pop('subregion_override', None)
        review.update(final_component=deepcopy(self.component), final_position=deepcopy(self.position),
                      final_subregion_id=self.subregion_id, assignment_source='automatic_accepted' if automatic else self.assignment_source,
                      researcher_intervention=intervention,
                      review_required=self.review_required,assignment_status='ACCEPTED',
                      food_changed=self.food_changed, location_changed=self.location_changed,
                      identity_resolution=self.identity_resolution,
                      component_source='researcher_override' if self.component != self.automatic['component'] else 'automatic',
                      position_source='researcher_override' if self.location_changed else 'automatic')
        if corrected:
            review['overrides'].append(dict(component=deepcopy(self.component), position=deepcopy(self.position),
                                            subregion_id=self.subregion_id, evidence=self.source))
        self.sampler.logger.event('sample_assignment_accepted' if automatic else 'sample_assignment_confirmed', sample_id=p.sample_id, **deepcopy(review))


def assignment_image(view):
    from .food_initialization import reviewed_overlay
    snapshot, point, number, revision, source = view
    image = reviewed_overlay(snapshot.frame, snapshot.components)
    if point is not None:
        cv2.drawMarker(image, tuple(point), (255,255,255), cv2.MARKER_CROSS, 18, 2)
    cv2.putText(image, f'Sample {number}: captured {source.upper()}', (8,22),
                cv2.FONT_HERSHEY_SIMPLEX, .52, (255,255,255), 2, cv2.LINE_AA)
    return image
