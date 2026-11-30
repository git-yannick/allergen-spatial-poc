"""Read-only researcher capabilities; actual state transitions remain in the session/runtime."""


def control_state(session):
    runtime=session.runtime;trial=session.trial
    phase=trial.phase if trial else None
    active=phase in {'PREPARING','SAMPLING'} and runtime is not None
    webcam=bool(getattr(runtime,'live_preview',False) and getattr(runtime,'worker',None) is not None)
    app=getattr(runtime,'app',None)
    vision=webcam or app is not None
    review=bool(getattr(runtime,'review',getattr(app,'review',False)))
    editor=getattr(runtime,'editor',getattr(app,'editor',None))
    polygon=bool(editor and editor.active)
    vertices=len(editor.vertices) if polygon else 0
    sampler=runtime.sampler if runtime else None
    pending=sampler.pending if sampler else None
    ready=bool(runtime and runtime.ready)
    sampling=phase=='SAMPLING'
    correction=bool(session.sample_correction)
    after=bool(pending and pending.after and sampler.state=='AWAITING_REVIEW')
    result_drawn=bool(pending and pending.final_event is not None)
    needs_food=bool(sampler and sampler.sensor.mode=='per_food' and pending and pending.selected_region_index is None and not (pending.analysis and pending.analysis.component_id))
    stage=getattr(runtime,'stage','MASK REVIEW' if review else 'TRACKING')
    waiting=stage in {'INITIALIZING','CORRECTING','FREEZING CORRECTION','DETECTING FOOD'}
    healthy=bool(not webcam or runtime.source.healthy)
    initialized=bool(webcam and runtime.worker.initialized)
    components=(runtime.review_components if webcam and review else runtime.components) if runtime else []
    missing=[c.label for c in components if not c.area]
    all_masks=bool(components) and (any(c.area for c in components) if initialized else not missing)
    controls={}
    def add(name,enabled,reason):controls[name]=dict(enabled=bool(enabled),reason='' if enabled else reason)
    add('begin',phase=='PREPARING' and ready,'Accept the reviewed initialization masks and wait for tracking to initialize before Begin trial.' if phase=='PREPARING' else 'Begin trial is only available during PREPARING.')
    add('prepare',(not trial or phase in {'COMPLETE','CANCELLED','INTERRUPTED'}) and session.record.next_order_index<len(session.record.order),'Finish or cancel the current trial before Next / retry; a completed session has no next trial.')
    add('cancel_trial',bool(trial and phase not in {'COMPLETE','CANCELLED','INTERRUPTED'}),'There is no active trial to cancel.')
    add('before',sampling and ready and not pending,'Begin the initialized trial first; resolve any active sample before capturing another BEFORE.')
    add('after',sampling and ready and bool(pending) and sampler.state=='SAMPLING_STARTED','Start a sample with SPACE / BEFORE before ENTER / AFTER. During mask review ENTER commits a polygon.')
    add('confirm',sampling and after and not needs_food and not correction,'Choose the sampled food and location before confirming its simulated result.' if needs_food else 'Capture AFTER and wait for analysis before confirming a sample.')
    if session.sample_assignment:
        assignment=session.sample_assignment.state()
        add('confirm',sampling and after and assignment['can_confirm'],
            'Match the sampled area to the original reference first.' if assignment['needs_identity_review'] else
            'Click where the sample was taken, then check the food and location.')
    add('reject',sampling and after and not result_drawn,'Capture AFTER before rejecting. An already drawn result must be finalized with Confirm.')
    add('cancel_sample',sampling and bool(pending) and not result_drawn,'No cancellable sample is active. X cancels an unfinished mask polygon.')
    add('manual',correction or sampling and after and not result_drawn,'Open a completed sample to override it, or capture AFTER in manual review mode.')
    add('close_correction',correction,'No completed sample is being corrected.')
    freeze=active and webcam and healthy and not pending and not waiting and not polygon
    add('freeze',freeze,'Connect the camera and resolve the active sample/polygon first; wait for any initialization/correction to finish.')
    add('edit',active and vision and not pending and not waiting,'Resolve the active sample and wait for tracking setup/correction before editing masks.')
    add('accept_masks',active and vision and review and not polygon and all_masks and not waiting,
        'Freeze/select the initialization frame first.' if not review else 'Commit or cancel the polygon first.' if polygon else
        ('No masks available yet. Draw every initial food: '+', '.join(missing)) if missing else 'Wait for initialization/correction or review all masks first.')
    truth=session.ground_truth_state()
    if truth.get('enabled') and not initialized:
        if not truth.get('confirmed') or truth.get('drawing') or not truth.get('food_masks_ready'):
            controls['accept_masks']=dict(enabled=False,reason='Accept all food regions, mark any allergen area and confirm ground truth before starting tracking.')
        if not truth.get('confirmed'):controls['begin']=dict(enabled=False,reason='Confirm ground truth before beginning the trial.')
    add('play',active and vision and not review and (initialized if webcam else True) and healthy,'Initialize and accept masks before Play/pause.')
    add('step',active and app is not None and not review,'Step is for recorded video. Live CUTIE consumes the latest camera frame; use P to pause after initialization.' if webcam else 'Step is available after recorded-video mask review.')
    point_reason='Live CUTIE uses reviewed full-mask polygons (C/B/S), not SAM2 point prompts.' if webcam else 'Accept recorded-video masks before point correction.'
    add('positive',active and app is not None and not review,point_reason)
    add('negative',active and app is not None and not review,point_reason)
    add('select_component',active and vision and (review or app is not None) and bool(components) and not polygon and not waiting,'Freeze the setup frame first; finish or cancel any polygon before changing components.' if webcam else 'Select an existing component after finishing/cancelling any polygon.')
    for name in ('replace','append'):
        add(name,active and vision and review and bool(components) and not polygon and not waiting,'Freeze the frame and select a component; finish/cancel the current polygon first.')
    add('subtract',active and webcam and review and bool(components) and not polygon and not waiting,
        'Freeze the camera frame and select a food; finish/cancel the current drawing first.')
    add('commit_polygon',active and vision and review and polygon and vertices>=3,'Start a mask edit and click at least three vertices before saving.')
    add('cancel_polygon',active and vision and review and polygon,'There is no active polygon to cancel.')
    add('workspace',active and webcam and review and not runtime.roi_locked and not polygon and not waiting,'Freeze setup first. The workspace is fixed after mask acceptance; finish/cancel any polygon first.' if webcam else 'Workspace setup is available for webcam mode.')
    add('reopen',active and webcam and not waiting,'Camera reopening is available during webcam setup/tracking, outside an initialization/correction.')
    add('load_masks',active and webcam and review and not polygon and not waiting,'Freeze the exact setup RGB frame before loading its matching masks.')
    add('detect_foods',active and webcam and review and not initialized and not polygon and not waiting,'Freeze a clear frame and finish any drawing first. Automatic proposals are available during initial setup.')
    packet=runtime.source.latest() if webcam else None
    newer=bool(packet and (not runtime.frozen or (packet.frame.index>runtime.frozen.frame.index and packet.frame.timestamp>runtime.frozen.frame.timestamp))) if webcam else False
    add('restart_detection',phase=='PREPARING' and webcam and review and healthy and not initialized and not pending and newer
        and stage not in {'INITIALIZING','CORRECTING','FREEZING CORRECTION'},
        'Use a newer camera frame before tracking starts. This replaces current proposals and their review/area assignments.')
    add('review_all',active and webcam and review and all_masks and not polygon and not waiting,'Draw any missing regions and finish the current polygon before accepting all foods.')
    add('finish',sampling and not pending,'Confirm or cancel the active sample before finishing the trial.')
    labels=getattr(runtime,'labels',[]) if webcam else [c.label for c in components]
    masks=[dict(label=label,ready=any(c.label==label and c.area for c in components)) for label in labels]
    if not active:
        instruction='Prepare the next configured trial, or retry a cancelled trial.'
    elif webcam and not initialized and not review and not waiting:
        instruction='Position the meal, then select Prepare Masks to freeze a clear frame.'
    elif waiting:instruction='Wait for the current tracking command; live preview continues. '+getattr(runtime,'message','')
    elif review:
        instruction='Click around the food boundary, then Save region. Cancel drawing keeps the previous mask.' if polygon else 'Detect Food Components, then review the colored food regions. Draw only missing or incorrect regions.' if not initialized else 'Review the frozen food regions and accept your correction to resume tracking.'
        if polygon and editor.mode=='subtract':
            instruction='Outline only the unwanted area of the selected food, then Save removal. Other foods stay unchanged; Cancel drawing keeps the previous mask.'
    elif phase=='PREPARING' and ready:instruction='Tracking initialized. Begin trial is now available.'
    elif correction:instruction='Editing a completed sample on its captured AFTER image. The participant can continue; Done closes the editor.'
    elif sampling and after:instruction=('Check the sample food and location. Looks correct releases the result.' if session.sample_assignment else 'AFTER is captured. Y confirms, N rejects; M then click the captured AFTER food for manual association.')
    elif sampling and pending:instruction='BEFORE captured. Manipulate the sample, then ENTER captures a later clean AFTER.'
    elif sampling:instruction=('Clear assignments complete automatically. Review only samples that need attention.' if session.record.config.get('sample_review_mode')=='assisted' else 'Samples complete automatically after AFTER analysis. Override a completed sample only if necessary.' if session.record.config.get('sample_review_mode')=='automatic' else 'SPACE captures BEFORE. ENTER captures AFTER. Researcher confirmation draws the simulated result.')
    else:instruction='Prepare the next configured trial, or retry a cancelled trial.'
    workflow=('SETUP' if not review and not ready else 'INITIALIZATION' if review or waiting else 'READY') if phase=='PREPARING' else 'INITIALIZATION' if active and (review or waiting) else 'RUNNING' if phase in {'SAMPLING','DECISION','CONFIDENCE'} else 'COMPLETE'
    return dict(controls=controls,instruction=instruction,stage=stage,workflow=workflow,editor_active=polygon,editor_mode=editor.mode if polygon else None,polygon_vertices=vertices,
                selected_component=(getattr(runtime,'review_components',[])[runtime.selected].label if webcam and review and runtime.review_components else None),
                masks=masks,initialization_method='automatic Grounding DINO / SAM 2 proposals with manual review/fallback' if webcam else 'existing recorded-video review' if app else 'dry-run fixture')
