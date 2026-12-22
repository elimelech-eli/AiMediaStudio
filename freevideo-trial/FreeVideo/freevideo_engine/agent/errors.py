"""Stable Agent error vocabulary. Backend exception text is never a public message.

Only implemented errors belong here. Future editor reasons (locked, overlap,
range, text, audio_full, MissingGlyphs) stay reserved until those routes exist.
"""
from contextvars import ContextVar
import math
import re
import uuid

REQUEST_ID = ContextVar('agent_request_id', default=None)
# The work session a token request belongs to (sessions.py); jobs and productions record it.
SESSION = ContextVar('agent_session', default=None)
# The operation digest a confirmation approves: method, route, path values and body without ref.
CONFIRM = ContextVar('agent_confirm', default=None)
# code: HTTP status, retryable, public message, concrete recovery action
ERRORS = {
    'forbidden': (403, False, 'This caller cannot write this session event.', 'Only the user may stop or continue a session or answer a confirmation; steps are written by the server.'),
    'session_full': (409, False, 'This session has reached its event limit.', 'Create a new session with POST /freevideo/agent/v1/sessions.'),
    'page_session_required': (403, False, 'A valid page session and CSRF header are required.', 'Reload the page served by this FreeVideo instance and repeat the action.'),
    'redirect_forbidden': (403, False, 'A credentialed request cannot follow a cross-origin redirect.', 'Connect directly to the intended FreeVideo instance using its verified HTTP or HTTPS endpoint.'),
    'method_not_allowed': (405, False, 'This method is not registered for the requested endpoint.', 'Read GET /freevideo/agent/v1/openapi.json and use the documented method.'),
    'unauthorized': (401, False, 'The bearer token is missing or incorrect.', 'Read the token file described by GET /freevideo/agent/v1/connect and send Authorization: Bearer <token>.'),
    'no_token': (0, False, 'The local bearer token is unavailable.', 'Start FreeVideo, then read GET /freevideo/agent/v1/connect.'),
    'unreachable': (0, True, 'The FreeVideo server could not be reached.', 'Start FreeVideo and retry the request.'),
    'invalid_json': (400, False, 'The request body must contain valid JSON; malformed JSON was received.', 'Send a JSON object with Content-Type: application/json.'),
    'invalid_request': (422, False, 'The request contains invalid fields.', 'Correct every field listed in details and resend the request.'),
    'invalid_media': (422, False, 'The supplied media is invalid or unreadable.', 'Upload a readable image, video or audio file with a supported extension using POST /freevideo/agent/v1/media.'),
    'invalid_edit': (422, False, 'The image edit recipe or document is invalid.', 'Read GET /freevideo/agent/v1/schema and correct the edit recipe before retrying.'),
    'invalid_screenplay': (400, False, 'The screenplay contains invalid fields.', 'Fix every listed problem, then call freevideo_drama_plan again.'),
    'too_large': (413, False, 'The request exceeds the permitted byte limit.', 'Reduce the upload to the limit_bytes value in details and retry.'),
    'unsupported_media_type': (415, False, 'Content-Type must be application/json or a supported media upload.', 'Send JSON with Content-Type: application/json; use multipart/form-data only for POST /media.'),
    'not_found': (404, False, 'The requested job, film or asset does not exist.', 'List /freevideo/agent/v1/jobs, /drama or /library and select an existing ID.'),
    'no_video': (409, False, 'The source job has no finished video.', 'GET /freevideo/agent/v1/jobs/{id} and wait for a succeeded job containing result.video.'),
    'not_ready': (503, True, 'The FreeVideo installation is not ready.', 'Open Settings → Install / repair and finish setup. If the installation token is unsafe or incomplete, restore a regular non-symlink agent/token owned by your account, or remove that token and restart FreeVideo.'),
    'busy': (409, True, 'The requested resource is currently in use.', 'Wait retry_after_seconds, read GET /freevideo/agent/v1/queue, then retry the request.'),
    'conflict': (409, False, 'The requested operation conflicts with the current state.', 'Read the current job with GET /freevideo/agent/v1/jobs/{id} before retrying.'),
    'dependency_failed': (409, False, 'A required job did not succeed.', 'Read the dependency jobs, resume failed generation, then submit the dependent job with a new ref.'),
    'cancelled': (409, False, 'The job was cancelled.', 'Resume the generation with POST /freevideo/agent/v1/jobs/{id}/resume if you want it to continue.'),
    'lost': (409, True, 'The backend no longer has this job result.', 'Read the job; resume generation or submit a new non-generation job with a new ref.'),
    'interrupted': (409, True, 'The job was interrupted; completed blocks are retained.', 'POST /freevideo/agent/v1/jobs/{id}/resume to continue generation.'),
    'generation_failed': (409, True, 'Generation failed; completed blocks are retained.', 'POST /freevideo/agent/v1/jobs/{id}/resume to retry unfinished blocks.'),
    'insufficient_memory': (409, False, 'The requested generation exceeds the available memory budget.', 'Use the numerical alternatives in details or close other GPU applications, then submit a new job with a new ref.'),
    'out_of_memory': (409, True, 'The backend ran out of memory.', 'Close other GPU applications, then POST /freevideo/agent/v1/jobs/{id}/resume using the existing job ID.'),
    'vlm_unavailable': (503, True, 'The local vision-language service is unavailable.', 'Open Settings → Install / repair and install the prompt model, then retry.'),
    'vlm_failed': (409, True, 'The local vision-language request failed.', 'Submit the question again with a new ref.'),
    'model_missing': (503, False, 'The required local model is not installed.', 'Open Settings → Install / repair and install the prompt model, then retry.'),
    'ram_space': (409, True, 'The local model has insufficient available system memory.', 'Close other memory-intensive applications and retry with a new ref.'),
    'context_length': (422, False, 'The question and images exceed the local model context limit.', 'Shorten the question or send fewer images, then submit with a new ref.'),
    'invalid_output': (409, True, 'The backend output is invalid or unavailable.', 'Restore the saved output, then POST /freevideo/agent/v1/jobs/{id}/resume; for a vision-language job, submit a new request.'),
    'vlm_invalid_json': (409, True, 'The local model returned an answer that is not valid JSON.', 'Submit the question again with format=json and a new ref.'),
    'timeout': (504, True, 'The backend did not finish within its time limit.', 'Read the job before retrying; resume generation or resubmit the question with a new ref.'),
    'image_size': (422, False, 'The image exceeds the local model limit of 50 megapixels.', 'Resize the image to at most 50 megapixels, upload it, and submit with a new ref.'),
    'unsupported_media': (422, False, 'The local model accepts images, not this media type.', 'Use POST /freevideo/agent/v1/media/frame to extract an image before asking the model.'),
    'internal_error': (500, True, 'An internal error prevented this operation from completing.', 'Read the job list and report request_id if the error persists.'),
    'local_only': (403, False, 'This endpoint does not allow requests from this peer address.', 'Run the client on the FreeVideo computer and connect using its loopback address.'),
    'origin_forbidden': (403, False, 'Origin must match this FreeVideo instance; a different origin was received.', 'Open the page served by this FreeVideo instance, or use a local command-line client without Origin.'),
    'continuation_unavailable': (409, False, 'This backend cannot continue video blocks.', 'Use POST /plan for a supported single block (unknown limit: seconds<=15), or enable continuation and resume.'),
    'not_resumable': (409, False, 'Only failed, interrupted or cancelled generation jobs can resume.', 'Read the job; wait for active jobs or submit a new job for a different request.'),
    'idempotency_conflict': (409, False, 'This idempotency key was already used for different request content.', 'Resend the original content with this key, or use a new ref for the changed request.'),
    'source_missing': (409, False, 'A completed source block is no longer available.', 'Restore the completed block before resuming, or submit a new job.'),
    'storage_unavailable': (503, True, 'The task receipt or media could not be stored.', 'Restore write access and free disk space, then retry the request.'),
    'invalid_range': (416, False, 'Range must select bytes inside this file; an invalid range was received.', 'Remove the Range header to download the complete file.'),
    'chain_unavailable': (503, True, 'The continuous generation backend is unavailable.', 'Start FreeVideo with the continuous generation backend enabled, then retry.'),
    'chain_missing': (409, True, 'The saved chain receipt is unavailable.', 'Restore the chain receipt and retry resume, or submit a new job.'),
    'join_failed': (409, True, 'The generated blocks could not be joined; completed blocks are retained.', 'POST /freevideo/agent/v1/jobs/{id}/resume to retry joining the completed blocks.'),
    'chain_too_long': (422, False, 'This video can have up to 5 parts. Make it shorter.', 'Submit a new job with a smaller seconds; continue_from counts the parts of the video it continues.'),
    'chain_rejected': (409, False, 'The continuous backend rejected this generation.', 'Read GET /freevideo/agent/v1/capabilities and submit a supported generation request.'),
    'invalid_wait': (422, False, 'wait must be a finite nonnegative number of seconds.', 'Use wait=0 or wait=25; larger valid values are clamped to 25 seconds.'),
    'invalid_resume': (422, False, 'resume accepts an empty object or an optional ref only.', 'Send {} or {"ref":"resume-1"}; submit a new job to change generation parameters.'),
    'invalid_library_id': (422, False, 'day and run must identify a saved library video.', 'GET /freevideo/agent/v1/library and use an existing YYYY-MM-DD/32-hex ID.'),
    'invalid_capabilities_query': (422, False, 'The capabilities query contains invalid size, task or material fields.', 'Use width=1344&height=768&task=t2va&adapters=0, or correct all fields in details.'),
    'unsupported_comfyui': (503, False, 'This ComfyUI version has no supported generation endpoint.', 'Open Settings → Install / repair to install a supported ComfyUI version.'),
}

# not_ready predates productions and also means installation-not-ready (503).
# Preserve that runtime contract while the pure production code keeps its 409.
PRODUCTION_STATUS = {'not_ready': 409}
ERRORS.update({
    'unknown_shot': (404, False, 'The shot does not exist.', 'Use a shot id from the production view.'),
    'unknown_take': (404, False, 'The take does not exist.', 'Use a take number from this shot in the production view.'),
    'take_not_ready': (409, False, 'The take is stale or has not succeeded.', 'Choose a succeeded, non-stale take, or reshoot this shot.'),
    'chosen_by_user': (409, False, 'This shot was chosen by the user.', 'Leave this shot unchanged; only the user may change it.'),
    'nothing_to_cancel': (409, False, 'There are no unfinished takes or joins to cancel.', 'Choose completed takes, reshoot a shot, or finish the production.'),
    'not_allowed': (409, False, 'Only the user may stop or continue this film.', 'Wait for the user to stop or continue the film.'),
    'already_ended': (409, False, 'This film has already ended.', 'Use an unfinished, uncancelled production.'),
    'needs_confirmation': (409, False, 'The user must approve this operation first.', 'Wait with freevideo_wait (no id) for the user\'s answer; once approved, repeat the same call unchanged.'),
    'declined_by_user': (409, False, 'The user declined this operation.', 'Do not repeat this call; change the plan or ask the user what they want instead.'),
    'stopped_by_user': (409, False, 'The user stopped this session.', 'Wait for the user to continue the session; do not retry or start a new one.'),
    'reshoot_limit': (409, False, 'This shot reached its generation limit.', 'Choose the best existing take, rewrite the shot, or ask the user.'),
    'production_limit': (409, False, 'This film reached its child job limit.', 'Choose existing takes or ask the user how to reduce the film.'),
    'managed_by_production': (409, False, 'This job belongs to a film and cannot be resumed on its own.', 'This take belongs to a film; reshoot the shot or wait for the user to continue.'),
    'submit_interrupted': (409, True, 'The server stopped before it confirmed whether this take was submitted.', 'Reshoot this shot.'),
})
ERRORS.update({
    'stale_revision': (409, False, 'The card changed since you read it.', 'Apply your change to error.card and send its revision.'),
    'changed_by_user': (409, False, 'The user changed this part of the card.', "Keep the user's change; do not change it back. Ask the user if it must change."),
    'card_in_use': (409, False, 'An unfinished film uses this card.', 'Ask the user before deleting this card.'),
    'already_generating': (409, False, 'Reference pictures for this card are already being made.', 'Wait for error.job to end, then get the card.'),
    'project_changed': (409, False, 'The project changed since you read it.', 'Apply your operations to error.project and send its revision.'),
    'clip_busy': (409, True, 'A part in this operation is still generating.', 'Wait for its job to end, get the project, then send the operations again.'),
    'clip_locked': (409, False, 'A part in this operation is on a track the user locked.', 'Leave the locked track unchanged; ask the user to unlock it if it must change.'),
    'audio_full': (409, False, 'There is no free sound track for this operation.', 'Move or remove sound in error.project at that place, then retry.'),
    'overlap': (409, False, 'The operation would overlap parts that cannot move.', 'Choose another frame or move the parts in the way first.'),
    'missing_glyphs': (422, False, 'Text in the project uses characters the bundled fonts cannot draw.', 'Change the text of the parts listed in details, then export the new revision.'),
    'image_changed': (409, False, 'The image changed since you read it.', 'Apply your operations to error.image and send its revision.'),
    'layer_locked': (409, False, 'An operation changes a layer the user locked.', 'Leave the locked layer unchanged; ask the user to unlock it if it must change.'),
    'export_failed': (409, True, 'The export did not finish.', 'Read the project, then submit the export again with a new ref.'),
    'no_speech_model': (409, False, 'No speech model is installed on this machine.',
                        'Do not retry. Write the subtitle lines yourself with the subtitles edit, or tell the user the model is not installed.'),
    'listen_failed': (409, True, 'Listening to the sound did not finish.',
                      'Read the project, then submit the listening job again with a new ref; if it fails again, write the lines yourself.'),
    'clip_source_unusable': (409, False, 'A clip\'s source is missing, or cannot be read as far as the clip uses it.',
                             'Read the project and check each clip\'s source: it must exist and play, and in + frames must stay '
                             'within its real length. Correct the project, then export the new revision.'),
})


# Recovery is a function of the committed task and phase, not just an error code.
IMAGE_ERRORS = {
    'invalid_request': 'The picture request contains invalid fields.',
    'invalid_prompt': 'The picture prompt must contain text and be at most 2000 characters.',
    'invalid_dimensions': 'Picture width and height must be integers from 256 to 2048.',
    'invalid_seed': 'The picture seed must be an integer from -9223372036854775808 to 18446744073709551615.',
    'invalid_media': 'A reference picture must be a regular file inside the input directory without symlinks.',
    'too_many_images': 'Use at most four reference pictures.',
    'busy': 'Another picture is being generated; this picture is waiting for it.',
    'busy_video': 'A video is being generated; this picture is waiting for it.',
    'lease_held': 'Another Studio process holds the installation lease (the installer that just updated the app, or a worker left over from before a restart); this picture is waiting for it.',
    'pack_missing': 'The image model is not installed on this computer; tell the user to install it in FreeVideo first and do not retry.',
    'unknown_job': 'The image service no longer has this picture job.',
    'closed': 'The image service has shut down.',
    'image_unavailable': 'The image service is not loaded on this computer.',
    'no_memory': 'There is not enough GPU or system memory for this picture.',
    'generation_failed': 'The image model could not finish this picture.',
    'worker_exit': 'The image worker stopped before finishing this picture.',
    'cancelled': 'The picture job was cancelled.',
}
for _code, _message in IMAGE_ERRORS.items():
    if _code not in ERRORS:
        ERRORS[_code] = (503 if _code in ('pack_missing', 'closed', 'image_unavailable') else 422,
                        _code in ('busy_video', 'lease_held', 'unknown_job', 'closed', 'image_unavailable', 'worker_exit'),
                        _message, 'Read the picture job before submitting a corrected request with a new ref.')
ERRORS['pack_missing'] = (503, False, IMAGE_ERRORS['pack_missing'],
                        'Tell the user to install the image model in FreeVideo first; do not retry.')

RECOVERY = {
    'generate': 'POST /freevideo/agent/v1/jobs/{id}/resume to retry unfinished generation blocks.',
    'vlm': 'Submit the question again with a new ref.',
    'enhance': 'Submit the prompt enhancement again with a new ref.',
    'image': 'Submit the picture request again with a new ref.',
    'assemble': 'Submit the clip assembly again with a new ref.',
    'refine': 'Submit the second-pass generation again with a new ref.',
    'submission_unknown': 'Read the job list, then retry the original submission with the same ref.',
}
REPAIR = {
    'out_of_memory': 'Close other GPU applications first. ',
    'insufficient_memory': 'Close other GPU applications, or use the numerical alternatives in details and submit with a new ref. ',
    'storage_unavailable': 'Restore write access and free disk space first. ',
    'source_missing': 'Restore the missing source first. ',
    'chain_missing': 'Restore the saved chain receipt first. ',
    'not_ready': 'Open Settings → Install / repair first. ',
    'model_missing': 'Install the required prompt model using Settings → Install / repair first. ',
    'vlm_unavailable': 'Install or start the prompt model using Settings → Install / repair first. ',
}


def recovery(code, *, kind=None, stage='request', resumable=True):
    if kind == 'image' and code == 'pack_missing':
        return ERRORS[code][3]
    if kind == 'image' and code == 'no_memory':
        return 'Lower the picture dimensions or use fewer reference pictures, then submit with a new ref.'
    if kind in RECOVERY and stage == 'terminal':
        return REPAIR.get(code, '') + RECOVERY['refine' if kind == 'generate' and not resumable else kind]
    if stage == 'submission_unknown' and code in ('internal_error', 'storage_unavailable', 'unreachable'):
        return REPAIR.get(code, '') + RECOVERY['submission_unknown']
    action = ERRORS[code][3]
    if '/resume' in action:
        return 'Read the job status; submit a corrected new request with a new ref if no resumable generation exists.'
    return action


def request_id():
    return REQUEST_ID.get() or 'r-' + uuid.uuid4().hex


def safe_details(value):
    """Only schema-created diagnostics and numerical backend alternatives cross the boundary."""
    if isinstance(value, list):
        return [safe_details(v) for v in value]
    if isinstance(value, dict):
        return {k: (v if k == 'failure_kind' and v in ('allocation', 'gpu_oom', 'ram_pressure', 'invalid_inputs')
                    or k == 'confirm' and isinstance(v, str) and re.fullmatch(r'cf[0-9a-f]{10}', v)
                    else safe_details(v)) for k, v in value.items() if k in {
            'field', 'path', 'allowed', 'got', 'limit_bytes', 'block', 'total',
            'width', 'height', 'frames', 'seconds', 'failure_kind', 'alternatives', 'owner', 'agent', 'ui', 'count',
            'confirm'}}
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else str(value)
    # Backend strings can contain paths, tokens and prompts. Validators mark
    # their own messages separately; raw backend strings are never reflected.
    return '[redacted]'


def build(code, *, details=None, request=None, validation=False, message=None, next_action=None,
          action_required=True, retry_after_seconds=None, owner=None, kind=None, stage='request', resumable=True):
    code = code if code in ERRORS else 'internal_error'
    _, retryable, default_message, _ = ERRORS[code]
    action = recovery(code, kind=kind, stage=stage, resumable=resumable)
    if kind == 'image':
        default_message = IMAGE_ERRORS.get(code, default_message)
    result = dict(code=code, message=message if validation and message else default_message,
                  details=(details or []) if validation else safe_details(details or []),
                  retryable=retryable, request_id=request or request_id(),
                  docs='/freevideo/agent/v1/guide#errors')
    if action_required:
        result['next'] = next_action if validation and next_action else action
    if code == 'busy':
        result['retry_after_seconds'] = retry_after_seconds or 1
        result['details'].append(dict(owner=owner if owner in ('agent', 'ui') else 'ui'))
        result['message'] += ' An Agent job is ahead.' if owner == 'agent' else ' A job in the user interface is ahead.'
    return result


def validation(errors, code='invalid_request'):
    from .schema import diagnostic
    rows = [e if e.get('_safe') else diagnostic('/<unknown>', 'a valid value', None) for e in errors]
    rows = [{k: v for k, v in e.items() if k != '_safe'} for e in rows]
    return build(code, details=rows, validation=True,
                 message='; '.join(e['message'] for e in rows),
                 next_action=' '.join(dict.fromkeys(e['next'] for e in rows)))


def text(error):
    return '%s: %s%s' % (error['code'], error['message'],
                          ' Next: ' + error['next'] if error.get('next') else '')
