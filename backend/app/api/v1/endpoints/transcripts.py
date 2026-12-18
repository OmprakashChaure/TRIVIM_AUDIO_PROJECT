from fastapi import APIRouter

from .routes import (
    Any,
    Depends,
    Session,
    Transcript,
    User,
    _http_error,
    _owned_recording,
    current_user,
    get_db,
    iso,
    select,
    success,
)

def _transcript_view(transcript: Transcript) -> dict[str, Any]:
    return {
        "transcript_id": transcript.id,
        "recording_id": transcript.recording_id,
        "language": transcript.language,
        "processing_status": transcript.processing_status,
        "full_text": transcript.full_text,
        "segments": transcript.segments,
        "created_at": iso(transcript.created_at),
    }

def get_recording_transcript(recording_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    recording = _owned_recording(db, recording_id, user.id)
    if recording.transcript is None:
        raise _http_error("RESOURCE_NOT_FOUND", "A transcript is not available for this recording.", 404)
    return success(_transcript_view(recording.transcript))

def get_transcript(transcript_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    transcript = db.scalar(select(Transcript).where(Transcript.id == transcript_id, Transcript.user_id == user.id))
    if transcript is None:
        raise _http_error("RESOURCE_NOT_FOUND", "The requested transcript was not found.", 404)
    return success(_transcript_view(transcript))

router = APIRouter()
router.add_api_route("/recordings/{recording_id}/transcript", get_recording_transcript, methods=["GET"])
router.add_api_route("/transcripts/{transcript_id}", get_transcript, methods=["GET"])
