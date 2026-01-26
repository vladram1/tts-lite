"""
SRT subtitle file generation for tagged multi-voice segments.
"""
from typing import List
from dataclasses import dataclass


@dataclass
class Cue:
    """Represents an SRT cue with timing and text."""
    index: int
    start_time_ms: int  # Start time in milliseconds
    end_time_ms: int   # End time in milliseconds
    text: str


def format_srt_time(ms: int) -> str:
    """
    Convert milliseconds to SRT time format: HH:MM:SS,mmm
    
    Args:
        ms: Milliseconds
    
    Returns:
        Formatted time string
    """
    total_seconds = ms // 1000
    milliseconds = ms % 1000
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def build_cues(segments: List[dict], segment_durations_ms: List[int], pauses_ms: List[int]) -> List[Cue]:
    """
    Build SRT cues from segments with durations and pauses.
    
    Args:
        segments: List of segment dicts with 'text' and 'lang' keys
        segment_durations_ms: Duration of each segment in milliseconds (same length as segments)
        pauses_ms: Pause duration after each segment in milliseconds (length = len(segments) - 1)
    
    Returns:
        List of Cue objects
    """
    cues: List[Cue] = []
    current_time_ms = 0
    
    for i, (seg, duration_ms) in enumerate(zip(segments, segment_durations_ms)):
        start_ms = current_time_ms
        end_ms = start_ms + duration_ms
        
        # Create cue
        cues.append(Cue(
            index=len(cues) + 1,
            start_time_ms=start_ms,
            end_time_ms=end_ms,
            text=seg["text"].strip()
        ))
        
        # Move time forward: segment duration + pause (if not last)
        current_time_ms = end_ms
        if i < len(pauses_ms):
            current_time_ms += pauses_ms[i]
    
    return cues


def serialize_srt(cues: List[Cue]) -> str:
    """
    Serialize cues to SRT format.
    
    Args:
        cues: List of Cue objects
    
    Returns:
        SRT file content as string
    """
    lines = []
    for cue in cues:
        lines.append(str(cue.index))
        lines.append(f"{format_srt_time(cue.start_time_ms)} --> {format_srt_time(cue.end_time_ms)}")
        lines.append(cue.text)
        lines.append("")  # Blank line between cues
    
    return "\n".join(lines)
