"""
Tag parser for multi-voice tagged text.
Parses [lang]...[/lang] tags and extracts segments.
"""
import re
from dataclasses import dataclass
from typing import List, Optional


class TagParseError(Exception):
    """Raised when tag parsing fails."""
    pass


@dataclass
class Segment:
    """Represents a text segment with its language."""
    text: str
    lang: str
    start_pos: int
    end_pos: int


def parse_tagged_text(text: str, supported_langs: List[str]) -> List[Segment]:
    """
    Parse tagged text into segments.
    
    Rules:
    - Tags: [lang]...[/lang] where lang is in supported_langs
    - No nesting allowed
    - Unclosed/mismatched/malformed tags => TagParseError
    - Text outside tags: if non-whitespace => assign to default_lang (caller handles)
    - Whitespace-only outside tags => ignore
    
    Args:
        text: Input text with tags
        supported_langs: List of supported language codes (e.g., ["en", "es"])
    
    Returns:
        List of Segment objects in order (lang="" for text outside tags)
    
    Raises:
        TagParseError: If parsing fails
    """
    if not text:
        raise TagParseError("Empty text")
    
    segments: List[Segment] = []
    
    # Find all tag positions: [lang] or [/lang]
    tag_pattern = re.compile(r'\[(/)?([a-z]{2})\]', re.IGNORECASE)
    tag_matches = list(tag_pattern.finditer(text))
    
    if not tag_matches:
        # No tags - entire text is outside tags
        text_stripped = text.strip()
        if text_stripped:
            segments.append(Segment(
                text=text_stripped,
                lang="",  # Caller will assign default_lang
                start_pos=0,
                end_pos=len(text)
            ))
        return segments
    
    # Parse tags with stack to detect nesting and mismatches
    open_stack: List[tuple[int, str]] = []  # (position, lang)
    last_end = 0
    
    # Process text before first tag
    if tag_matches[0].start() > 0:
        before_text = text[:tag_matches[0].start()].strip()
        if before_text:
            segments.append(Segment(
                text=before_text,
                lang="",  # Caller assigns default_lang
                start_pos=0,
                end_pos=tag_matches[0].start()
            ))
    
    # Process tags
    for match in tag_matches:
        is_closing = match.group(1) == "/"
        lang = match.group(2).lower()
        
        # Validate language
        if lang not in supported_langs:
            raise TagParseError(f"Unsupported language tag: [{lang}]")
        
        if is_closing:
            # Closing tag
            if not open_stack:
                raise TagParseError(f"Closing tag [/{lang}] without matching opening tag at position {match.start()}")
            
            open_pos, open_lang = open_stack.pop()
            if open_lang != lang:
                raise TagParseError(f"Mismatched tags: opened [{open_lang}] at {open_pos}, closed [/{lang}] at {match.start()}")
            
            # Extract content between tags
            content_start = open_pos + len(f"[{lang}]")
            content = text[content_start:match.start()].strip()
            
            if content:
                segments.append(Segment(
                    text=content,
                    lang=lang,
                    start_pos=open_pos,
                    end_pos=match.end()
                ))
            
            last_end = match.end()
        else:
            # Opening tag - check for nesting
            if open_stack:
                raise TagParseError(f"Nested tags not allowed: [{lang}] at {match.start()} is inside [{open_stack[-1][1]}]")
            
            # Check for text between previous tag and this one
            if last_end < match.start():
                between_text = text[last_end:match.start()].strip()
                if between_text:
                    segments.append(Segment(
                        text=between_text,
                        lang="",  # Caller assigns default_lang
                        start_pos=last_end,
                        end_pos=match.start()
                    ))
            
            open_stack.append((match.start(), lang))
            last_end = match.end()
    
    # Check for unclosed tags
    if open_stack:
        pos, lang = open_stack[0]
        raise TagParseError(f"Unclosed tag [{lang}] at position {pos}")
    
    # Handle text after last tag
    if tag_matches:
        last_tag_end = tag_matches[-1].end()
        if last_tag_end < len(text):
            after_text = text[last_tag_end:].strip()
            if after_text:
                segments.append(Segment(
                    text=after_text,
                    lang="",  # Caller assigns default_lang
                    start_pos=last_tag_end,
                    end_pos=len(text)
                ))
    
    return segments
