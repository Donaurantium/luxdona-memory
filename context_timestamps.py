"""Read-only labels for timestamps already attached to context sources."""
import os
from datetime import datetime, date, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

LOCAL_ZONE = ZoneInfo(os.environ.get('MEMORY_TIMEZONE', 'UTC'))

def format_record_time(value):
    """Convert known offsets/epochs to local time; never guess a missing zone."""
    if value is None or value == '' or isinstance(value,bool):return 'unknown'
    if isinstance(value,(int,float)):
        try:
            if value <= 0:return 'unknown'
            dt=datetime.fromtimestamp(value,timezone.utc).astimezone(LOCAL_ZONE)
            return dt.strftime('%A, %Y-%m-%d %H:%M:%S %Z (%z)')
        except (OverflowError,OSError,ValueError):return 'unknown'
    if not isinstance(value,str):return 'unknown'
    text=value.strip()
    if not text:return 'unknown'
    try:
        if len(text)==10:
            d=date.fromisoformat(text)
            return d.strftime('%A, %Y-%m-%d')+' (time and timezone unknown)'
        dt=datetime.fromisoformat(text.replace('Z','+00:00'))
        if dt.tzinfo is None:return dt.strftime('%A, %Y-%m-%d %H:%M:%S')+' (timezone unknown)'
        return dt.astimezone(LOCAL_ZONE).strftime('%A, %Y-%m-%d %H:%M:%S %Z (%z)')
    except (ValueError,OverflowError):return 'unknown'

def label(kind,value):
    return f'[{kind}: {format_record_time(value)}; recorded time, not necessarily event time]'

def document_label(root,relative_path):
    """A current file mtime is not a source-event or publication date."""
    try:
        root=Path(root).resolve();p=(root/relative_path).resolve()
        if not p.is_relative_to(root) or not p.is_file():return '[Source event time: unknown; file modified time: unavailable]'
        return '[Source event time: unknown; current file modified: '+format_record_time(p.stat().st_mtime)+']'
    except (OSError,TypeError,ValueError):return '[Source event time: unknown; file modified time: unavailable]'


def label_memory_search_results(result):
    """Preserve search data and add human-readable recorded-time labels."""
    if not isinstance(result,dict):return result
    for key in ('results','semantic_results'):
        for item in result.get(key,[]) or []:
            if isinstance(item,dict):item['recorded_time_label']=label('Memory search record',item.get('timestamp'))
    return result
