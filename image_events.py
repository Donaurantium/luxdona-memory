"""Staged image-event records and reaction-only vector payloads."""
from datetime import datetime, timezone
import re

_ID = re.compile(r'^[a-f0-9]{32}$')

def image_event(image_id, prompt, model, relative_path):
    if not _ID.fullmatch(image_id):
        raise ValueError('Invalid image identifier')
    if relative_path != 'generated-images/' + image_id + '.png':
        raise ValueError('Image path does not match identifier')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('An image prompt is required')
    return {'timestamp': datetime.now(timezone.utc).isoformat(), 'source': 'generated_image',
            'user': '', 'ai': '', 'image': {'id': image_id, 'path': relative_path,
            'prompt': prompt, 'model': model}}

def reaction_event(image_id, observation, reaction):
    if not _ID.fullmatch(image_id):
        raise ValueError('Invalid image identifier')
    if not isinstance(observation, str) or not observation.strip():
        raise ValueError('Image observation is required')
    if not isinstance(reaction, str) or not reaction.strip():
        raise ValueError('Assistant reaction is required')
    return {'timestamp': datetime.now(timezone.utc).isoformat(), 'source': 'image_reaction',
            'user': '', 'ai': reaction, 'image_id': image_id, 'observation': observation}

def reaction_vector_text(image_id, observation, reaction):
    """Use only the assistant's observation and reaction; never accept a prompt or bytes."""
    event = reaction_event(image_id, observation, reaction)
    return 'The assistant viewed an image. Observation: ' + event['observation'] + '\nReaction: ' + event['ai']

def store_image_reaction(memory, image_id, observation, reaction, sync_vectors, *, journal=True):
    """Stage a reaction in the river and Memory Core highlights.

    The caller must supply existing, already-initialized memory objects. This
    deliberately does not accept a generation prompt or image bytes.
    """
    from memory_core import MemoryWorthinessDetector
    event = reaction_event(image_id, observation, reaction)
    vector_text = reaction_vector_text(image_id, observation, reaction)
    if journal:
        memory.river.append(event)
    # Durable river precedes the independently committed indexes. Failures are
    # propagated so callers can flag a missing index rather than claim success.
    source = 'image_reaction:' + image_id
    con = memory.vault._connect()
    try:
        existing = con.execute('SELECT id FROM highlights WHERE source=? LIMIT 1', (source,)).fetchone()
    finally:
        con.close()
    if existing:
        highlight_id = existing[0]
    else:
        moment = MemoryWorthinessDetector.analyze_moment('The assistant viewed an image.', vector_text, source)
        vector = memory.embedder.embed(vector_text)
        if vector is None or len(vector) != memory.embedder.dim:
            raise RuntimeError('Image reaction embedding has an invalid dimension')
        highlight_id = memory.vault.insert_highlight(moment, vector, user_id='user')
    sync_vectors(memory)
    return {'highlight_id': highlight_id}

def recover_image_reactions(memory, sync_vectors):
    """Rebuild missing reaction highlights from durable river entries on startup."""
    import json
    count = 0
    with memory.river.path.open(encoding='utf-8') as stream:
        for line in stream:
            try:
                item = json.loads(line)
                if item.get('source') != 'image_reaction':
                    continue
                store_image_reaction(memory, item['image_id'], item['observation'], item['ai'], lambda _: None, journal=False)
                count += 1
            except (ValueError, KeyError, TypeError):
                continue
    if count:
        sync_vectors(memory)
    return count
