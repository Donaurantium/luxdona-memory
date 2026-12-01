"""Bounded-memory search of the assistant's existing river and semantic highlights."""
import datetime as dt
import heapq
import json
import re

_STOP=set('a an and are as at be been but by can did do does for from had has have how i in is it me my of on or our she that the their them then there they this to was we were what when where who with you your remember recall find search tell about conversation talking talked discussion time date'.split())
_MONTHS={name.lower():i for i,name in enumerate(['','january','february','march','april','may','june','july','august','september','october','november','december']) if name}
_MONTHS.update({k[:3]:v for k,v in list(_MONTHS.items()) if k})
_MAX_LINE=4*1024*1024

def parse_query(query):
    text=query.strip(); remaining=text; date=None; clock=None
    m=re.search(r'\b(\d{4})-(\d{1,2})-(\d{1,2})\b',remaining)
    if m:
        date=(int(m[1]),int(m[2]),int(m[3]));remaining=remaining[:m.start()]+' '+remaining[m.end():]
    else:
        m=re.search(r'\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b',remaining)
        if m:
            date=(int(m[3]) if m[3] else None,int(m[1]),int(m[2]));remaining=remaining[:m.start()]+' '+remaining[m.end():]
        else:
            names='|'.join(sorted(_MONTHS,key=len,reverse=True))
            m=re.search(r'\b('+names+r')\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b',remaining,re.I)
            if m:
                date=(int(m[3]) if m[3] else None,_MONTHS[m[1].lower()],int(m[2]));remaining=remaining[:m.start()]+' '+remaining[m.end():]
    if date:
        try:dt.date(date[0] or 2000,date[1],date[2])
        except ValueError:raise ValueError('The requested date is invalid.')
    m=re.search(r'\b(\d{1,2})(?::(\d{2}))\s*(am|pm)?\b|\b(\d{1,2})\s*(am|pm)\b',remaining,re.I)
    if m:
        hour=int(m[1] or m[4]);minute=int(m[2] or 0);ampm=(m[3] or m[5] or '').lower()
        if minute>59 or (ampm and not 1<=hour<=12) or (not ampm and hour>23):raise ValueError('The requested time is invalid.')
        if ampm:hour=(hour%12)+(12 if ampm=='pm' else 0)
        clock=(hour,minute);remaining=remaining[:m.start()]+' '+remaining[m.end():]
    words=[w for w in re.findall(r'[^\W_]+',remaining.casefold()) if len(w)>1 and w not in _STOP]
    words=list(dict.fromkeys(words))[:12]
    if not words and not date and not clock:
        words=re.findall(r'[^\W_]+',remaining.casefold())[:12]
    return {'phrase':remaining.strip().casefold(),'terms':words,'date':date,'time':clock}

def _timestamp_matches(value,date,clock):
    if not date and not clock:return True
    if not isinstance(value,str):return False
    try:stamp=dt.datetime.fromisoformat(value.strip().replace('Z','+00:00'))
    except ValueError:return False
    if date and ((date[0] is not None and date[0]!=stamp.year) or date[1]!=stamp.month or date[2]!=stamp.day):return False
    if clock and (clock[0],clock[1])!=(stamp.hour,stamp.minute):return False
    return True

def _excerpt(text,terms,limit=1200):
    if not isinstance(text,str):return ''
    if len(text)<=limit:return text
    folded=text.casefold();positions=[folded.find(t) for t in terms];positions=[p for p in positions if p>=0]
    pos=min(positions) if positions else 0;start=max(0,pos-limit//3);end=min(len(text),start+limit)
    return ('…' if start else '')+text[start:end]+('…' if end<len(text) else '')

def search_river(path,query,limit):
    spec=parse_query(query);terms=spec['terms'];heap=[];skipped=0;lines=0
    with open(path,'rb') as stream:
        while True:
            raw=stream.readline(_MAX_LINE+1)
            if not raw:break
            lines+=1
            if len(raw)>_MAX_LINE:
                skipped+=1
                while raw and not raw.endswith(b'\n'):raw=stream.readline(_MAX_LINE+1)
                continue
            try:
                entry=json.loads(raw)
                if not isinstance(entry,dict):continue
                user=entry.get('user','');ai=entry.get('ai','');timestamp=entry.get('timestamp','')
                if not isinstance(user,str):user=''
                if not isinstance(ai,str):ai=''
                if not _timestamp_matches(timestamp,spec['date'],spec['time']):continue
                text=(user+'\n'+ai).casefold()
                hits=sum(1 for term in terms if term in text)
                if terms and not hits:continue
                phrase=spec['phrase'];exact=bool(phrase and phrase in text)
                score=(100 if exact else 0)+100*hits/max(1,len(terms))
                key=(score,lines)
                if len(heap)>=limit and key<=heap[0][:2]:continue
                item={'_line_num':lines,'timestamp':timestamp,'user':_excerpt(user,terms),'ai':_excerpt(ai,terms),'match_type':'exact phrase' if exact else ('matching words' if terms else 'timestamp'), 'matched_terms':hits,'query_terms':len(terms)}
                if len(heap)<limit:heapq.heappush(heap,(score,lines,item))
                else:heapq.heapreplace(heap,(score,lines,item))
            except (ValueError,TypeError,UnicodeError):continue
    return [x[2] for x in sorted(heap,reverse=True)],{'lines_scanned':lines,'oversized_lines_skipped':skipped,'date_filter':spec['date'],'time_filter':spec['time']}

def search(memory,query,limit):
    spec=parse_query(query)
    results,coverage=search_river(memory.river.path,query,limit)
    response={'ok':True,'kind':'memory_search','path':str(memory.river.path),'results':results,'semantic_results':[],'coverage':coverage}
    if not spec['date'] and not spec['time']:
        try:
            vector=memory.embedder.embed(query[:2000]);hits=memory._fast_vector_search(vector,top_k=limit)
            response['semantic_results']=[{'id':h.get('id'),'summary':h.get('summary',''),'user_text':_excerpt(h.get('user_text',''),spec['terms']),'ai_text':_excerpt(h.get('ai_text',''),spec['terms']),'timestamp':h.get('created_ts',''),'similarity':h.get('_vector_score'),'match_type':'semantic highlight'} for h in hits]
        except Exception as exc:response['semantic_error']='Semantic highlight search unavailable: '+str(exc)
    else:response['semantic_note']='Date/time filtering applies to river timestamps; semantic highlights were not included.'
    return response
