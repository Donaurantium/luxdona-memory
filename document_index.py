"""Incremental, durable semantic indexing for the assistant's knowledge library."""
from pathlib import Path
import hashlib
import heapq
import os
import shutil
import sqlite3
import threading
import time
import numpy as np


class IndexDiskSpaceError(RuntimeError):
    pass


class IndexBatchComplete(Exception):
    pass


class DocumentIndex:
    CHARS = 800
    MAX_TOKENS = 500  # The shared BGE model has a 512-token context.
    INTERVAL = 1.0   # Yield between embeddings so conversation remains responsive.
    CYCLE_SECONDS = 8 * 60 * 60
    BATCH_CHUNKS = 256
    NEAR_COMPLETE_FRACTION = 0.90
    MIN_FREE = int(3.5 * 1024**3)

    def __init__(self, root, database, swarm, status, error):
        self.root=Path(root).resolve(); self.database=Path(database)
        self.swarm=swarm; self.status=status; self.error=error
        self._stop=threading.Event(); self._thread=None
        self._lock=threading.RLock(); self.db=None
        self._new_chunks=0
        self._cycle_chunks=0

    def _open(self):
        self.database.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.database,check_same_thread=False,timeout=30)
        self.db.row_factory=sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        with self.db:
            self.db.executescript('''
            CREATE TABLE IF NOT EXISTS chunks (hash TEXT PRIMARY KEY, text TEXT NOT NULL,
                vector BLOB NOT NULL, dim INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, sha TEXT NOT NULL,
                complete INTEGER NOT NULL DEFAULT 0, size INTEGER, mtime_ns INTEGER);
            CREATE TABLE IF NOT EXISTS occurrences (path TEXT NOT NULL, sha TEXT NOT NULL,
                position INTEGER NOT NULL, chunk_hash TEXT NOT NULL,
                PRIMARY KEY(path,sha,position));
            CREATE INDEX IF NOT EXISTS occurrences_chunk ON occurrences(chunk_hash);
            CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            ''')
            columns={row[1] for row in self.db.execute('PRAGMA table_info(files)')}
            if 'size' not in columns:self.db.execute('ALTER TABLE files ADD COLUMN size INTEGER')
            if 'mtime_ns' not in columns:self.db.execute('ALTER TABLE files ADD COLUMN mtime_ns INTEGER')

    def start(self):
        with self._lock:
            if self._thread and self._thread.is_alive():return self
            if self.db is None:self._open()
            self._stop.clear()
            self._thread=threading.Thread(target=self._loop,name='document-index',daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        worker=self._thread
        if worker and worker is not threading.current_thread():worker.join()
        self._thread=None

    def close(self):
        self.stop()
        with self._lock:
            if self.db is not None:
                self.db.close();self.db=None

    def _paths(self):
        if not self.root.is_dir():raise FileNotFoundError(f'Knowledge folder not found: {self.root}')
        paths=[]
        for path in self.root.rglob('*'):
            if path.is_symlink():
                raise RuntimeError(f'Symlink needs review before indexing: {path.relative_to(self.root)}')
            if not path.is_file():continue
            if path.suffix.lower() not in ('.md','.txt','.tsv'):
                raise RuntimeError(f'Unsupported knowledge file needs review: {path.relative_to(self.root)}')
            paths.append(path)
        # Start with Claude's memories, then cover the rest of the library.
        return sorted(paths, key=lambda p: (
            p.relative_to(self.root).parts[0] != 'priority-notes',
            p.relative_to(self.root).as_posix()))

    def _token_count(self,text):
        embedder=self.swarm._shared_embedder
        if embedder is None or getattr(embedder,'_llm',None) is None:
            raise RuntimeError('Shared BGE tokenizer is unavailable; cannot verify complete chunks.')
        with embedder._lock:
            return len(embedder._llm.tokenize(text.encode('utf-8'),add_bos=True))

    def _chunks(self,text):
        start=0
        while start<len(text):
            end=min(len(text),start+self.CHARS)
            if self._token_count(text[start:end])>self.MAX_TOKENS:
                lo,hi=start+1,end
                while lo<hi:
                    mid=(lo+hi+1)//2
                    if self._token_count(text[start:mid])<=self.MAX_TOKENS:lo=mid
                    else:hi=mid-1
                end=lo
                if self._token_count(text[start:end])>self.MAX_TOKENS:
                    raise ValueError('A single character exceeds the embedding token budget.')
            yield text[start:end]
            start=end

    def _one_file(self,path):
        rel=path.relative_to(self.root).as_posix()
        st=path.stat()
        with self._lock:
            row=self.db.execute('SELECT complete,size,mtime_ns FROM files WHERE path=?',(rel,)).fetchone()
            if row and row['complete'] and row['size']==st.st_size and row['mtime_ns']==st.st_mtime_ns:
                return
        raw=path.read_bytes();sha=hashlib.sha256(raw).hexdigest()
        text=raw.decode('utf-8')
        with self._lock,self.db:
            self.db.execute('INSERT INTO files(path,sha,complete,size,mtime_ns) VALUES(?,?,0,?,?) '
                'ON CONFLICT(path) DO UPDATE SET sha=excluded.sha,complete=0,size=excluded.size,mtime_ns=excluded.mtime_ns',
                (rel,sha,st.st_size,st.st_mtime_ns))
        for pos,chunk in enumerate(self._chunks(text)):
            if self._stop.is_set():return
            normalized=chunk.strip()
            if not normalized:continue  # Whitespace has no standalone source text to embed.
            digest=hashlib.sha256(normalized.encode('utf-8')).hexdigest()
            with self._lock:
                existing=self.db.execute('SELECT 1 FROM chunks WHERE hash=?',(digest,)).fetchone()
            if existing is None:
                if shutil.disk_usage(self.database.parent).free < self.MIN_FREE:
                    raise IndexDiskSpaceError('Document indexing paused: free disk space is below 3.5 GiB.')
                vector=np.asarray(self.swarm.embed(normalized),dtype=np.float32)
                if vector.ndim!=1 or vector.size!=self.swarm.dim or not np.isfinite(vector).all():
                    raise ValueError('Embedding returned an invalid vector.')
                with self._lock,self.db:
                    self.db.execute('INSERT OR IGNORE INTO chunks(hash,text,vector,dim) VALUES(?,?,?,?)',
                                    (digest,normalized,vector.tobytes(),len(vector)))
                    self.db.execute('INSERT OR REPLACE INTO occurrences(path,sha,position,chunk_hash) VALUES(?,?,?,?)',
                                    (rel,sha,pos,digest))
                self._new_chunks+=1
                self._cycle_chunks+=1
                if self._new_chunks % 1000 == 0:
                    self.status(f'Knowledge indexing: {self._new_chunks:,} new chunks embedded this session; indexing continues.')
                if self._stop.wait(self.INTERVAL):return
                if self._cycle_chunks>=self.BATCH_CHUNKS:
                    raise IndexBatchComplete()
            else:
                with self._lock,self.db:
                    self.db.execute('INSERT OR REPLACE INTO occurrences(path,sha,position,chunk_hash) VALUES(?,?,?,?)',
                                    (rel,sha,pos,digest))
                if self._stop.wait(0.01):return
        if self._stop.is_set():return
        # Never claim a changed file completed; its new version is indexed next pass.
        now=path.stat()
        if now.st_size!=st.st_size or now.st_mtime_ns!=st.st_mtime_ns:
            return
        with self._lock,self.db:
            self.db.execute('UPDATE files SET complete=1 WHERE path=? AND sha=?',(rel,sha))

    def _scan(self):
        if shutil.disk_usage(self.database.parent).free < self.MIN_FREE:
            raise IndexDiskSpaceError('Document indexing paused: free disk space is below 3.5 GiB.')
        paths=self._paths(); errors=[]
        if not paths:raise RuntimeError('No supported knowledge files found; indexing is not complete.')
        active={p.relative_to(self.root).as_posix() for p in paths}
        with self._lock,self.db:
            for row in self.db.execute('SELECT path FROM files').fetchall():
                if row['path'] not in active:
                    self.db.execute('DELETE FROM files WHERE path=?',(row['path'],))
        for path in paths:
            if self._stop.is_set():return
            try:self._one_file(path)
            except (IndexDiskSpaceError,IndexBatchComplete):raise
            except Exception as exc:
                errors.append(path.name+': '+str(exc))
        if errors:
            raise RuntimeError(f'{len(errors)} knowledge file(s) could not be indexed; first: {errors[0]}')
        if self._stop.is_set():return
        # Recheck source identities and the inventory before announcing completion.
        current=self._paths()
        if current!=paths:return
        manifest=[]
        with self._lock:
            for path in current:
                rel=path.relative_to(self.root).as_posix()
                row=self.db.execute('SELECT sha,complete,size,mtime_ns FROM files WHERE path=?',(rel,)).fetchone()
                stat=path.stat()
                if not row or not row['complete'] or row['size']!=stat.st_size or row['mtime_ns']!=stat.st_mtime_ns:
                    return
                manifest.append((rel,row['sha']))
            fingerprint=hashlib.sha256(repr(manifest).encode()).hexdigest()
            row=self.db.execute("SELECT value FROM settings WHERE key='announced'").fetchone()
            if row and row[0]==fingerprint:return
            count=self.db.execute('''SELECT COUNT(DISTINCT o.chunk_hash) FROM occurrences o
                JOIN files f ON f.path=o.path AND f.sha=o.sha''').fetchone()[0]
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO settings(key,value) VALUES('announced',?)",(fingerprint,))
        self.status(f'Knowledge library indexing complete: {len(paths)} files; {count} unique text chunks embedded. Add more files whenever you like.')

    def _warn_if_near_complete(self):
        """Warn once per library snapshot when at least 90% of its bytes are covered."""
        paths=self._paths()
        if not paths:return
        with self._lock:
            rows={r['path']:r for r in self.db.execute(
                'SELECT path,complete,size,mtime_ns FROM files').fetchall()}
            total=complete=0;inventory=[];all_complete=True
            for path in paths:
                rel=path.relative_to(self.root).as_posix();stat=path.stat()
                inventory.append((rel,stat.st_size,stat.st_mtime_ns));total+=stat.st_size
                row=rows.get(rel)
                done=bool(row and row['complete'] and row['size']==stat.st_size
                          and row['mtime_ns']==stat.st_mtime_ns)
                if done:complete+=stat.st_size
                else:all_complete=False
            if not total or all_complete or complete/total < self.NEAR_COMPLETE_FRACTION:return
            fingerprint=hashlib.sha256(repr(inventory).encode()).hexdigest()
            warned=self.db.execute("SELECT value FROM settings WHERE key='near_complete'").fetchone()
            if warned and warned[0]==fingerprint:return
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO settings(key,value) VALUES('near_complete',?)",(fingerprint,))
        self.status(f'Knowledge library is nearing completion: about {complete/total:.0%} of file bytes are fully indexed. You can add fresh material whenever you like.')

    def _loop(self):
        self.status('Knowledge indexing uses small batches every eight hours; saved chunks are reused.')
        while not self._stop.is_set():
            with self._lock:
                row=self.db.execute("SELECT value FROM settings WHERE key='next_cycle'").fetchone()
            remaining=max(0.0,float(row[0])-time.time()) if row else 0.0
            if remaining and self._stop.wait(remaining):return
            if self._stop.is_set():return
            # Persist the next start before work begins, so restarts do not
            # accidentally turn the eight-hour schedule into continuous indexing.
            with self._lock,self.db:
                self.db.execute("INSERT OR REPLACE INTO settings(key,value) VALUES('next_cycle',?)",
                                (str(time.time()+self.CYCLE_SECONDS),))
            self._cycle_chunks=0
            try:self._scan()
            except IndexBatchComplete:
                self.status(f'Knowledge indexing paused after {self._cycle_chunks} new chunks; the next batch follows the eight-hour schedule.')
                try:self._warn_if_near_complete()
                except Exception as exc:self.error('Knowledge indexing progress check: '+str(exc))
            except Exception as exc:self.error('Knowledge document indexing: '+str(exc))

    def search(self,query_vector,limit=4):
        if self.db is None or query_vector is None:return []
        q=np.asarray(query_vector,dtype=np.float32)
        if not np.isfinite(q).all() or np.linalg.norm(q)<1e-10:return []
        q=q/np.linalg.norm(q); best=[]
        with self._lock:
            cursor=self.db.execute('''SELECT c.hash,c.text,c.vector,c.dim,
                (SELECT o.path FROM occurrences o JOIN files f ON f.path=o.path AND f.sha=o.sha
                 WHERE o.chunk_hash=c.hash LIMIT 1) AS path FROM chunks c''')
            while True:
                rows=cursor.fetchmany(128)
                if not rows:break
                for row in rows:
                    if row['path'] is None or row['dim']!=q.size:continue
                    vec=np.frombuffer(row['vector'],dtype=np.float32)
                    norm=float(np.linalg.norm(vec))
                    if norm<=1e-10:continue
                    score=float(np.dot(q,vec)/norm)
                    if score < 0.35:continue
                    item=(score,row['hash'],row['path'],row['text'])
                    if len(best)<limit:heapq.heappush(best,item)
                    elif score>best[0][0]:heapq.heapreplace(best,item)
        return [dict(score=s,path=p,text=t) for s,_,p,t in sorted(best,reverse=True)]

    def sample(self,rng):
        """Sample an active, already embedded chunk for Luxdona's below loop."""
        if self.db is None:return None
        with self._lock:
            maximum=self.db.execute('SELECT MAX(rowid) FROM chunks').fetchone()[0]
            if not maximum:return None
            for _ in range(8):
                start=rng.randint(1,maximum)
                row=self.db.execute('''SELECT c.text,c.vector,c.dim,
                    (SELECT o.path FROM occurrences o JOIN files f ON f.path=o.path AND f.sha=o.sha
                     WHERE o.chunk_hash=c.hash LIMIT 1) AS path
                    FROM chunks c WHERE c.rowid>=? ORDER BY c.rowid LIMIT 1''',(start,)).fetchone()
                if row and row['path'] is not None and row['dim']==self.swarm.dim:
                    return row['path'],row['text'],np.frombuffer(row['vector'],dtype=np.float32).copy()
        return None
