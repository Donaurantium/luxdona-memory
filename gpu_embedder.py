"""GPU BGE service wrapper with original CPU embedder as a fallback."""
import json,logging,os,signal,socket,subprocess,tempfile,threading,time
import math
from pathlib import Path
from urllib.request import Request,build_opener,ProxyHandler
from urllib.error import URLError

ROOT=Path(__file__).resolve().parent.parent
OPENER=build_opener(ProxyHandler({}))
log=logging.getLogger(__name__)

def _gpu_free():
    return int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=3).strip())

def _studio_idle():
    try:
        with OPENER.open('http://127.0.0.1:7865/api/status',timeout=2) as r:return json.load(r).get('busy') is False
    except URLError as exc:
        return isinstance(exc.reason,ConnectionRefusedError)
    except Exception:return False

class GPUBGEEmbedder:
    def __init__(self,cpu):
        self.cpu=cpu;self._llm=cpu._llm;self._lock=cpu._lock
        self._guard=threading.RLock();self._closed=threading.Event()
        self._process=None;self._log=None;self._port=None;self._next_retry=0
        self._watcher=threading.Thread(target=self._watch,name='gpu-embedder',daemon=True)
        self._watcher.start()
    @property
    def dim(self):return self.cpu.dim
    def _stop_locked(self):
        process=self._process;self._process=None;self._port=None
        if process is not None and process.poll() is None:
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                process.wait()
        if self._log is not None:self._log.close();self._log=None
    def _watch(self):
        while not self._closed.wait(.5):
            try:
                if self._process is not None and (not _studio_idle() or _gpu_free()<1800):
                    with self._guard:self._stop_locked()
            except Exception:
                with self._guard:self._stop_locked()
    def _start_locked(self):
        if self._process is not None and self._process.poll() is None:return True
        self._stop_locked()
        if self._closed.is_set() or time.monotonic()<self._next_retry:return False
        try:
            if not _studio_idle() or _gpu_free()<2300:return False
            with socket.socket() as s:s.bind(('127.0.0.1',0));self._port=s.getsockname()[1]
            self._log=tempfile.TemporaryFile(mode='w+t')
            cmd=[str(ROOT/'.runtime/lfm3/llama-server'),'-m',str(ROOT/'weights/bge-large-en.Q4_K_M.gguf'),
                 '--host','127.0.0.1','--port',str(self._port),'--embedding','--pooling','cls','--embd-normalize','-1',
                 '-c','512','-b','512','--parallel','1','--threads','4','--fit','off','--device','CUDA0','-ngl','99']
            self._process=subprocess.Popen(cmd,stdout=self._log,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+30
            while time.monotonic()<deadline:
                if self._process.poll() is not None:raise RuntimeError('GPU embedder exited')
                try:
                    with OPENER.open(f'http://127.0.0.1:{self._port}/health',timeout=1) as r:
                        if json.load(r).get('status')=='ok':return True
                except Exception:pass
                time.sleep(.2)
            raise TimeoutError('GPU embedder startup timed out')
        except Exception as exc:
            log.info('GPU embedder unavailable; using CPU: %s',type(exc).__name__)
            self._next_retry=time.monotonic()+30;self._stop_locked();return False
    def embed(self,text):
        text=(text or '')[:2000].strip() or 'empty'
        with self._guard:
            try:
                if _studio_idle() and self._start_locked():
                    body=json.dumps({'content':text}).encode()
                    req=Request(f'http://127.0.0.1:{self._port}/embedding',data=body,headers={'Content-Type':'application/json'})
                    with OPENER.open(req,timeout=30) as r:result=json.load(r)
                    vector=result[0]['embedding'];vector=vector[0] if isinstance(vector[0],list) else vector
                    if len(vector)!=self.dim or not all(math.isfinite(float(x)) for x in vector):raise ValueError('GPU embedding is invalid')
                    return [float(x) for x in vector]
            except Exception as exc:
                log.info('GPU embedding failed; using CPU: %s',type(exc).__name__)
                self._next_retry=time.monotonic()+30;self._stop_locked()
            return self.cpu.embed(text)
    def close(self):
        self._closed.set()
        with self._guard:self._stop_locked()
        self._watcher.join(timeout=5)
