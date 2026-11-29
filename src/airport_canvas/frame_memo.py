"""Reuse unchanged geometry between editing frames.

Every commit rebuilds the frame from a fresh copy of the project. Most passes
read only part of that copy, so each result is stored under a digest of the
data the pass can read and restored when exactly that data comes back.

Nothing here is tied to a scene object or a revision number: keys are content
digests, so undo, redo and reopening a project hit the same entries. Results
are stored pickled and unpickled on every hit, so later passes may mutate what
they receive without touching the stored copy.

Callers that do not attach a FrameMemo to the scene (export, charts, audits)
always compute directly.
"""
import hashlib,json,pickle,re,threading

_TOKEN=re.compile(r'"([^"\\]+)"')
# Sections whose entries point at other objects that geometry follows.
_REFERENCE_SECTIONS=('movements','junctions','overrides')
# Project state that the map frame never reads: traced bitmaps, the F7 lighting
# and F8 chart documents, and window or tool preferences kept with the project.
VIEW_SECTIONS=('bitmap_layers',)
VIEW_META=('chart_f8','lighting_f7','airport_elevation','feet_prime','runway_elevation_unit','name',
           'dark_mode24','grid_visible','nav_visible','nav_position','scale_units14','space_pan',
           'tool_defaults','f6_stands20_18','enlarge_boards23')
# Objects placed on the pavement; pavement geometry itself never reads them.
OBJECT_KINDS=('STAND','EQUIPMENT','MARKING')
# Pavement outlines also ignore the object tree, moved automatic marks, and the
# per-object visibility and layer order applied when the frame is assembled.
PAVEMENT_FREE=('groups','generated_overrides','meta.object_display','meta.draw_order')


class Cancelled(Exception):
    """A background rebuild was told to give way to a newer edit."""

def _hash(payload):return hashlib.blake2b(payload,digest_size=16).digest()

def _text(value):
    try:return json.dumps(value,ensure_ascii=False,separators=(',',':')).encode('utf-8','surrogatepass')
    except (TypeError,ValueError):return pickle.dumps(value,pickle.HIGHEST_PROTOCOL)

def digest(value):
    """Content digest of a value handed from one pass to the next."""
    return _hash(_text(value))


class Snapshot:
    """Digests of one immutable project copy, split by section and by asset."""
    def __init__(self,data):
        assets=data.get('assets',{})
        ids=set(assets)
        self.order=list(assets)
        self.kinds={};self.digests={};self.references={}
        for aid,asset in assets.items():
            text=_text(asset)
            self.kinds[aid]=asset.get('kind')
            self.digests[aid]=_hash(text)
            self.references[aid]=ids.intersection(_TOKEN.findall(text.decode('utf-8','surrogatepass')))-{aid}
        self.sections=[];self.seeds=set()
        for name,value in data.items():
            if name=='assets' or name in VIEW_SECTIONS:continue
            if name=='meta' and isinstance(value,dict):
                # Kept per entry so a pass can leave single settings out of its key.
                for key,item in value.items():
                    if key not in VIEW_META:self.sections.append(('meta.'+key,_hash(_text(item))))
                continue
            text=_text(value)
            self.sections.append((name,_hash(text)))
            if name in _REFERENCE_SECTIONS:
                self.seeds|=ids.intersection(_TOKEN.findall(text.decode('utf-8','surrogatepass')))
        self._keys={};self._members={}

    def members(self,kinds):
        """Assets outside `kinds`, plus every asset they or a connection refer to."""
        included=self._members.get(kinds)
        if included is None:
            included={aid for aid in self.order if self.kinds[aid] not in kinds}
            pending=list(included)+[aid for aid in self.seeds if aid not in included]
            included.update(self.seeds)
            while pending:
                for ref in self.references[pending.pop()]:
                    if ref not in included:
                        included.add(ref);pending.append(ref)
            self._members[kinds]=included
        return included

    def own(self,aid,kinds):
        """Digest of one left-out asset and of whatever it refers to that is left out too."""
        members=self.members(tuple(kinds));found={aid};pending=[aid]
        while pending:
            for ref in self.references[pending.pop()]:
                if ref not in found and ref not in members:
                    found.add(ref);pending.append(ref)
        result=hashlib.blake2b(digest_size=16)
        for ref in sorted(found):result.update(ref.encode('utf-8','surrogatepass'));result.update(self.digests[ref])
        return result.digest()

    def key(self,kinds=(),sections=()):
        """Digest of the project without assets of `kinds` and without `sections`."""
        spec=(tuple(kinds),tuple(sections))
        cached=self._keys.get(spec)
        if cached is None:
            members=self.members(spec[0])
            result=hashlib.blake2b(digest_size=16)
            for name,value in self.sections:
                if name not in sections:result.update(name.encode('utf-8'));result.update(value)
            for aid in self.order:
                if aid in members:result.update(aid.encode('utf-8','surrogatepass'));result.update(self.digests[aid])
            cached=self._keys[spec]=result.digest()
        return cached


class FrameMemo:
    """Pickled pass results keyed by the content they were computed from."""
    def __init__(self,keep_frames=8,max_bytes=384*1024*1024):
        self.entries={};self.frame=0;self.keep_frames=keep_frames;self.max_bytes=max_bytes
        self.lock=threading.Lock();self.stats={};self.verify=False;self.mismatches=[]

    def snapshot(self,scene):
        state=(id(scene.data),scene.revision)
        cached=getattr(scene,'_frame_snapshot',None)
        if cached is None or cached[0]!=state:
            cached=scene._frame_snapshot=(state,Snapshot(scene.data))
        return cached[1]

    def attach(self,scene,snapshot=None):
        """Let the passes of one frame build use this store."""
        scene._frame_memo=self
        if snapshot is not None:scene._frame_snapshot=((id(scene.data),scene.revision),snapshot)
        with self.lock:self.frame+=1;self.stats={}

    def finish(self):
        """Drop results that recent frames no longer use."""
        with self.lock:
            limit=self.frame-self.keep_frames
            for key in [key for key,entry in self.entries.items() if entry[1]<limit]:del self.entries[key]
            total=sum(len(entry[0]) for entry in self.entries.values())
            if total>self.max_bytes:
                for key,entry in sorted(self.entries.items(),key=lambda row:row[1][1]):
                    if total<=self.max_bytes or entry[1]>=self.frame:break
                    total-=len(entry[0]);del self.entries[key]

    def recall(self,scene,name,compute,kinds,sections,inputs,own):
        parts=[name.encode('utf-8')]
        if kinds is not None:
            snapshot=self.snapshot(scene)
            parts.append(snapshot.key(kinds,sections))
            if own is not None:parts.append(snapshot.own(own,kinds))
        for value in inputs:parts.append(value if isinstance(value,bytes) else digest(value))
        key=b''.join(parts)
        with self.lock:
            entry=self.entries.get(key)
            if entry is not None:entry[1]=self.frame
            count=self.stats.setdefault(name,[0,0])
            count[0 if entry is not None else 1]+=1
        if entry is not None:
            value=pickle.loads(entry[0])
            if not self.verify:return value
            fresh=compute()
            if pickle.dumps(fresh,pickle.HIGHEST_PROTOCOL)!=entry[0] and not _same(fresh,value):
                self.mismatches.append(name)
            return fresh
        value=compute()
        payload=pickle.dumps(value,pickle.HIGHEST_PROTOCOL)
        with self.lock:self.entries[key]=[payload,self.frame]
        return value


def _same(a,b):
    try:return bool(a==b)
    except Exception:return False


def recall(scene,name,compute,*,kinds=(),sections=(),inputs=(),own=None):
    """Return `compute()`, reusing an earlier frame when the readable data is unchanged.

    kinds     asset kinds the pass never reads; such assets are left out of the
              key unless a connection or an included asset refers to them.
              None when the pass reads nothing but `inputs`
    sections  top-level project sections the pass never reads; 'meta.<entry>'
              names one entry of the meta section
    inputs    values handed to the pass besides the scene (hashed by content)
    own       id of the one asset the pass is about, when its kind is in `kinds`
    """
    cancel=getattr(scene,'_frame_cancel',None)
    if cancel is not None and cancel.is_set():raise Cancelled()
    memo=getattr(scene,'_frame_memo',None)
    if memo is None or scene._transaction_depth:return compute()
    return memo.recall(scene,name,compute,kinds,sections,inputs,own)
