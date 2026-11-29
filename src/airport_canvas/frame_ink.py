"""Compare what two source trees paint, within a tolerance. Opens no window and uses no network.

    python frame_ink.py DIR                    every sample in docs/ac-projects against the tree in DIR,
                                               e.g. an export of main: git archive main | tar -x -C DIR
    python frame_ink.py DIR ZSQD VMMC          selected samples
    python frame_ink.py DIR --moves 2          also move two objects of each kind and compare after every move
    python frame_ink.py DIR --tolerance 0.01   metres a line may lie from its counterpart (default 0.001)
    python frame_ink.py DIR --allow 25         metres of unmatched line accepted in a frame (default 0)
    python frame_ink.py DIR --owners           paint must also belong to the same object

frame_check.py --reference wants identical frames. That is too strict for a change
that cuts the same paint into different pieces, as the tiled edge lines do. Here the
paint itself is compared. Items are grouped by everything except their points; the
lines of a group must lie within the tolerance of the other tree's lines of that group
and its filled shapes must cover the same ground. Anything else that is drawn, the
automatic marks and the junctions must be equal. Where a line is cut, where its dash
pattern starts and how a filled area is divided into pieces are not compared.
"""
import argparse,collections,json,os,pickle,subprocess,sys,tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE=Path(__file__).resolve().parent
# How a line is cut decides its dash phase; the clearance flag is written by paint12 and read by nothing.
LOOSE=('dash_offset','exact_clearance12')


def arguments():
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('reference',help='source directory of the version to compare with')
    parser.add_argument('samples',nargs='*',help='sample names without .ACP (default: all)')
    parser.add_argument('--moves',type=int,default=0,help='objects of each kind to move, comparing after every move')
    parser.add_argument('--tolerance',type=float,default=.001,help='metres a line may lie from its counterpart')
    parser.add_argument('--allow',type=float,default=0.,help='metres of unmatched line accepted in a frame')
    parser.add_argument('--allow-area',type=float,default=.01,help='square metres of differing fill accepted in a frame')
    parser.add_argument('--owners',action='store_true',help='paint must also belong to the same object')
    parser.add_argument('--jobs',type=int,default=max(1,min(4,(os.cpu_count() or 2)//2)))
    return parser.parse_args()


def build_frames(source,name,folder,moves):
    """In a process of its own: the full frames of one sample as the tree in `source` builds them."""
    import copy
    import frame_check
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    sys.path[0]=str(Path(source).resolve())
    from qt_core21 import application
    application()
    from airport_scene import AirportScene
    import live_gui
    scene=AirportScene.load(frame_check.SAMPLES/(name+'.ACP'));labels=[]
    def keep(label):
        frame=live_gui.build_frame(copy.deepcopy(scene.data),frame_check.OPTIONS,False)[:3]
        Path(folder,f'{len(labels)}.pickle').write_bytes(pickle.dumps(frame,pickle.HIGHEST_PROTOCOL));labels.append(label)
    keep('open')
    for label,edit in frame_check.steps(scene,moves,0) if moves else ():
        if not label.startswith('move '):continue
        try:edit()
        except Exception:continue
        keep(label)
    Path(folder,'labels.json').write_text(json.dumps(labels),encoding='utf-8')


def ink(rows):
    from shapely import LineString,Polygon,make_valid,unary_union
    shapes=[]
    for item in rows:
        points=item['points']
        if item['type']=='line' and len(points)>1:shapes.append(LineString(points))
        elif item['type']=='polygon' and len(points)>2:shapes.append(make_valid(Polygon(points)))
    return unary_union(shapes)


def place(shape):
    parts=list(getattr(shape,'geoms',[shape]))
    point=max(parts,key=lambda part:part.length).representative_point()
    return f'near ({point.x:.1f}, {point.y:.1f})'


def compare(new,old,args):
    """What two frames paint differently: unmatched line in metres, differing fill in m2, other differences, details."""
    text=lambda item:json.dumps(item,sort_keys=True,default=repr)
    ours=collections.Counter(map(text,new[0]));theirs=collections.Counter(map(text,old[0]))
    look=lambda item:json.dumps({k:v for k,v in item.items() if k!='points' and k not in LOOSE and (args.owners or k!='oid')},sort_keys=True)
    groups=collections.defaultdict(lambda:([],[]))
    for side,rows in enumerate(((ours-theirs).elements(),(theirs-ours).elements())):
        for row in rows:
            item=json.loads(row);groups[look(item)][side].append(item)
    shared={}
    def uncovered(style,shape,size):
        """The part of `shape` that the items both trees have in common do not paint either."""
        if size(shape)<=1e-6:return shape
        if not shared:
            shared[None]=[]
            for row in ours&theirs:
                item=json.loads(row)
                if item.get('type') in ('line','polygon') and len(item['points'])>1:shared.setdefault(look(item),[]).append(item)
        x0,y0,x1,y1=shape.bounds;near=[]
        for item in shared.get(style,()):
            xs=[p[0] for p in item['points']];ys=[p[1] for p in item['points']]
            if max(xs)>=x0-1 and min(xs)<=x1+1 and max(ys)>=y0-1 and min(ys)<=y1+1:near.append(item)
        return shape.difference(ink(near).buffer(args.tolerance)) if near else shape
    length=area=0.;other=0;details=[]
    for style,(a,b) in groups.items():
        kind=json.loads(style).get('type')
        if kind in ('line','polygon'):
            first=ink(a);second=ink(b);size=(lambda shape:shape.length) if kind=='line' else (lambda shape:shape.area)
            extra=uncovered(style,first.difference(second.buffer(args.tolerance)),size);missing=uncovered(style,second.difference(first.buffer(args.tolerance)),size)
            apart=size(extra)+size(missing)
            if kind=='line':
                length+=apart
                if apart>1e-6:details.append((apart,f'{apart:.3f} m of line {place(extra if extra.length>=missing.length else missing)}: {style[:150]}'))
            else:
                area+=apart
                if apart>1e-6:details.append((apart,f'{apart:.6f} m2 of fill {place(extra if extra.area>=missing.area else missing)}: {style[:150]}'))
        else:
            strip=lambda rows:sorted(text({k:v for k,v in item.items() if k not in LOOSE}) for item in rows)
            if strip(a)!=strip(b):
                other+=max(len(a),len(b));details.append((float('inf'),f'{len(a)} against {len(b)} items: {style[:150]}'))
    if new[1]!=old[1]:other+=1;details.append((float('inf'),'automatic marks differ'))
    if new[2]!=old[2]:other+=1;details.append((float('inf'),'junctions differ'))
    return length,area,other,[row for _,row in sorted(details,reverse=True)],sum((ours-theirs).values()),len(new[0])


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--child':
        build_frames(sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5]));return 0
    args=arguments()
    import frame_check
    names=args.samples or sorted(path.stem for path in frame_check.SAMPLES.glob('*.ACP'))
    def frames(source,folder,name):
        os.makedirs(folder)
        result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--child',source,name,folder,str(args.moves)],capture_output=True,text=True)
        return [line for line in (result.stdout+result.stderr).splitlines() if line.strip() and 'propagateSizeHints' not in line and 'qt.qpa.fonts' not in line]
    failed=False
    with ThreadPoolExecutor(max_workers=args.jobs) as pool,tempfile.TemporaryDirectory() as root:
        jobs={name:[(str(Path(root,name,side)),pool.submit(frames,source,str(Path(root,name,side)),name))
                    for side,source in (('new',str(HERE)),('old',args.reference))] for name in names}
        for name,sides in jobs.items():
            problems=[line for _,job in sides for line in job.result()]
            try:new,old=(json.loads(Path(folder,'labels.json').read_text(encoding='utf-8')) for folder,_ in sides)
            except OSError:
                print(f'{name}: could not build the frames\n'+'\n'.join(problems[-6:]),flush=True);failed=True;continue
            if new!=old:print(f'{name}: the two trees accepted different edits ({len(new)} against {len(old)} frames)',flush=True);failed=True
            for index,label in enumerate(new):
                if index>=len(old) or old[index]!=label:break
                pair=[pickle.loads(Path(folder,f'{index}.pickle').read_bytes()) for folder,_ in sides]
                length,area,other,details,differing,count=compare(*pair,args)
                good=length<=args.allow+1e-6 and area<=args.allow_area and not other
                failed|=not good
                print(f'{"ok  " if good else "FAIL"} {name} {label:<28s} {differing} of {count} items differ; line beyond {args.tolerance*1000:g} mm: {length:.3f} m; '
                      f'fill: {area:.6f} m2; other: {other}',flush=True)
                for row in details[:0 if good and length<=1e-6 else 4]:print('       '+row,flush=True)
    print('Ink check passed' if not failed else 'Ink check FAILED',flush=True)
    return 1 if failed else 0


if __name__=='__main__':sys.exit(main())
