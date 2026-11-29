"""Exact, shared pavement unions. GEOS wheels are bundled for this Windows build."""
from pathlib import Path
import sys
import os
if os.name=='nt' and sys.version_info[:2]==(3,12):
    vendor=Path(__file__).with_name('_vendor')
    if vendor.is_dir() and str(vendor) not in sys.path:sys.path.insert(0,str(vendor))
from shapely import Polygon,LineString,Point,GeometryCollection,unary_union as _union_raw,make_valid,line_merge,STRtree,set_precision
from shapely.errors import GEOSException
import scene_geometry as g

def unary_union(geometries,grid_size=None,**kwargs):
    """Retry overlay topology failures on a sub-millimetre drawing grid.

    Scene coordinates are never modified. Materialize iterators once so that
    the recovery attempt cannot accidentally union an exhausted generator.
    """
    geometries=list(geometries)
    try:
        return _union_raw(geometries,**dict(kwargs,**({'grid_size':grid_size} if grid_size is not None else {})))
    except GEOSException as exc:
        if 'TopologyException' not in str(exc):raise
        precision=max(.0001,grid_size or 0)
        repaired=[set_precision(make_valid(shape),precision) for shape in geometries if shape is not None and not shape.is_empty]
        return _union_raw(repaired,grid_size=precision,**kwargs)

def polygon(points):
    if len(points)<3:return GeometryCollection()
    return make_valid(Polygon(points))

def parts(geometry,kind=None):
    if geometry is None or geometry.is_empty:return []
    if hasattr(geometry,'geoms'):return [part for child in geometry.geoms for part in parts(child,kind)]
    return [geometry] if kind is None or geometry.geom_type in kind else []

def lines(geometry):return parts(geometry,('LineString','LinearRing'))
def polygons(geometry):return parts(geometry,('Polygon',))

def route_ends(routes):
    """Both ends of every route as two coordinate arrays."""
    import numpy as np
    endpoints=[a['points'][i] for a in routes for i in (0,-1)]
    return np.array([e[0] for e in endpoints],dtype=float),np.array([e[1] for e in endpoints],dtype=float)

def ownership_vertices(coords,routes):
    """Keep short numbered segments selectable after a geometric union."""
    return split_paths([coords],route_ends(routes))[0]

def split_paths(paths,ends):
    """Cut every segment of several paths wherever a route end projects on it."""
    import numpy as np
    ex,ey=ends
    # Every route end is projected on every boundary segment. The arrays repeat
    # the scalar arithmetic operation for operation, a block of segments at a time.
    first=np.array([c[:2] for path in paths for c in path[:-1]],dtype=float).reshape(-1,2)
    last=np.array([c[:2] for path in paths for c in path[1:]],dtype=float).reshape(-1,2)
    count=len(first);cuts=[];step=max(1,1000000//max(1,len(ex)))
    for start in range(0,count,step):
        size=min(step,count-start)
        px=first[start:start+size,:1];py=first[start:start+size,1:2]
        dx=last[start:start+size,:1]-px;dy=last[start:start+size,1:2]-py;length2=dx*dx+dy*dy
        with np.errstate(divide='ignore',invalid='ignore'):t=((ex-px)*dx+(ey-py)*dy)/length2
        keep=(t>1e-8)&(t<1-1e-8)&(length2>1e-12)
        values=t[keep].tolist();bounds=np.searchsorted(keep.nonzero()[0],np.arange(size+1)).tolist()
        cuts.extend(values[bounds[k]:bounds[k+1]] for k in range(size))
    results=[];place=0
    for path in paths:
        result=[]
        for p,q in zip(path,path[1:]):
            sx,sy=q[0]-p[0],q[1]-p[1];found=cuts[place];place+=1
            result.extend([[p[0]+cut*sx,p[1]+cut*sy] for cut in (sorted({0.,*found}) if found else (0.,))])
        if len(path):result.append(list(path[-1]))
        results.append(result)
    return results

def aircraft_routes(scene):
    from pavement_geometry import route_objects
    from marks11 import legacy_reverse_routes
    result={aid:a for aid,a in route_objects(scene).items() if a['kind']!='RUNWAY'}
    for aid,a in list(result.items()):
        root=aid.split(':')[0]
        if root in scene.movements:result[aid]=dict(a,owner=root)
    result.update(legacy_reverse_routes(scene));return result

def aircraft_union(scene):
    return unary_union([LineString(a['points']).buffer(a['props']['width']/2,cap_style=2,join_style=1) for a in aircraft_routes(scene).values()])

def clip_extras(scene,items):
    mask=unary_union([polygon(g.rectangle(a['points'],a['props']['width']) if a['kind']=='RUNWAY' else a['points']) for a in scene.assets.values() if a['kind'] in ('RUNWAY','APRON')])
    out=[]
    for item in items:
        for p in polygons(polygon(item['points']).difference(mask)):
            out.append(dict(item,points=[list(q) for q in p.exterior.coords][:-1]))
    return out

def road_bend_patches(scene):
    from pavement_geometry import corridor
    roads=[a for a in scene.assets.values() if a['kind']=='ROAD']
    if not roads:return []
    filled=unary_union(polygon(corridor(a['points'],a['props']['width'])) for a in roads)
    extra=road_union(scene).difference(filled)
    result=[]
    from apron_ops20_18 import simple_parts
    tree=STRtree([LineString(a['points']) for a in roads])
    for part in simple_parts(extra):
        if part.area<.00001:continue
        point=part.representative_point()
        owner=roads[int(min(tree.query_nearest(point)))]
        result.append(dict(oid=owner['id'],points=[list(p) for p in part.exterior.coords][:-1],
                           kind='ROAD',type='polygon',fill=owner['props'].get('pavement_color','#737b83'),
                           surface10=True))
    return result


def road_union(scene):
    revision=(id(scene.data),scene.revision)
    cached=getattr(scene,'_road_union21_2',None)
    if not scene._transaction_depth and cached and cached[0]==revision:return cached[1]
    road=[a for a in scene.assets.values() if a['kind']=='ROAD']
    # The merged road surface is made from the roads alone, so it outlives edits to everything else.
    from frame_memo import recall
    result=recall(scene,'road_union',lambda:merged_roads(scene,road),kinds=None,inputs=(road,))
    if not scene._transaction_depth:scene._road_union21_2=revision,result
    return result


def merged_roads(scene,road):
    base=[LineString(a['points']).buffer(a['props']['width']/2,cap_style=2,join_style=1) for a in road]
    # Offset sampled halves jointly at smooth shared endpoints. Independent
    # flat caps otherwise expose a triangular internal edge at the join.
    from roads13 import is_smooth_bend
    for i,a in enumerate(road):
        for b in road[i+1:]:
            for ia in (0,-1):
                q=a['points'][ia]
                for ib in (0,-1):
                    if g.distance(q,b['points'][ib])<.05 and is_smooth_bend(a,b,q):
                        pa=a['points'] if ia==-1 else list(reversed(a['points']))
                        pb=b['points'] if ib==0 else list(reversed(b['points']))
                        base.append(LineString(pa+pb[1:]).buffer(min(a['props']['width'],b['props']['width'])/2,cap_style=2,join_style=1))
    # Recreate the junction fill without apron clipping for the edge topology.
    from roads10 import raw_surface_extras
    base.extend(polygon(item['points']) for item in raw_surface_extras(scene))
    return unary_union(base,grid_size=.0001)

# Edge paint is worked out in square tiles. The origin is off the round numbers that
# drawn coordinates tend to sit on, so that no painted line runs along a tile border.
EDGE_TILE=250.;EDGE_ORIGIN=(.123,.457);EDGE_MARGIN=1.;EDGE_REACH=150.

def taxi_edges(scene,surfaces,holds,lighting=False,remember=None):
    """Taxiway edge paint, tile by tile.

    The painted outline inside a tile follows from the pavement pieces that touch
    the tile and the masks over it. Its stretches are then given to the routes
    within EDGE_REACH. `remember(values,compute)` may return the result of an
    earlier frame for the same values. Paint is cut at tile borders.
    """
    if lighting:return merged_taxi_edges(scene,surfaces,holds,True)
    import math
    import numpy as np
    from shapely import box
    from frame_memo import digest
    from pavement_geometry import crossings, route_objects
    routes={k:a for k,a in route_objects(scene).items() if a['kind']!='RUNWAY'}
    if not routes:return []
    joined_ends=set()
    for junction in crossings(scene):
        for aid,station in zip(junction['assets'],junction['stations']):
            if aid in routes:
                length=g.length(routes[aid]['points'])
                if min(station,length-station)<.5:joined_ends.add((aid,station>length/2))
    for movement in scene.movements.values():
        if not movement.get('pavement_visible',True):continue
        for end in ('from','to'):
            port=movement[end]
            aid=port['asset']
            if aid in routes:
                length=g.length(routes[aid]['points'])
                station=port['station']
                if min(station,length-station)<.5:joined_ends.add((aid,station>length/2))
    rows=[piece['points'] for piece in surfaces['pavement'] if piece['kind'] not in ('RUNWAY','APRON','ROAD') and len(piece['points'])>2]
    insets=(.075,.375);runway_clearance=max(.1,max(insets)+.075+.01)
    # Paint stops at aprons, at the cut around every runway and stopway, and at holding positions.
    sources=[('apron',a['points']) for a in scene.assets.values() if a['kind']=='APRON']
    blockers=[polygon(points).buffer(.46,join_style=2) for _,points in sources]
    for a in scene.assets.values():
        if a['kind']=='RUNWAY':
            sources.append(('runway',a['points'],a['props']['width']))
            blockers.append(polygon(g.rectangle(a['points'],a['props']['width'])).buffer(runway_clearance,join_style=2))
    for runway in surfaces.get('runways',()):
        u=g.unit(*runway['points'])
        for end,sign,q in (('a',-1,runway['points'][0]),('b',1,runway['points'][-1])):
            length=runway['props'].get('stopway_'+end,0)
            if length:
                tip=[q[k]+sign*u[k]*length for k in (0,1)]
                sources.append(('stopway',q,tip,runway['props']['width']))
                blockers.append(polygon(g.rectangle([q,tip],runway['props']['width'])).buffer(runway_clearance,join_style=2))
    for h in holds.values():
        q=h['point'];u=h['tangent'];half=h.get('half',1.05)+.15
        sources.append(('hold',q,u,half,h['span']))
        blockers.append(polygon(g.rectangle([[q[k]-u[k]*half for k in (0,1)],[q[k]+u[k]*half for k in (0,1)]],h['span']+.2)))
    kept=[index for index,shape in enumerate(blockers) if not shape.is_empty]
    sources=[sources[index] for index in kept];blockers=[blockers[index] for index in kept]
    cover=np.array([shape.bounds for shape in blockers],dtype=float).reshape(-1,4)
    size=EDGE_TILE;ox,oy=EDGE_ORIGIN;margin=EDGE_MARGIN
    def frame(cell):return (ox+cell[0]*size,oy+cell[1]*size,ox+(cell[0]+1)*size,oy+(cell[1]+1)*size)
    shapes={};tiles={}
    def shape(index):
        if index not in shapes:shapes[index]=polygon(rows[index])
        return shapes[index]
    for index,points in enumerate(rows):
        xs=[p[0] for p in points];ys=[p[1] for p in points]
        columns=range(math.floor((min(xs)-margin-ox)/size),math.floor((max(xs)+margin-ox)/size)+1)
        lines_=range(math.floor((min(ys)-margin-oy)/size),math.floor((max(ys)+margin-oy)/size)+1)
        if len(columns)*len(lines_)==1:tiles.setdefault((columns[0],lines_[0]),[]).append(index);continue
        # A long piece only belongs to the tiles it really passes through.
        for ix in columns:
            for iy in lines_:
                x0,y0,x1,y1=frame((ix,iy))
                if shape(index).intersects(box(x0-margin,y0-margin,x1+margin,y1+margin)):tiles.setdefault((ix,iy),[]).append(index)
    cells=sorted(tiles);ids=list(routes);axes={};out=[]
    def axis(aid):
        if aid not in axes:axes[aid]=(LineString(routes[aid]['points']),g.PathIndex(routes[aid]['points']))
        return axes[aid]
    within=[[] for _ in cells]
    if cells:
        tree=STRtree([axis(aid)[0] for aid in ids])
        for place,index in zip(*tree.query([box(*frame(cell)) for cell in cells],predicate='dwithin',distance=EDGE_REACH).tolist()):within[place].append(index)
    route_rows={};piece_keys={};source_keys={};ends=route_ends(routes.values())
    def route_row(aid):
        if aid not in route_rows:
            a=routes[aid];row=dict(id=aid,points=a['points'],owner=a.get('owner',aid),joined=[(aid,False) in joined_ends,(aid,True) in joined_ends])
            route_rows[aid]=(row,digest(row))
        return route_rows[aid]
    def keyed(store,index,value):
        if index not in store:store[index]=digest(value)
        return store[index]
    every=None
    for cell,near in zip(cells,within):
        members=tiles[cell];x0,y0,x1,y1=limits=frame(cell)
        masked=((cover[:,0]<=x1+margin)&(cover[:,2]>=x0-margin)&(cover[:,1]<=y1+margin)&(cover[:,3]>=y0-margin)).nonzero()[0].tolist()
        local=[route_row(ids[index]) for index in sorted(near)]
        def outline():return edge_paths(limits,[shape(index) for index in members],[blockers[index] for index in masked],insets)
        paths=outline() if remember is None else remember(
            (b'outline',(cell,insets),digest(b''.join(keyed(piece_keys,index,rows[index]) for index in members)),
             digest(b''.join(keyed(source_keys,index,sources[index]) for index in masked))),outline)
        if not paths:continue
        # A route end anywhere on the airport cuts the stretch it projects on, as it did before tiles.
        paths=split_paths(paths,ends)
        def marks(local=local,reach=EDGE_REACH):return edge_marks(paths,[row for row,_ in local],axis,reach)
        found=marks() if remember is None else remember((b'marks',paths,digest(b''.join(key for _,key in local))),marks)
        if found is None:
            # No route within reach of some stretch here: take the nearest of all of them.
            if every is None:every=[route_row(aid) for aid in ids]
            found=marks(every,None) if remember is None else remember((b'marks',paths,digest(b''.join(key for _,key in every)),b'every'),lambda:marks(every,None))
        out.extend(found)
    return out

def edge_paths(limits,shapes,blockers,insets):
    """Painted outline inside one tile: the inset pavement boundary without what the masks cover."""
    from shapely import box
    grid=.0001
    # Snapping leaves slivers one grid step wide between joined pieces, and the inset would open each
    # of them into a false painted channel. Growing by that step first closes them.
    grown=unary_union(shapes,grid_size=grid).buffer(grid,join_style=2)
    blocked=unary_union(blockers) if blockers else None;window=box(*limits);paths=[]
    for inset in insets:
        boundary=grown.buffer(-(inset+grid),join_style=1).boundary.intersection(window)
        if blocked is not None:boundary=boundary.difference(blocked)
        paths.extend([list(q) for q in path.coords] for path in lines(boundary))
    return paths

def edge_marks(paths,routes,axis,reach):
    """Edge lines of one tile, each stretch owned by its nearest route; None when one has no route within `reach`."""
    from shapely import points as make_points,line_locate_point,distance
    if not routes:return None
    tree=STRtree([axis(a['id'])[0] for a in routes]);out=[]
    for coords in paths:
        chunks=[];chunk=[];chunk_owner=None
        pairs=list(zip(coords,coords[1:]))
        if not pairs:continue
        midpoints=make_points([((p[0]+q[0])/2,(p[1]+q[1])/2) for p,q in pairs])
        nearest_ids=tree.nearest(midpoints);owners=tree.geometries.take(nearest_ids)
        if reach is not None and distance(owners,midpoints).max()>reach:return None
        stations=line_locate_point(owners,midpoints)
        for (p,q),nearest,station in zip(pairs,nearest_ids,stations):
            a=routes[nearest];index=axis(a['id'])[1]
            tip,along=index.at(station)
            tangent=g.unit(p,q)
            length=index.length
            # The flat end of a free route is left unpainted. Pavement of another route that merely
            # lies beyond that end is not its cap, however the stretch happens to be cut.
            cap=(min(station,length-station)<.5 and not a['joined'][int(station>length/2)]
                 and abs(sum(along[k]*tangent[k] for k in (0,1)))<.15
                 and abs(sum(along[k]*((p[k]+q[k])/2-tip[k]) for k in (0,1)))<.5)
            if cap:
                if len(chunk)>1:chunks.append((chunk_owner,chunk))
                chunk=[];chunk_owner=None
            else:
                own=a['owner']
                if chunk and own!=chunk_owner:
                    if len(chunk)>1:chunks.append((chunk_owner,chunk))
                    chunk=[]
                if not chunk:chunk=[p];chunk_owner=own
                chunk.append(q)
        if len(chunk)>1:chunks.append((chunk_owner,chunk))
        for aid,chunk in chunks:out.append(dict(type='line',oid=aid,points=chunk,stroke='#ffdb64',width=.15,taxi_edge11=True))
    return out

def merged_taxi_edges(scene,surfaces,holds,lighting=False):
    """Edges from the pavement of the whole airport merged at once; the lighting plan follows these."""
    from pavement_geometry import crossings, route_objects
    routes={k:a for k,a in route_objects(scene).items() if a['kind']!='RUNWAY'}
    joined_ends=set()
    for junction in crossings(scene):
        for aid,station in zip(junction['assets'],junction['stations']):
            if aid in routes:
                length=g.length(routes[aid]['points'])
                if min(station,length-station)<.5:joined_ends.add((aid,station>length/2))
    for movement in scene.movements.values():
        if not movement.get('pavement_visible',True):continue
        for end in ('from','to'):
            port=movement[end]
            aid=port['asset']
            if aid in routes:
                length=g.length(routes[aid]['points'])
                station=port['station']
                if min(station,length-station)<.5:joined_ends.add((aid,station>length/2))
    geometries=[polygon(piece['points']) for piece in surfaces['pavement'] if piece['kind'] not in ('RUNWAY','APRON','ROAD')]
    if lighting:
        # Surface drawing omits the lane fill where it lies inside an apron.
        apron=unary_union([polygon(a['points']) for a in scene.assets.values() if a['kind']=='APRON'])
        geometries.extend(LineString(a['points']).buffer(a['props']['width']/2,cap_style=2,join_style=1)
                          .intersection(apron)
                          for a in routes.values() if a['kind']=='APRON_TAXIWAY')
        geometries.extend(polygon(piece['points']).intersection(apron)
                          for piece in surfaces['fillets'] if len(piece['points'])>=3)
    grid=.0001
    union=unary_union(geometries,grid_size=grid)
    # A sliver between joined pavement pieces becomes a false painted island
    # when the marking inset expands it. Keep holes with a core on the union grid.
    cleaned=[]
    for footprint in polygons(union):
        holes=[ring for ring in footprint.interiors
               if not Polygon(ring).buffer(-grid).is_empty]
        cleaned.append(footprint if len(holes)==len(footprint.interiors)
                       else Polygon(footprint.exterior,holes))
    union=unary_union(cleaned,grid_size=grid)
    mask=[polygon(a['points']).buffer(.46,join_style=2) for a in scene.assets.values() if a['kind']=='APRON']
    # Taxi pavement was cut at the runway perimeter. Suppress the inset
    # boundary of that cut on all four sides, including at a runway end.
    if lighting:
        mask=[LineString(a['points']).buffer(a['props']['width']/2+.1,cap_style=2,join_style=1)
              for a in scene.assets.values() if a['kind']=='ROAD']
    insets = (-.10,) if lighting else (.075, .375)
    runway_clearance = max(.1,max(insets) + .075 + .01)
    mask.extend(polygon(g.rectangle(a['points'], a['props']['width'])).buffer(
        runway_clearance, join_style=2) for a in scene.assets.values() if a['kind']=='RUNWAY')
    for runway in surfaces.get('runways',()):
        u=g.unit(*runway['points'])
        for end,sign,q in (('a',-1,runway['points'][0]),('b',1,runway['points'][-1])):
            length=runway['props'].get('stopway_'+end,0)
            if length:
                tip=[q[k]+sign*u[k]*length for k in (0,1)]
                mask.append(polygon(g.rectangle([q,tip],runway['props']['width'])).buffer(
                    runway_clearance,join_style=2))
    for h in holds.values():
        q=h['point'];u=h['tangent'];half=h.get('half',1.05)+.15
        mask.append(polygon(g.rectangle([[q[k]-u[k]*half for k in (0,1)],[q[k]+u[k]*half for k in (0,1)]],h['span']+.2)))
    blocked=unary_union(mask)
    indexes={aid:g.PathIndex(a['points']) for aid,a in routes.items()};ids=list(routes);axes=[LineString(routes[aid]['points']) for aid in ids];tree=STRtree(axes);out=[]
    if not ids:return out
    from shapely import points as make_points, line_locate_point
    for inset in insets:
        boundary=union.buffer(-inset,join_style=1).boundary.difference(blocked)
        for path in lines(boundary):
            coords=ownership_vertices(list(path.coords),routes.values());chunks=[];chunk=[];chunk_owner=None
            pairs=list(zip(coords,coords[1:]))
            if not pairs:continue
            midpoints=make_points([((p[0]+q[0])/2,(p[1]+q[1])/2) for p,q in pairs])
            nearest_ids=tree.nearest(midpoints)
            stations=line_locate_point(tree.geometries.take(nearest_ids),midpoints)
            for (p,q),nearest,station in zip(pairs,nearest_ids,stations):
                aid=ids[nearest]
                _,axis=indexes[aid].at(station)
                tangent=g.unit(p,q)
                length=indexes[aid].length
                cap=(min(station,length-station)<.5 and (aid,station>length/2) not in joined_ends
                     and abs(sum(axis[k]*tangent[k] for k in (0,1)))<.15)
                if cap:
                    if len(chunk)>1:chunks.append((chunk_owner,chunk))
                    chunk=[];chunk_owner=None
                else:
                    own=routes[aid].get('owner',aid)
                    if chunk and own!=chunk_owner:
                        if len(chunk)>1:chunks.append((chunk_owner,chunk))
                        chunk=[]
                    if not chunk:chunk=[p];chunk_owner=own
                    chunk.append(q)
            if len(chunk)>1:chunks.append((chunk_owner,chunk))
            for aid,chunk in chunks:out.append(dict(type='line',oid=aid,points=chunk,stroke='#ffdb64',width=.15,taxi_edge11=True))
    return out

def runway_edges(scene,surfaces,remember=None):
    """White runway edge lines. Each runway reads the pavement that reaches it; `remember` as in taxi_edges."""
    from pavement_geometry import offset
    import numpy as np
    from frame_memo import digest
    aa=[a for a in scene.assets.values() if a['kind']=='RUNWAY'];out=[]
    rows=[s['points'] for s in surfaces['pavement'] if s['kind'] not in ('RUNWAY','ROAD') and len(s['points'])>2]
    corners=np.array([(min(p[0] for p in row),min(p[1] for p in row),max(p[0] for p in row),max(p[1] for p in row)) for row in rows],dtype=float).reshape(-1,4)
    routes=[(route['points'],route['props']['width'],LineString(route['points'])) for route in aircraft_routes(scene).values()]
    shapes={};keys={}
    for a in aa:
        if not a['props'].get('edges_visible',True):continue
        w=.9 if a['props']['width']>=30 else .45
        runway_polygon=polygon(g.rectangle(a['points'],a['props']['width']))
        # An edge line is interrupted by pavement within its own clearance and by nothing farther away.
        zone=runway_polygon.buffer(w/2+.55);(ax,ay),(bx,by)=a['points'];ux,uy=g.unit(*a['points']);reach=a['props']['width']/2+w/2+1
        # Extents of each piece along and across the runway come first; the exact test is kept for what is left.
        along=np.stack([(corners[:,i]-ax)*ux+(corners[:,j]-ay)*uy for i in (0,2) for j in (1,3)]);across=np.stack([(corners[:,j]-ay)*ux-(corners[:,i]-ax)*uy for i in (0,2) for j in (1,3)])
        close=(along.max(axis=0)>=-reach)&(along.min(axis=0)<=g.distance(*a['points'])+reach)&(across.max(axis=0)>=-reach)&(across.min(axis=0)<=reach)
        near=[]
        for index in close.nonzero()[0].tolist():
            if index not in shapes:shapes[index]=polygon(rows[index])
            if shapes[index].intersects(zone):near.append(index)
        # A nearby parallel route is not a runway mouth merely because its
        # nominal width overlaps the runway. Use the actual pavement there.
        touching=[(points,width) for points,width,axis in routes if axis.intersects(runway_polygon)]
        others=[(b['points'],b['props']['width']) for b in aa if b['id']!=a['id']]
        def build():
            mouth=unary_union([*(shapes[index] for index in near),*(LineString(points).buffer(width/2,cap_style=2,join_style=1) for points,width in touching)])
            blocked=unary_union([polygon(g.rectangle(points,width+.05)) for points,width in others]+[mouth.buffer(w/2+.05)])
            found=[]
            for side in (-1,1):
                path=LineString(offset(a['points'],side*(min(30,a['props']['width']/2)-w/2)))
                for line in lines(path.difference(blocked)):
                    found.append(dict(type='line',oid=a['id'],points=[list(q) for q in line.coords],stroke='#ffffff',width=w,runway_edge11=True))
            return found
        for index in near:
            if index not in keys:keys[index]=digest(rows[index])
        out.extend(build() if remember is None else remember(
            ((a['id'],a['points'],a['props']['width'],others,touching),digest(b''.join(keys[index] for index in near))),build))
    return out
