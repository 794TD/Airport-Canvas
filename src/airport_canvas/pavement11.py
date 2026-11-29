"""Terminal-plane clipping for ALL shoulder contributions, including fillets."""
import scene_geometry as g
from pavement_geometry import halfplane

def trim_shoulders(scene,surfaces):
    from marks11 import legacy_reverse_routes
    from pavement_geometry import corridor_parts,exclude_runways,shoulder_width
    from geometry11 import polygon,polygons,unary_union
    runways=surfaces['runways'];aprons=unary_union([polygon(a['points']) for a in scene.assets.values() if a['kind']=='APRON'])
    for branch in legacy_reverse_routes(scene).values():
        aid=branch['owner'];p=branch['props'];path=branch['points']
        if p.get('rapid_geometry39',{}).get('reverse_surface_radius'):
            from rapid_editor39 import source
            from smart_routes import reverse_surface
            state=source(scene,aid)
            if state:path=reverse_surface(scene,state[0],branch)['points']
        target=scene.assets[branch['target']]['points']
        receiver,_=g.at(target,branch['target_from'])
        trunk=branch['source_path']
        if g.distance(trunk[0],receiver)<g.distance(trunk[-1],receiver):
            trunk=list(reversed(trunk))
        _,split,_=g.project(trunk,path[0])
        source=g.subpath(trunk,split,g.length(trunk))
        _,main_end,_=g.project(target,source[-1])
        _,reverse_end,_=g.project(target,path[-1])
        lo,hi=sorted((main_end,reverse_end));across=g.subpath(target,lo,hi)
        if main_end>reverse_end:across.reverse()
        pieces=corridor_parts(path,p['width'])
        fork=source+across[1:]+list(reversed(path))[1:]
        from shapely import Polygon
        if len(fork)>2:
            shape=Polygon(fork)
            if shape.is_valid and shape.area>.01:pieces.append(fork)
        for poly in pieces:
            for piece in exclude_runways(poly,runways):
                for shape in polygons(polygon(piece).difference(aprons)):
                    surfaces['pavement'].append(dict(oid=aid+':reverse11',kind='TAXIWAY',points=[list(q) for q in shape.exterior.coords][:-1]))
        shoulder=shoulder_width(scene.assets[aid]['kind'],p)
        if shoulder:
            for outline in corridor_parts(path,p['width']+2*shoulder):
                for piece in exclude_runways(outline,runways):
                    surfaces['shoulders'].append(dict(oid=aid+':reverse11',kind='TAXIWAY',points=piece))
    constraints=[]
    for m in scene.movements.values():
        for side,other in [('from','to'),('to','from')]:
            port=m[side];r=scene.assets[port['asset']]
            if r['kind']!='RUNWAY':continue
            total=g.length(r['points']);station=port['station'];near=max(60,r['props']['width'])
            if min(station,total-station)>near:continue
            start=station<total/2;q=r['points'][0 if start else -1];u=g.unit(r['points'][0],r['points'][-1]);v=[-u[1],u[0]]
            edge=[q[k]+v[k]*(-1 if start else 1) for k in (0,1)]
            constraints.append((m[other]['asset'],m['id'],q,edge))
    from pavement_geometry import crossings,route_objects
    routes=route_objects(scene)
    banks={}
    junction_widths={}
    for junction in crossings(scene):
        pair=[routes[key] for key in junction['assets']]
        junction_widths[junction['id']]=max(
(shoulder_width(route['kind'],route['props']) for route in pair
             if route['kind']!='RUNWAY'), default=0.)
        for runway,connector in (pair,pair[::-1]):
            if runway['kind']!='RUNWAY' or connector['kind']=='RUNWAY':continue
            start,end=runway['points']
            ux,uy=g.unit(start,end)
            offsets=[ux*(y-start[1])-uy*(x-start[0]) for x,y in connector['points']]
            half=runway['props']['width']/2
            if max(offsets)>half and min(offsets)>=-half:
                plane=(start,end)
            elif min(offsets)<-half and max(offsets)<=half:
                plane=(end,start)
            else:continue
            for owner in (junction['id'],connector['id']):
                banks.setdefault(owner,[]).append(plane)
    # The pieces of one owner are trimmed together, from the pavement within the shoulder
    # width of them and the aprons over them; nothing farther away can change the result.
    import numpy as np
    from frame_memo import recall,digest
    def extents(rows):
        return np.array([(min(p[0] for p in row),min(p[1] for p in row),max(p[0] for p in row),max(p[1] for p in row)) if row else (np.inf,np.inf,-np.inf,-np.inf)
                         for row in rows],dtype=float).reshape(-1,4)
    def meeting(limits,x0,y0,x1,y1):
        return ((limits[:,0]<=x1)&(limits[:,2]>=x0)&(limits[:,1]<=y1)&(limits[:,3]>=y0)).nonzero()[0].tolist()
    ground=[piece['points'] for piece in surfaces['pavement']];ground_limits=extents(ground)
    covers=[a['points'] for a in scene.assets.values() if a['kind']=='APRON'];cover_limits=extents(covers)
    keyed=getattr(scene,'_frame_memo',None) is not None;ground_keys={};cover_keys={};ground_shapes={};cover_shapes={}
    from shapely import box
    def cut(store,rows,index,window):
        """One outline as a shape; a large one is first cut down to the window that is looked at."""
        if index not in store:store[index]=polygon(rows[index])
        return store[index] if len(rows[index])<=40 else store[index].intersection(box(*window))
    def key_of(store,rows,indices):
        for index in indices:
            if index not in store:store[index]=digest(rows[index])
        return digest(b''.join(store[index] for index in indices))
    groups={}
    for index,piece in enumerate(surfaces['shoulders']):groups.setdefault(piece['oid'],[]).append(index)
    trimmed={}
    for oid,members in groups.items():
        pieces=[(surfaces['shoulders'][index]['kind'],surfaces['shoulders'][index]['points']) for index in members]
        planes=[];owner=oid
        while owner:
            planes.extend(banks.get(owner,()))
            owner=owner.rpartition(':')[0]
        planes.extend((q,edge) for aid,mid,q,edge in constraints if aid in oid or oid.startswith(mid))
        limit=junction_widths.get(oid.removesuffix(':core'))
        near=[];under=[];reach=(limit or 0)+1
        if any(kind not in ('RUNWAY','APRON') for kind,_ in pieces):
            xs=[p[0] for _,points in pieces for p in points];ys=[p[1] for _,points in pieces for p in points]
            if xs:
                window=(min(xs)-reach,min(ys)-reach,max(xs)+reach,max(ys)+reach)
                under=meeting(cover_limits,min(xs),min(ys),max(xs),max(ys))
                if limit is not None and limit>0 and any(kind=='FILLET' for kind,_ in pieces):near=meeting(ground_limits,*window)
        def build():
            return trim_group(pieces,planes,limit,[cut(ground_shapes,ground,index,window) for index in near],[cut(cover_shapes,covers,index,window) for index in under])
        found=recall(scene,'shoulder_trim',build,kinds=None,inputs=(pieces,planes,limit,key_of(ground_keys,ground,near),key_of(cover_keys,covers,under))) if keyed else build()
        for index,rows in zip(members,found):trimmed[index]=rows
    surfaces['shoulders']=[dict(piece,points=points) for index,piece in enumerate(surfaces['shoulders']) for points in trimmed[index]]
    return surfaces

def trim_group(pieces,planes,limit,ground,covers):
    """Shoulder pieces of one owner cut to their banks, to the shoulder band beside the given pavement shapes, and off the given apron shapes."""
    from geometry11 import polygon,polygons,unary_union
    from shapely.ops import triangulate
    aprons=(covers[0] if len(covers)==1 else unary_union(covers)) if covers else None
    envelope=None;result=[]
    for kind,points in pieces:
        found=[];result.append(found)
        if kind!='RUNWAY':
            for start,end in planes:
                points=halfplane(points,start,end)
                if not points:break
        if not points:continue
        if kind in ('RUNWAY','APRON'):
            found.append(points)
            continue
        footprint=polygon(points)
        if kind=='FILLET' and limit is not None:
            if limit<=0:continue
            # Independent outer fillets can overshoot at acute or clipped joins.
            # Keep only the configured shoulder band next to the bearing surface.
            if envelope is None:envelope=unary_union(ground).buffer(limit)
            if not envelope.covers(footprint):footprint=footprint.intersection(envelope)
        if aprons is not None and not aprons.is_empty and footprint.intersects(aprons):
            footprint=footprint.difference(aprons)
        for shape in polygons(footprint):
            parts=[shape] if not shape.interiors else [
                part for triangle in triangulate(shape) for part in polygons(triangle.intersection(shape))]
            found.extend([list(q) for q in part.exterior.coords][:-1] for part in parts)
    return result
