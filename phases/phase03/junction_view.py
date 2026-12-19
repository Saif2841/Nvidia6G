"""Compile the first test snapshot into a portable, offline HTML map."""
import base64
import json
import numpy as np
from phases.paths import PHASE03
from phases.phase03.junction import CACHE, TX, xml
from phases.phase03.junction_render import project


def snapshot():
    with np.load(CACHE, allow_pickle=False) as data:
        if str(data['geometry']) != xml():
            raise ValueError('Geometry has changed. Rebuild the junction cache and render.')
        vertices = json.loads(str(data['strongest_vertices']))
        users = []
        for i, pos in enumerate(data['test_xyz'][0]):
            p = project(pos)
            users.append(dict(x=p[0],y=p[1],los=bool(data['test_los'][0,0,i]),
                              count=int(data['test_paths'][0,0,i]),
                              sinr=float(data['test'][0,0,i]),
                              path=[project(TX),*map(project,vertices[i]),p]))
    return {'tx':project(TX),'users':users}


def build():
    html = (PHASE03 / 'web/junction_template.html').read_text(encoding='utf-8-sig')
    image = base64.b64encode((PHASE03 / 'web/junction_city.png').read_bytes()).decode('ascii')
    html = html.replace('__SCENE__', json.dumps(snapshot())).replace('__CITY__',image)
    (PHASE03 / 'demo/junction.html').write_text(html,encoding='utf-8')


if __name__ == '__main__':
    build()
