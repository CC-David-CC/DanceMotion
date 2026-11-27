"""Add square fiducials to the Blender scene in the coordinates of the surveyed layout."""
import json
import bpy

def add_boards(directory):
    for marker,item in json.loads((directory/'layout.json').read_text()).items():
        x,y,z=item['corners'][0]
        for light in (0,1):
            vertices=[]
            faces=[]
            for row in range(-1,7):
                for col in range(-1,7):
                    color=item['pattern'][row][col] if 0<=row<6 and 0<=col<6 else 1
                    if color!=light:
                        continue
                    idx=len(vertices)
                    vertices.extend([(x,y-.09*(col+c),z-.09*(row+r)) for c,r in ((0,0),(0,1),(1,1),(1,0))])
                    faces.append(tuple(range(idx,idx+4)))
            mesh=bpy.data.meshes.new('tiles')
            mesh.from_pydata(vertices,[],faces)
            obj=bpy.data.objects.new('marker-'+marker,mesh)
            bpy.context.collection.objects.link(obj)
            obj.color=(light,light,light,1)
