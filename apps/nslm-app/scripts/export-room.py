import os
import sys

import bpy


def stats(path: str) -> None:
    import json
    import struct
    with open(path, "rb") as f:
        data = f.read()
    n = struct.unpack_from("<I", data, 12)[0]
    gl = json.loads(data[20:20 + n])
    acc = gl.get("accessors", [])
    tri = 0
    for m in gl.get("meshes", []):
        for p in m["primitives"]:
            if "indices" in p:
                tri += acc[p["indices"]]["count"] // 3
            else:
                tri += acc[p["attributes"]["POSITION"]]["count"] // 3
    imgs = gl.get("images", [])
    views = gl.get("bufferViews", [])
    img_bytes = sum(views[i["bufferView"]]["byteLength"] for i in imgs if "bufferView" in i)
    print(f"三角形 {tri:,}／網格 {len(gl.get('meshes', []))}／節點 {len(gl.get('nodes', []))}／材質 {len(gl.get('materials', []))}"
          f"／貼圖 {len(imgs)} 張 {img_bytes / 1e6:.1f} MB／整個檔 {len(data) / 1e6:.1f} MB")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = argv[0] if argv else os.path.join(os.path.dirname(bpy.data.filepath) or ".", "export", "ns-room.glb")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    keys = {}
    for o in bpy.data.objects:
        if o.type == "MESH" and o.data.shape_keys:
            for k in o.data.shape_keys.key_blocks[1:]:
                keys[(o.name, k.name)] = k.value
                k.value = 0.0
    try:
        bpy.ops.export_scene.gltf(filepath=os.path.abspath(out), export_format="GLB", use_visible=True, export_apply=True,
                                  export_morph=True, export_morph_normal=True, export_yup=True, export_extras=False,
                                  export_cameras=False, export_lights=False, export_image_format="AUTO",
                                  export_texcoords=True, export_normals=True)
    finally:
        for (name, key), v in keys.items():
            bpy.data.objects[name].data.shape_keys.key_blocks[key].value = v
    print(f"已匯出 {out}（{os.path.getsize(out) / 1e6:.1f} MB）")
    stats(out)


main()
