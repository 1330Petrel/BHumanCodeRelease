"""Apply B-Human's tracked football and grass assets to a generated MuJoCo scene."""

import hashlib
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def apply_bhuman_soccer_appearance(tree, mesh_path, ball_texture, grass_texture):
    mesh_path = Path(mesh_path).resolve()
    ball_texture = Path(ball_texture).resolve()
    grass_texture = Path(grass_texture).resolve()
    for path in (mesh_path, ball_texture, grass_texture):
        if not path.is_file():
            raise FileNotFoundError(path)

    root = tree.getroot()
    asset = root.find("asset")
    ET = __import__("xml.etree.ElementTree", fromlist=["ElementTree"])
    ET.SubElement(asset, "mesh", name="evaluation_soccer_mesh", file=str(mesh_path))

    def texture_content_type(path):
        # MuJoCo accepts png/jpg/bmp/tga; let it infer the decoder from the
        # file extension when possible (leave the attribute out for jpg).
        suffix = Path(path).suffix.lower()
        if suffix == ".png":
            return "image/png"
        return None

    def add_texture(name, path):
        kwargs = {"name": name, "type": "2d", "file": str(path)}
        ctype = texture_content_type(path)
        if ctype:
            kwargs["content_type"] = ctype
        ET.SubElement(asset, "texture", **kwargs)

    add_texture("evaluation_soccer_texture", ball_texture)
    # texuniform defaults to false: MuJoCo then uses the OBJ vertex texture
    # coordinates (vt) converted from SimRobot's RSI3. texuniform="true" would
    # replace them with a uniform bounding-box mapping, which rendered the
    # trionda pattern as a flat gray sphere.
    ET.SubElement(asset, "material", name="evaluation_soccer", texture="evaluation_soccer_texture",
                  specular="0.15", shininess="0.15")
    add_texture("evaluation_grass_texture", grass_texture)
    ET.SubElement(asset, "material", name="evaluation_grass", texture="evaluation_grass_texture",
                  texrepeat="18 18", texuniform="true", reflectance="0")

    ball = root.find("worldbody").find("body[@name='ball']")
    for geom in ball.findall("geom"):
        geom.set("rgba", "1 1 1 0")
    ET.SubElement(ball, "geom", name="evaluation_soccer_visual", type="mesh",
                  mesh="evaluation_soccer_mesh", material="evaluation_soccer",
                  contype="0", conaffinity="0", density="0", group="2")
    for geom in root.find("worldbody").findall("geom"):
        if geom.attrib.get("type") == "plane":
            geom.set("material", "evaluation_grass")
            geom.attrib.pop("rgba", None)
    # The single-scene generator's default directional light (diffuse 0.6,
    # no ambient) renders the grass darker than the game-scene reference
    # recordings. Brighten it and add a little ambient so the field reads as
    # the same green-pitch look as docs/vision-recordings/mujoco-fixed-60s.mp4.
    for light in root.iter("light"):
        light.set("diffuse", ".9 .9 .9")
        light.set("ambient", ".22 .22 .22")
    return {
        "variant": "bhuman_trionda_green_grass",
        "mesh_source": str(mesh_path),
        "ball_texture_source": str(ball_texture),
        "grass_texture_source": str(grass_texture),
        "asset_sha256": {
            str(mesh_path): digest(mesh_path),
            str(ball_texture): digest(ball_texture),
            str(grass_texture): digest(grass_texture),
        },
        "lighting": {"diffuse": "0.9 0.9 0.9", "ambient": "0.22 0.22 0.22"},
        "green_floor_rgba": None,
    }
