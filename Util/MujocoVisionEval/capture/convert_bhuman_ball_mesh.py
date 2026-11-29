"""Convert B-Human's SimRobot ball appearance into a MuJoCo-readable OBJ."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET


def rows(element, width):
    values = []
    for line in (element.text or "").splitlines():
        fields = line.split()
        if fields:
            if len(fields) != width:
                raise ValueError(f"Expected {width} fields, got {len(fields)}: {line}")
            values.append(fields)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scale", type=float, default=0.1 / 0.11)
    args = parser.parse_args()

    appearance = ET.parse(args.source).getroot().find(".//ComplexAppearance")
    vertices = rows(appearance.find("Vertices"), 3)
    normals = rows(appearance.find("Normals"), 3)
    texcoords = rows(appearance.find("TexCoords"), 2)
    triangles = rows(appearance.find("Triangles"), 6)
    if not (len(vertices) == len(normals) == len(texcoords)):
        raise ValueError("B-Human vertex, normal and texture-coordinate counts differ")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="ascii", newline="\n") as stream:
        stream.write("# Converted from B-Human BallFifa5.rsi3\n")
        stream.write(f"# uniform scale {args.scale:.12g}\n")
        for x, y, z in vertices:
            stream.write(f"v {float(x) * args.scale:.9g} {float(y) * args.scale:.9g} {float(z) * args.scale:.9g}\n")
        # SimRobot stores texture V downward as a negative value. OBJ/MuJoCo
        # expects the conventional upward-positive V coordinate.
        for u, v in texcoords:
            stream.write(f"vt {u} {-float(v):.12g}\n")
        for x, y, z in normals:
            stream.write(f"vn {x} {y} {z}\n")
        for v0, t0, v1, t1, v2, t2 in triangles:
            corners = []
            for vertex, texture in ((v0, t0), (v1, t1), (v2, t2)):
                vertex_index = int(vertex) + 1
                texture_index = int(texture) + 1
                corners.append(f"{vertex_index}/{texture_index}/{vertex_index}")
            stream.write("f " + " ".join(corners) + "\n")
    print({"vertices": len(vertices), "triangles": len(triangles), "output": str(args.output)})


if __name__ == "__main__":
    main()
