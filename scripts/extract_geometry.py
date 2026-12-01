import json
import os
import sys
import numpy as np

# Add src to sys.path to import shape_generator
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from shape_generator.core import generate_shape

def numpy_to_json(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: numpy_to_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [numpy_to_json(v) for v in obj]
    return obj

def extract_all_shapes():
    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../data/geometry'))
    os.makedirs(output_dir, exist_ok=True)
    
    shapes = [
        "truncated_icosahedron",
        "tetrahedron",
        "cube",
        "octahedron",
        "dodecahedron",
        "icosahedron",
        "parallelepiped",
        "gores"
    ]
    
    for shape in shapes:
        print(f"Generating {shape}...")
        try:
            vertices, faces = generate_shape(shape_type=shape)
            
            data = {
                "vertices": numpy_to_json(vertices),
                "faces": numpy_to_json(faces)
            }
            
            with open(os.path.join(output_dir, f"{shape}.json"), 'w') as f:
                json.dump(data, f, indent=2)
            print(f"Saved {shape}.json")
            
        except Exception as e:
            print(f"Failed to generate {shape}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    extract_all_shapes()
