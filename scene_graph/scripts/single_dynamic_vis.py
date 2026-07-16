from pathlib import Path
import sys

# Paths supplied in the conversation.
video_path = Path("C:\\SCIoI\\ExtractUVOAnnotation\\dataset\\uvoVideos_backup\\dynamicSceneConfirmed\\-0CNBzthkZ4.mp4")
graph_path = Path("C:\\SCIoI\\Labrotation_SceneGraph\\dynamic_scene_graph\\-0CNBzthkZ4_dynamic_graph.json")
module_root = Path("C:\\SCIoI\\Labrotation_SceneGraph\\dynamic_scene_graph\\conceptgraph_dynamic_overlay")
output_path = Path("C:\\SCIoI\\Labrotation_SceneGraph\\dynamic_scene_graph\\object_overlay\\-0CNBzthkZ4_object_overlay.mp4")

if not video_path.is_file():
    raise FileNotFoundError(f"Missing video: {video_path}")
if not graph_path.is_file():
    raise FileNotFoundError(f"Missing graph JSON: {graph_path}")

sys.path.insert(0, str(module_root))

from scene_graph.modules.visualization.dynamic_graph_video_visualizer import (
    DynamicGraphVideoVisualizer,
    ObjectOverlayRenderer,
    OverlayStyle,
    VideoVisualizationOptions,
)

renderer = ObjectOverlayRenderer(
    OverlayStyle(
        label_mode="label",
        show_confidence=False,
        box_thickness=1,
        font_scale=0.46,
    )
)

# Clean visualization: show scene objects, people, tools and accessories;
# omit large background regions and nested body-part boxes.
options = VideoVisualizationOptions(
    interpolation="interpolate",
    exclude_categories=frozenset()
    #exclude_categories=frozenset({"background", "body_part"})
)

visualizer = DynamicGraphVideoVisualizer.from_json(
    graph_path,
    renderer=renderer,
    options=options,
)

result = visualizer.render(video_path, output_path)

print(f"Created: {result}")
print(f"Size: {result.stat().st_size / (1024 * 1024):.2f} MB")
