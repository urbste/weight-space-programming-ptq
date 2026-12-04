"""Parse the ONNX SmallCNN with the Hailo DFC (run in WSL, hailo55 venv). -> hailo/work/smallcnn_<arch>_parsed.har"""
import sys
from hailo_sdk_client import ClientRunner
W = "/mnt/c/Users/rayen/Desktop/weight-space-programming-ptq/hailo/work"
arch = sys.argv[1] if len(sys.argv) > 1 else "hailo10h"
r = ClientRunner(hw_arch=arch)
r.translate_onnx_model(f"{W}/smallcnn.onnx", "smallcnn", start_node_names=["input"], end_node_names=["logits"],
                       net_input_shapes={"input": [1, 3, 32, 32]})
r.save_har(f"{W}/smallcnn_{arch}_parsed.har")
hn = r.get_hn_dict()
for k, v in hn["layers"].items():
    print(k, v["type"], v.get("input_shapes"), v.get("output_shapes"))
