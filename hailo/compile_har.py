"""Compile an (edited) quantized HAR to a HEF for the Hailo-10H. No device here: this checks that the edited network
is accepted by the compiler, not how it runs on the chip.   WSL: python hailo/compile_har.py <har> <out.hef>"""
import sys
from hailo_sdk_client import ClientRunner
r = ClientRunner(har=sys.argv[1], hw_arch="hailo10h")
hef = r.compile()
open(sys.argv[2], "wb").write(hef)
print("HEF bytes", len(hef))
