source ~/.venvs/hailo55/bin/activate
export CUDA_VISIBLE_DEVICES='' TF_CPP_MIN_LOG_LEVEL=3
cd /mnt/c/Users/rayen/Desktop/weight-space-programming-ptq
for o in 1 2 3; do python hailo/quantize.py w4_o$o hailo/scripts/w4_o$o.alls > hailo/work/w4_o$o.log 2>&1; grep RESULT hailo/work/w4_o$o.log; done
