source ~/.venvs/hailo55/bin/activate; export CUDA_VISIBLE_DEVICES='' TF_CPP_MIN_LOG_LEVEL=3
cd /mnt/c/Users/rayen/Desktop/weight-space-programming-ptq
python hailo/shift.py "$@" 2>&1 | grep -v "^I0000\|^W0000\|WARNING\|^\s*$" > hailo/work/shift_$1.log; tail -5 hailo/work/shift_$1.log
