source ~/.venvs/hailo55/bin/activate
export CUDA_VISIBLE_DEVICES='' TF_CPP_MIN_LOG_LEVEL=3
cd /mnt/c/Users/rayen/Desktop/weight-space-programming-ptq
python hailo/eval_har.py hailo/work/selftest > hailo/work/selftest/eval.log 2>&1
grep '"test"' hailo/work/selftest/eval.log
python hailo/compile_har.py hailo/work/selftest/edited.har hailo/work/selftest/edited.hef > hailo/work/selftest/compile.log 2>&1
tail -3 hailo/work/selftest/compile.log
