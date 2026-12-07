source ~/.venvs/hailo55/bin/activate; export CUDA_VISIBLE_DEVICES='' TF_CPP_MIN_LOG_LEVEL=3
cd /mnt/c/Users/rayen/Desktop/weight-space-programming-ptq
R=runs/p2hailo_opus-5-5_high
python hailo/eval_har.py $R > $R/eval.log 2>&1 || tail -20 $R/eval.log
python hailo/compile_har.py $R/edited.har $R/edited.hef > $R/compile.log 2>&1; tail -1 $R/compile.log
