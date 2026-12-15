# Vision bench (W = work dir with build4 text export, q4v encoder export, vllm032 venv): restart usmith-serve (max running 8, decode_8 + mixed_8), coherence, vllm bench 0.32 random-mm.
W=${W:?set W to the work dir}; S=$W/serve; O=$W/serve_logs; E=$W/build4v; L=$O/run3.log; : > $L; p() { echo "$* $(date +%T)" >> $L; }
PORT=62300; OWN=qwen4-serve; R=$W/vbench_v; mkdir -p $R
. $W/env.sh; . $W/venv/bin/activate; cd $S; export PYTHONPATH=$S
M="python -m usmith.cli"
pgrep -f "[m]emguard watch $E" > /dev/null || { setsid nohup $M memguard watch $E $W/build4/export $O --high-gib 80 > $O/memguard.log 2>&1 < /dev/null & }
until [ -f $E/neff/step_mixed_8.neff ] && [ -f $E/neff/step_decode_8.neff ] && grep -q RUN2_DONE $O/run2.log; do sleep 20; done
p "bench NEFFs ready"
curl -s http://127.0.0.1:$PORT/stats > $O/stats_demo.json
pkill -f '[u]smith-serve --executor nrt'; for i in $(seq 60); do pgrep -f '[u]smith-serve --executor nrt' > /dev/null || break; sleep 2; done
p "demo server stopped"
python $S/campaigns/qwen4-35b-a3b-vision/bench/serve_export.py $W/build4/export $W/q4v/export $E decode:1,decode:8,prefill:1024,mixed:8 >> $L 2>&1 || { p "RUN3 FAIL manifest"; exit 1; }
$M lease check --owner $OWN --cores 0-7 >> $L 2>&1 || { p "RUN3 FAIL lease"; exit 1; }
exec 9>$W/device.lock; flock 9; p "lock held"
NEURON_RT_VISIBLE_CORES=0-7 NEURON_RT_ROOT_COMM_ID=127.0.0.1:62301 NEURON_LOGICAL_NC_CONFIG=1 setsid nohup $S/rust/usmith-serve/target/release/usmith-serve --executor nrt --manifest $E/manifest.json --max-running 8 --host 127.0.0.1 --port $PORT --served-name qwen4 > $O/serve8.log 2>&1 < /dev/null &
for i in $(seq 1 300); do curl -sf -m 3 http://127.0.0.1:$PORT/health > /dev/null && break; grep -q -i -E "^error|panicked" $O/serve8.log && break; sleep 5; done
curl -sf -m 3 http://127.0.0.1:$PORT/health > /dev/null || { p "SERVE FAIL $(tail -c 600 $O/serve8.log)"; exit 1; }; p "serve up (max running 8)"
python $S/campaigns/qwen4-35b-a3b-vision/bench/coh.py $PORT $O/coh8.json >> $L 2>&1; p "coherence rc=$?"
curl -s http://127.0.0.1:$PORT/stats > $O/stats_coh.json
. $W/vllm032/bin/activate
for c in 1 4 8; do T=usmith4v_c$c
  vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:$PORT \
    --model Qwen/Qwen4-35B-A3B --tokenizer $W/build4/export/tokenizer --dataset-name random-mm \
    --random-input-len 128 --random-output-len 256 --random-range-ratio 0 \
    --random-mm-base-items-per-request 1 --random-mm-num-mm-items-range-ratio 0 \
    --random-mm-limit-mm-per-prompt '{"image": 1, "video": 0}' --random-mm-bucket-config '{(448, 448, 1): 1.0}' \
    --ignore-eos --num-prompts $((c * 8)) --max-concurrency $c \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90 \
    --save-result --result-dir $R --result-filename $T.json > $R/$T.log 2>&1
  p "bench $T rc=$?"; done; deactivate
curl -s http://127.0.0.1:$PORT/stats > $O/stats_bench.json
p "failed steps $(grep -c -i 'step failed' $O/serve8.log)"
R=$R python3 - >> $L <<'PY'
import json, os
for c in (1, 4, 8):
    try: d = json.load(open(f"{os.environ['R']}/usmith4v_c{c}.json"))
    except Exception as e: print(c, "missing", e); continue
    print(f"c={c} tokens {d['total_output_tokens']} expect {d['completed']*256} completed {d['completed']} failed {d['failed']} input {d['total_input_tokens']}",
          *[f"{k}={d[k]:.1f}" for k in ("p90_ttft_ms", "p90_tpot_ms", "p90_itl_ms", "p90_e2el_ms", "median_ttft_ms", "median_tpot_ms", "output_throughput")])
PY
p RUN3_DONE
