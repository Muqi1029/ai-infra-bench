# Examples

## 1. Offline Version Comparison Suite (CPU-only, Zero Network)

Start two local mock servers (synthetic delays for demonstrating the workflow—not real inference performance):

```bash
python examples/mock_server.py --port 30000 --profile baseline &
python examples/mock_server.py --port 30001 --profile candidate &
```

Run the same YAML suite against both versions, then stop the servers and compare offline:

```bash
aib run examples/suite.yaml --base-url http://127.0.0.1:30000 --label baseline
aib run examples/suite.yaml --base-url http://127.0.0.1:30001 --label candidate

aib compare baseline candidate
aib compare baseline candidate --format json -o comparison.json
aib compare baseline candidate --format html -o comparison.html
```

Try other mock profiles to inspect regression detection:
- `--profile throughput_up_ttft_down`: higher throughput alongside regressed TTFT
- `--profile accuracy_drop`: per-sample `correct -> wrong` regressions on `sample_gsm8k.jsonl`
- `--profile logits_drift`: identical tokens whose logprob delta exceeds `atol: 0.01` (exit code `1`)
- `--profile error_503`: service failure (exit code `2`)

## 2. SLO Binary Search

Run an SLO search against an OpenAI-compatible endpoint:

```bash
aib slo examples/slo.yaml -o slo-result.yaml
```

Edit `slo.yaml` to set the endpoint, request payload, search range, and SLO
conditions. The search uses the same request implementation as `aib bench`.
