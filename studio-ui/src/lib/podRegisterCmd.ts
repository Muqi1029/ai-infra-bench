export interface MonitorCommandOptions {
  studioUrl: string;
  cluster?: string;
  revision?: string;
  model?: string;
  engine: "SGLang" | "vLLM" | "TensorRT-LLM" | string;
  port?: string | number;
  extraCmd?: string;
}

export function getDefaultEngineLaunchCommand(
  engine: string,
  model?: string,
  port?: string | number
): string {
  const cleanModel = (model || "").trim() || "/path/to/model";
  const normalized = engine.trim().toLowerCase();
  if (normalized.includes("vllm")) {
    const cleanPort = String(port ?? "").trim() || "8000";
    return `vllm serve ${cleanModel} --host 0.0.0.0 --port ${cleanPort} --tensor-parallel-size 8`;
  }
  if (normalized.includes("trt") || normalized.includes("tensorrt")) {
    const cleanPort = String(port ?? "").trim() || "8000";
    return `trtllm-serve ${cleanModel} --host 0.0.0.0 --port ${cleanPort} --tp_size 8`;
  }
  const cleanPort = String(port ?? "").trim() || "30000";
  return `python3 -m sglang.launch_server --model-path ${cleanModel} --host 0.0.0.0 --port ${cleanPort} --enable-metrics`;
}

/**
 * Generates the real `aib monitor --server <url> --labels ... -- <engine launch cmd>` CLI command
 * supported by `ai_infra_bench/monitor/cli.py`.
 */
export function buildMonitorCommand(opts: MonitorCommandOptions): string {
  const cleanServer = opts.studioUrl.trim().replace(/\/+$/, "") || "http://<studio-host>:9091";
  const labels: string[] = [];
  if (opts.cluster?.trim()) labels.push(`cluster=${opts.cluster.trim()}`);
  if (opts.revision?.trim()) labels.push(`revision=${opts.revision.trim()}`);
  if (labels.length === 0) labels.push("cluster=gpu");

  const engineCmd =
    opts.extraCmd?.trim() || getDefaultEngineLaunchCommand(opts.engine, opts.model, opts.port);

  return `aib monitor --server ${cleanServer} --labels ${labels.join(",")} -- ${engineCmd}`;
}

export function buildRegisterCurlCommand(opts: {
  studioUrl: string;
  targetUrl?: string;
  cluster?: string;
  revision?: string;
}): string {
  const cleanServer = opts.studioUrl.trim().replace(/\/+$/, "") || "http://<studio-host>:9091";
  const payload = {
    url: opts.targetUrl?.trim() || "http://10.0.0.1:30000",
    labels: [opts.cluster?.trim() ? `cluster=${opts.cluster.trim()}` : "cluster=gpu"],
    ...(opts.revision?.trim() ? { revision: opts.revision.trim() } : {}),
  };
  return `curl -sS -X POST ${cleanServer}/api/register \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(payload)}'`;
}
