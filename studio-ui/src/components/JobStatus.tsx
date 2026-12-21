import type { JobRecord } from "../types";
import { Badge } from "./ui/badge";

export function JobStatus({ job }: { job: Pick<JobRecord, "status" | "result_passed" | "result_status"> }) {
  if (job.status === "running") return <Badge tone="brand">运行中</Badge>;
  if (job.status === "queued") return <Badge tone="neutral">排队中</Badge>;
  if (job.status === "cancelled") return <Badge tone="neutral">已取消</Badge>;
  if (job.status === "failed") return <Badge tone="danger">执行失败</Badge>;
  if (job.status === "succeeded") {
    if (job.result_passed === false) return <Badge tone="danger">执行完成，校验未通过</Badge>;
    if (job.result_status === "partial") return <Badge tone="warning">部分完成</Badge>;
    if (job.result_passed === true) return <Badge tone="success">通过</Badge>;
    return <Badge tone="success">已完成</Badge>;
  }
  return <Badge tone="neutral">{job.status}</Badge>;
}
