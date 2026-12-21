/** Keep the port or worker suffix visible when a cluster has a long common prefix. */
export function ServiceName({ value }: { value: string }) {
  if (value.length <= 16) return value;
  return (
    <span className="flex min-w-0 whitespace-nowrap">
      <span className="truncate">{value.slice(0, -8)}</span>
      <span className="max-w-[70%] shrink-0 truncate">{value.slice(-8)}</span>
    </span>
  );
}
