interface ViewToggleProps<T extends string> {
  label: string;
  value: T;
  onChange: (value: T) => void;
  options: Array<{ id: T; label: string; count?: string | number; title?: string }>;
}

export function ViewToggle<T extends string>({ label, value, onChange, options }: ViewToggleProps<T>) {
  return (
    <div className="view-toggle" role="group" aria-label={label}>
      {options.map((option) => (
        <button key={option.id} type="button" aria-pressed={value === option.id} title={option.title}
          onClick={() => onChange(option.id)}>
          {option.label}{option.count != null && <span>{option.count}</span>}
        </button>
      ))}
    </div>
  );
}
