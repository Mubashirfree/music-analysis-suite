// A row of buttons where any number can be switched on (used for genres and moods).
export default function ChipGroup({ label, options, selected, counts, onToggle, onClear }) {
  return (
    <div className="chips" role="group" aria-label={label}>
      {options.map((option) => {
        const on = selected.includes(option.value);
        return (
          <button
            key={option.value}
            type="button"
            className={on ? "chip on" : "chip"}
            aria-pressed={on}
            onClick={() => onToggle(option.value)}
          >
            {option.label}
            <span className="chip-count">{counts[option.value] ?? 0}</span>
          </button>
        );
      })}
      {selected.length > 0 && (
        <button type="button" className="chip clear" onClick={onClear}>
          Clear
        </button>
      )}
    </div>
  );
}