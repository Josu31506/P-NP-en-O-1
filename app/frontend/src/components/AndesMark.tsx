type AndesMarkProps = { className?: string };

export function AndesMark({ className }: AndesMarkProps) {
  return (
    <svg
      className={className}
      viewBox="0 0 48 38"
      fill="none"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M2.5 33.5 16.7 7l8.1 13.7L30.3 11l15.2 22.5H2.5Z"
        stroke="currentColor"
        strokeWidth="2.4"
        strokeLinejoin="round"
      />
      <path
        d="m11.2 33.5 6.1-11.3 6.7 11.3m3.9-11.1 2.5-4.3 7.9 15.4"
        stroke="currentColor"
        strokeWidth="2.1"
        strokeLinejoin="round"
      />
    </svg>
  );
}
