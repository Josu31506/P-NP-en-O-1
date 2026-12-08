export function Landscape() {
  return (
    <svg
      className="landscape"
      viewBox="0 0 1400 850"
      preserveAspectRatio="xMidYMid slice"
      role="img"
      aria-label="Ilustración original de un paisaje andino con cumbres y una puya estilizada"
    >
      <defs>
        <linearGradient id="sky" x2="0" y2="1">
          <stop stopColor="#8aa7a0" />
          <stop offset="1" stopColor="#dae0cc" />
        </linearGradient>
        <linearGradient id="mount" x2=".8" y2="1">
          <stop stopColor="#9dafa5" />
          <stop offset="1" stopColor="#3d6056" />
        </linearGradient>
        <linearGradient id="shade">
          <stop stopColor="#122f2c" />
          <stop offset="1" stopColor="#122f2c" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path fill="url(#sky)" d="M0 0h1400v850H0z" />
      <circle cx="1110" cy="150" r="65" fill="#e8ead3" opacity=".7" />
      <path
        d="M0 550 180 300 285 402 457 180 570 320 680 140 750 245 840 103 990 285 1080 205 1240 380 1400 220V850H0Z"
        fill="url(#mount)"
      />
      <path
        d="m457 180-110 165 87-42 23 26 32-39 81 30zm223-40-89 140 67-37 22 21 24-43 46 24zm160-37-108 171 78-51 30 17 32-48 118 93zm240 102-55 91 56-21 51 30z"
        fill="#e9eee5"
      />
      <path
        d="m840 103 55 255 95-73-118-93zm-160 37 20 257 50-152-46-24zm-223 40 25 270 88-130-81-30z"
        fill="#74958e"
        opacity=".8"
      />
      <path
        d="M0 575 230 410 490 585 730 395 1010 550 1210 405 1400 510V850H0Z"
        fill="#41665b"
      />
      <path
        d="M0 680 280 565 550 660 800 530 1020 682 1230 560 1400 690V850H0Z"
        fill="#274d42"
      />
      <path d="M0 790Q300 630 650 780T1400 700V850H0Z" fill="#183e34" />
      <g stroke="#b6bf8f" fill="none" strokeWidth="3" opacity=".85">
        <path d="M1120 780V375" strokeWidth="8" />
        {Array.from({ length: 24 }, (_, i) => (
          <path
            key={i}
            d={"M1120 " + (400 + i * 9) + "l" + (i % 2 ? 23 : -23) + " -13"}
          />
        ))}
        {Array.from({ length: 15 }, (_, i) => (
          <path
            key={i}
            d={
              "M1120 790Q" +
              (1020 + i * 14) +
              " 670 " +
              (1015 + i * 15) +
              " " +
              (715 + Math.abs(7 - i) * 8)
            }
          />
        ))}
      </g>
      <path fill="url(#shade)" d="M0 0h1400v850H0z" />
    </svg>
  );
}
