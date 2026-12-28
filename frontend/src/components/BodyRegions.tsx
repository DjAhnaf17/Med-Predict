export const regions = [
  {
    name: "Head & neck",
    filter:
      /head|eye|nose|nasal|loss of smell|throat|neck|speech|vision|dizz|vertigo|sinus|ear |mouth|sneeze/,
    x: 50,
    y: 11,
  },
  {
    name: "Chest",
    filter: /chest|breath|cough|heart|phlegm|sputum|palpitation|congestion/,
    x: 50,
    y: 30,
  },
  {
    name: "Abdomen",
    filter:
      /stomach|abdom|bowel|urine|bladder|stool|diarr|nausea|vomit|constipat|digest|acid|appetite/,
    x: 50,
    y: 48,
  },
  {
    name: "Arms & legs",
    filter:
      /arm|leg|hand|joint|nail|finger|knee|hip|limb|foot|ankle|walk|vein|muscle/,
    x: 61,
    y: 75,
  },
  {
    name: "Skin",
    filter: /rash|itch|skin|spot|pimple|patch|blister|peel|scar|eruption/,
    x: 19,
    y: 48,
  },
];
export function BodyRegions({
  selected,
  choose,
}: {
  selected: number;
  choose: (i: number) => void;
}) {
  return (
    <div className="regions">
      <div className="relative">
        <svg viewBox="0 0 148 264" aria-hidden="true" fill="none">
          <defs>
            <linearGradient id="anatomy">
              <stop stopColor="#8bbbec" />
              <stop offset=".45" stopColor="#e8f7ff" />
              <stop offset="1" stopColor="#90cbdf" />
            </linearGradient>
          </defs>
          <path
            fill="url(#anatomy)"
            stroke="#639bc7"
            d="M74 6C53 6 55 30 66 40L65 48 43 56Q37 58 35 76L28 104 18 142Q13 162 24 156L32 139 43 110 50 88 53 110 47 141 54 187 54 239 46 249Q44 258 64 253L70 198 69 178 74 151 79 178 78 198 84 253Q104 258 102 249L94 239 94 187 101 141 95 110 98 88 105 110 116 139 124 156Q135 162 130 142L120 104 113 76Q111 58 105 56L83 48 82 40C93 30 95 6 74 6Z"
          />
          <g stroke="#497ba9" strokeWidth="1.2" opacity=".65">
            <path d="M46 59L74 67 102 59M74 67V110M50 85Q61 94 74 88Q84 94 98 85M53 112Q74 128 95 112M49 133L74 147 99 133M57 180L64 182M84 182L91 180" />
            <path d="M64 23h5m10 0h5M69 33h10M44 68L35 109M104 68L113 109M60 154L63 177M88 154L85 177M60 195L61 228M88 195L87 228" />
          </g>
        </svg>
        {regions.map(({ x, y, name }, i) => (
          <button
            key={name}
            type="button"
            title={name}
            aria-label={"Filter by " + name}
            aria-pressed={selected === i}
            style={{ left: x + "%", top: y + "%" }}
            onClick={() => choose(i)}
          />
        ))}
      </div>
      <div>
        <p className="font-semibold mb-2">Filter by area</p>
        {regions.map(({ name }, i) => (
          <button
            key={name}
            type="button"
            aria-pressed={selected === i}
            onClick={() => choose(i)}
          >
            {name}
          </button>
        ))}
        <button
          type="button"
          aria-pressed={selected === -1}
          onClick={() => choose(-1)}
        >
          All symptoms
        </button>
      </div>
    </div>
  );
}
