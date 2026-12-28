import Image from "next/image";
import { Activity, CalendarDays, Video } from "lucide-react";

export function HeartArt({ doctor = false }: { doctor?: boolean }) {
  return (
    <div className="heart-art" aria-hidden="true">
      <div className="orbit" />
      <svg viewBox="0 0 620 120" fill="none">
        <path d="M0 67H60L69 59L79 74L93 17L105 97L118 55L130 67H479L488 58L502 74L518 17L531 99L544 54L557 67H620" />
      </svg>
      <Image
        alt=""
        src="/images/heart.webp"
        width={1050}
        height={1050}
        priority
        sizes="(max-width:800px) 76vw, 510px"
      />
      <span>
        {doctor ? (
          <>
            <CalendarDays size={22} />
            Appointments
          </>
        ) : (
          <>
            <Activity size={22} />
            Symptom check
          </>
        )}
      </span>
      <span>
        <Video size={22} />
        Video visits
      </span>
    </div>
  );
}
