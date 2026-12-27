import { verified } from "./care";
export function visitAccess(id: string, user: { role: string; id: string }) {
  return {
    id,
    doctor: verified,
    patient: { role: "PATIENT" },
    ...(user.role === "DOCTOR"
      ? { doctorId: user.id }
      : { patientId: user.id }),
  };
}
export function windowFor(start: Date, duration: number) {
  return {
    opens: +start - 10 * 60000,
    expires: +start + (duration + 15) * 60000,
  };
}
