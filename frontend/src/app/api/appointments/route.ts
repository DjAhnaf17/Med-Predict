import {canPractice,verified,notify} from "@/lib/care";
import { Prisma } from "@prisma/client";
import { z } from "zod";
import { getCareActor } from "@/lib/auth";
import { prisma } from "@/lib/prisma";
import { checkRateLimit } from "@/lib/rate-limit";

const id = z.string().min(1).max(80);
const booking = z.object({
  doctorId: id, slotId:id.optional(), startsAt: z.iso.datetime(), reportId: id.nullable().default(null),
  consent: z.boolean().default(false),
}).strict();
const change = z.discriminatedUnion("action", [
  z.object({id, action: z.literal("accept")}),
  z.object({id, action: z.literal("decline")}),
  z.object({id, action: z.literal("cancel")}),
  z.object({id, action: z.literal("share"), reportId: id, consent: z.literal(true)}),
  z.object({id, action: z.literal("recommend"), recommendation: z.string().trim().min(1).max(4000)}),
]);
const error = (error: string, status = 400) => Response.json({error}, {status});
const unavailable = () => error("This appointment is unavailable or has changed. Refresh and try again.", 409);
function failed(e: unknown) {
  if(e instanceof Error && /patient_conflict|doctor_conflict|23P01/.test(e.message)) return unavailable();
  if (e instanceof Prisma.PrismaClientKnownRequestError && ["P2002","P2004","P2034"].includes(e.code))
    return error("This time is already booked. Choose a different time.", 409);
  return error("Unable to update appointments. Please try again.", 503);
}

async function directory() {
  const doctors = await prisma.user.findMany({
    where: verified, orderBy: {fullName: "asc"},
    select: {id: true, fullName: true, specialty: true},
  });
  return doctors.map(d=>({...d,illustrated:d.id===process.env.DOCTOR_AVATAR_ID}));
}

export async function GET(request:Request) {
  const user = await getCareActor();
  if (!user) return error("Please sign in.", 401);
  const doctor = user.role === "DOCTOR";
  if (!doctor && user.role !== "PATIENT") return error("Patient or doctor account required.", 403);
  if (!doctor && new URL(request.url).searchParams.get("directory") === "1")
    return Response.json({doctors:await directory()}, {headers:{"Cache-Control":"private, no-store"}});
  const approved = !doctor || await canPractice(user.id);
  const visits = !approved ? [] : await prisma.appointment.findMany({
    where: doctor ? {doctorId: user.id} : {patientId: user.id},
    orderBy: {startsAt: "asc"},
    select: {
      id: true, startsAt: true, status: true, duration:true, recommendation: true, patientId: true,
      doctor: {select: {fullName: true, specialty: true}}, patient: {select: {fullName: true}},
      report: {select: {userId: true, symptoms: true, notes: true, severity: true, createdAt: true,
                        topCondition: true, predictions: true, isEmergency: true}},
    },
  });
  // Group only visits already returned to this clinician. Never join on names.
  const visitKeys=new Map<string,string>();
  if(doctor)for(const v of visits)visitKeys.set(v.patientId,v.id);
  const appointments = visits.map(({patientId, report, ...visit}) => ({
    ...visit,
    ...(doctor?{patientGroup:visitKeys.get(patientId)}:{}),
    report: report && report.userId === patientId && !["CANCELLED", "DECLINED"].includes(visit.status)
      ? {symptoms: JSON.parse(report.symptoms), notes: report.notes, severity: report.severity,
         createdAt: report.createdAt, topCondition: report.topCondition,
         predictions: JSON.parse(report.predictions), isEmergency: report.isEmergency}
      : null,
  }));
  return Response.json({appointments, doctors:doctor || new URL(request.url).searchParams.get("summary")==="1" ? [] : await directory(),approved}, {headers: {"Cache-Control": "private, no-store"}});
}

export async function POST(request: Request) {
  const user = await getCareActor();
  if (!user || user.role !== "PATIENT") return error("Patient sign-in required.", 403);
  if (!request.headers.get("content-type")?.startsWith("application/json")) return error("Expected JSON.", 415);
  const parsed = booking.safeParse(await request.json().catch(() => null));
  if (!parsed.success) return error("Select a doctor and appointment time.");
  const {doctorId, reportId, consent} = parsed.data;
  const startsAt = new Date(parsed.data.startsAt);
  if (startsAt.getTime() <= Date.now() || startsAt.getTime() % 900000 !== 0)
    return error("Choose a published slot.");
  if (reportId && !consent) return error("Confirm sharing the selected report.");
  if (!checkRateLimit("visits:" + user.id, 15, 60000).allowed) return error("Please wait before requesting again.", 429);
  try {
    return await prisma.$transaction(async tx => {
      if (!await canPractice(doctorId,tx))
        return error("Choose an available doctor.");
      const slot=await tx.doctorSlot.findUnique({where:{doctorId_startsAt:{doctorId,startsAt}}});
      if(!slot || (parsed.data.slotId && parsed.data.slotId !== slot.id))return unavailable();
      if (reportId && !await tx.symptomCheck.count({where: {id: reportId, userId: user.id}}))
        return error("Report unavailable.", 404);
      if (await tx.appointment.count({where: {doctorId, startsAt, status: {in: ["ACCEPTED", "COMPLETED"]}}}))
        return unavailable();
      const visit = await tx.appointment.create({data: {patientId: user.id, doctorId, startsAt, reportId,duration:slot.duration}});
      await notify(tx,doctorId,"New appointment request",visit.id,visit.id);
      return Response.json({id: visit.id}, {status: 201});
    },{isolationLevel:"Serializable"});
  } catch (e) { return failed(e); }
}

export async function PATCH(request: Request) {
  const user = await getCareActor();
  if (!user) return error("Please sign in.", 401);
  if (!request.headers.get("content-type")?.startsWith("application/json")) return error("Expected JSON.", 415);
  const parsed = change.safeParse(await request.json().catch(() => null));
  if (!parsed.success) return error("Check the requested action and required fields.");
  const input = parsed.data;
  const patient = input.action === "cancel" || input.action === "share";
  if (user.role !== (patient ? "PATIENT" : "DOCTOR")) return error("Action unavailable.", 403);
  try {
    return await prisma.$transaction(async tx => {
      const where = {id: input.id, ...(patient ? {patientId: user.id} : {doctorId: user.id})};
      const visit = await tx.appointment.findFirst({where});
      if (!visit) return error("Appointment unavailable.", 404);
      if(input.action!=="cancel" && !await canPractice(visit.doctorId,tx))return error("Verified doctor required.",403);
      let update: Prisma.AppointmentUncheckedUpdateManyInput;
      switch (input.action) {
        case "share":
          if (!["PENDING", "ACCEPTED"].includes(visit.status) || visit.reportId) return unavailable();
          if (!await tx.symptomCheck.count({where: {id: input.reportId, userId: user.id}}))
            return error("Report unavailable.", 404);
          update = {reportId: input.reportId};
          break;
        case "cancel":
          if(await tx.prescription.findUnique({where:{visitId:visit.id},select:{visitId:true}}))return error("This visit already has an issued prescription. Contact your doctor.",409);
          if (!["PENDING", "ACCEPTED"].includes(visit.status)) return unavailable();
          update = {status: "CANCELLED", reportId: null};
          break;
        case "decline":
          if (visit.status !== "PENDING") return unavailable();
          update = {status: "DECLINED", reportId: null};
          break;
        case "accept":
          if (visit.status !== "PENDING" || visit.startsAt.getTime() <= Date.now()) return unavailable();
          update = {status: "ACCEPTED"};
          break;
        case "recommend":
          if (visit.status !== "ACCEPTED") return unavailable();
          update = {status: "COMPLETED", recommendation: input.recommendation};
          break;
      }
      const changed = await tx.appointment.updateMany({where: {...where, status: visit.status}, data: update});
      if (!changed.count) return unavailable();
      if(input.action==="cancel"||input.action==="recommend"){
        await tx.videoVisit.updateMany({where:{visitId:visit.id,endedAt:null},data:{endedAt:new Date(),offer:null,answer:null}});
      }
      if (input.action === "accept") {
        const competing=await tx.appointment.findMany({where:{doctorId:user.id,startsAt:visit.startsAt,status:"PENDING"},select:{id:true,patientId:true,patient:{select:{emailAlerts:true}}}});
        if(competing.length)await tx.notice.createMany({data:competing.map(other=>({
          userId:other.patientId,visitId:other.id,kind:"Appointment declined",
          dedupe:other.patientId+":Appointment declined:"+other.id,
          retryAt:other.patient.emailAlerts?new Date():null
        })),skipDuplicates:true});
        await tx.appointment.updateMany({
          where: {doctorId: user.id, startsAt: visit.startsAt, status: "PENDING"},
          data: {status: "DECLINED", reportId: null},
        });
      }
      const label={share:"Report shared",accept:"Appointment accepted",cancel:"Appointment cancelled",decline:"Appointment declined",recommend:"Visit completed"}[input.action];
      await notify(tx,patient?visit.doctorId:visit.patientId,label,visit.id,visit.id);
      return Response.json({ok: true});
    },{isolationLevel:"Serializable"});
  } catch (e) { return failed(e); }
}
