// Run every few minutes from a trusted scheduler. No patient text in email.
import { PrismaClient } from "@prisma/client";
import nodemailer from "nodemailer";
const db = new PrismaClient();
try {
  const now = Date.now();
  await db.videoVisit.updateMany({where:{endedAt:null,expiresAt:{lte:new Date(now)}},data:{endedAt:new Date(now),offer:null,answer:null}});
  const visits = await db.appointment.findMany({
    where: {
      status: "ACCEPTED",
      doctor: { credential: { is: { status: "VERIFIED" } } },
      startsAt: { gt: new Date(now), lte: new Date(now + 86400000) },
    },
    select: { patientId: true, doctorId: true, id: true },
  });
  for (const v of visits)
    for (const userId of [v.patientId, v.doctorId]) {
      const user = await db.user.findUnique({
        where: { id: userId },
        select: { emailAlerts: true },
      });
      if (!user) continue;
      const dedupe = userId + ":reminder:" + v.id;
      await db.notice.upsert({
        where: { dedupe },
        create: {
          userId,
          visitId: v.id,
          dedupe,
          kind: "Appointment within 24 hours",
          retryAt: user.emailAlerts ? new Date() : null,
        },
        update: {},
      });
    }
  const env = process.env;
  if (env.SMTP_USER && env.SMTP_PASS) {
    const port = Number(env.SMTP_PORT || 465);
    const mail = nodemailer.createTransport({
      host: env.SMTP_HOST || "smtp.gmail.com",
      port,
      secure: port === 465,
      requireTLS: true,
      auth: { user: env.SMTP_USER, pass: env.SMTP_PASS },
    });
    const queue = await db.notice.findMany({
      where: {
        sentAt: null,
        retryAt: { lte: new Date() },
        attempts: { lt: 5 },
        readAt: null,
        user: { emailAlerts: true },
      },
      include: { user: { select: { email: true } } },
      take: 50,
      orderBy: { retryAt: "asc" },
    });
    for (const item of queue) {
      const { count } = await db.notice.updateMany({
        where: {
          id: item.id,
          attempts: item.attempts,
          sentAt: null,
          readAt: null,
          retryAt: { lte: new Date() },
          user: { emailAlerts: true },
        },
        data: {
          attempts: { increment: 1 },
          retryAt: new Date(Date.now() + 300000 * 2 ** item.attempts),
        },
      });
      if (!count) continue;
      try {
        await mail.sendMail({
          from: env.SMTP_FROM || env.SMTP_USER,
          to: item.user.email,
          subject: "Med-Predict account update",
          text: "Sign in to Med-Predict to review your latest update.",
          messageId: "<" + item.id + "@med-predict.local>",
        });
        await db.notice.update({
          where: { id: item.id },
          data: { sentAt: new Date(), retryAt: null },
        });
      } catch {
        console.error("Alert delivery failed");
      }
    }
  }
} finally {
  await db.$disconnect();
}
