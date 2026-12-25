// Operator-only bootstrap for an independently verified, dedicated account.
import { PrismaClient } from "@prisma/client";
const db = new PrismaClient();
const email = process.argv[2]?.trim().toLowerCase();
const specialty = process.argv[3]?.trim();
try {
  if (!email || !specialty || specialty.length < 2 || specialty.length > 80) {
    throw new Error('Usage: node scripts/approve-doctor.mjs <registered-email> "<verified specialty>"');
  }
  const user = await db.user.findUnique({where: {email}, select: {id: true, role: true}});
  if (user?.role !== "PATIENT") throw new Error("Expected a dedicated, registered patient account.");
  await db.$transaction(async tx => {
    const updated = await tx.user.updateMany({
      where: {id: user.id, role: "PATIENT", symptomChecks: {none: {}}, visits: {none: {}}},
      data: {role: "DOCTOR", specialty},
    });
    if (!updated.count) throw new Error("Register a separate account without patient activity.");
    await tx.session.deleteMany({where: {userId: user.id}});
  });
  console.log("Doctor approved. Sign in again at /doctor/login.");
} finally {
  await db.$disconnect();
}
