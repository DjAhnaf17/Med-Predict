// Safe CLI helper to promote an existing user to ADMIN or create one from env vars.
// Usage:
//   node scripts/create-admin.mjs existing-user@example.com
//   ADMIN_EMAIL=admin@example.com ADMIN_PASSWORD='...' node scripts/create-admin.mjs

import bcrypt from "bcryptjs";
import { PrismaClient } from "@prisma/client";

const prisma = new PrismaClient();

async function main() {
  const argEmail = process.argv[2]?.trim().toLowerCase();
  const envEmail = process.env.ADMIN_EMAIL?.trim().toLowerCase();
  const envPassword = process.env.ADMIN_PASSWORD;
  const envName = process.env.ADMIN_NAME?.trim() || "Med-Predict Admin";

  if (argEmail) {
    const user = await prisma.user.findUnique({ where: { email: argEmail } });
    if (!user) {
      console.error(`No user found with email: ${argEmail}`);
      process.exitCode = 1;
      return;
    }
    await prisma.user.update({
      where: { email: argEmail },
      data: { role: "ADMIN" },
    });
    console.log(`Promoted ${argEmail} to ADMIN.`);
    return;
  }

  if (!envEmail || !envPassword) {
    console.log(
      "Usage:\n  node scripts/create-admin.mjs <existing-email>\n  ADMIN_EMAIL=<email> ADMIN_PASSWORD=<password> node scripts/create-admin.mjs"
    );
    process.exitCode = 1;
    return;
  }

  const passwordHash = await bcrypt.hash(envPassword, 12);
  await prisma.user.upsert({
    where: { email: envEmail },
    create: {
      email: envEmail,
      fullName: envName,
      passwordHash,
      role: "ADMIN",
      consentAt: new Date(),
      patientProfile: { create: {} },
    },
    update: { role: "ADMIN", passwordHash },
  });
  console.log(`Admin account ready for ${envEmail}.`);
}

main()
  .catch((err) => {
    console.error(err);
    process.exitCode = 1;
  })
  .finally(() => prisma.$disconnect());
