-- AlterTable
ALTER TABLE "User" ADD COLUMN "specialty" TEXT;

-- CreateTable
CREATE TABLE "Appointment" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "patientId" TEXT NOT NULL,
    "doctorId" TEXT NOT NULL,
    "reportId" TEXT,
    "startsAt" DATETIME NOT NULL,
    "status" TEXT NOT NULL DEFAULT 'PENDING',
    "recommendation" TEXT,
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" DATETIME NOT NULL,
    CONSTRAINT "Appointment_patientId_fkey" FOREIGN KEY ("patientId") REFERENCES "User" ("id") ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT "Appointment_doctorId_fkey" FOREIGN KEY ("doctorId") REFERENCES "User" ("id") ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT "Appointment_reportId_fkey" FOREIGN KEY ("reportId") REFERENCES "SymptomCheck" ("id") ON DELETE SET NULL ON UPDATE CASCADE
);

-- CreateIndex
CREATE INDEX "Appointment_patientId_startsAt_idx" ON "Appointment"("patientId", "startsAt");

-- CreateIndex
CREATE INDEX "Appointment_doctorId_startsAt_idx" ON "Appointment"("doctorId", "startsAt");

-- A pending request does not reserve a doctor's calendar.
CREATE UNIQUE INDEX "Appointment_doctor_slot" ON "Appointment" ("doctorId","startsAt")
WHERE "status" IN ('ACCEPTED','COMPLETED');
CREATE UNIQUE INDEX "Appointment_patient_slot" ON "Appointment" ("patientId","startsAt")
WHERE "status" IN ('PENDING','ACCEPTED','COMPLETED');
