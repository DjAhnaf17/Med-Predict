-- AlterTable
ALTER TABLE "User" ADD COLUMN     "emailAlerts" BOOLEAN NOT NULL DEFAULT false;

-- AlterTable
ALTER TABLE "Appointment" ADD COLUMN     "doctorTyping" TIMESTAMP(3),
ADD COLUMN     "duration" INTEGER NOT NULL DEFAULT 30,
ADD COLUMN     "patientTyping" TIMESTAMP(3);

-- CreateTable
CREATE TABLE "DoctorCredential" (
    "userId" TEXT NOT NULL,
    "registration" TEXT NOT NULL,
    "authority" TEXT NOT NULL,
    "evidence" TEXT NOT NULL,
    "status" TEXT NOT NULL DEFAULT 'PENDING',
    "reviewedBy" TEXT,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "DoctorCredential_pkey" PRIMARY KEY ("userId")
);

-- CreateTable
CREATE TABLE "DoctorSlot" (
    "id" TEXT NOT NULL,
    "doctorId" TEXT NOT NULL,
    "startsAt" TIMESTAMP(3) NOT NULL,
    "duration" INTEGER NOT NULL,

    CONSTRAINT "DoctorSlot_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "VisitMessage" (
    "id" TEXT NOT NULL,
    "visitId" TEXT NOT NULL,
    "senderId" TEXT NOT NULL,
    "clientId" TEXT NOT NULL,
    "text" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "readAt" TIMESTAMP(3),

    CONSTRAINT "VisitMessage_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "Notice" (
    "id" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "visitId" TEXT,
    "kind" TEXT NOT NULL,
    "dedupe" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "readAt" TIMESTAMP(3),
    "attempts" INTEGER NOT NULL DEFAULT 0,
    "retryAt" TIMESTAMP(3),
    "sentAt" TIMESTAMP(3),

    CONSTRAINT "Notice_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX "DoctorCredential_authority_registration_key" ON "DoctorCredential"("authority", "registration");

-- CreateIndex
CREATE UNIQUE INDEX "DoctorSlot_doctorId_startsAt_key" ON "DoctorSlot"("doctorId", "startsAt");

-- CreateIndex
CREATE INDEX "VisitMessage_visitId_createdAt_idx" ON "VisitMessage"("visitId", "createdAt");

-- CreateIndex
CREATE UNIQUE INDEX "VisitMessage_senderId_clientId_key" ON "VisitMessage"("senderId", "clientId");

-- CreateIndex
CREATE UNIQUE INDEX "Notice_dedupe_key" ON "Notice"("dedupe");

-- CreateIndex
CREATE INDEX "Notice_userId_createdAt_idx" ON "Notice"("userId", "createdAt");

-- CreateIndex
CREATE INDEX "Notice_retryAt_idx" ON "Notice"("retryAt");

-- AddForeignKey
ALTER TABLE "DoctorCredential" ADD CONSTRAINT "DoctorCredential_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "DoctorSlot" ADD CONSTRAINT "DoctorSlot_doctorId_fkey" FOREIGN KEY ("doctorId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "VisitMessage" ADD CONSTRAINT "VisitMessage_visitId_fkey" FOREIGN KEY ("visitId") REFERENCES "Appointment"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "Notice" ADD CONSTRAINT "Notice_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;


CREATE EXTENSION IF NOT EXISTS btree_gist;
ALTER TABLE "DoctorSlot" ADD CONSTRAINT "slot_minutes" CHECK ("duration" IN (15,30,45,60)),
  ADD CONSTRAINT "no_slot_overlap" EXCLUDE USING gist ("doctorId" WITH =,
  tsrange("startsAt", "startsAt" + "duration" * interval '1 minute', '[)') WITH &&);
ALTER TABLE "Appointment" ADD CONSTRAINT "visit_minutes" CHECK ("duration" IN (15,30,45,60)),
  ADD CONSTRAINT "doctor_conflict" EXCLUDE USING gist ("doctorId" WITH =,
  tsrange("startsAt", "startsAt" + "duration" * interval '1 minute', '[)') WITH &&)
  WHERE ("status" IN ('ACCEPTED','COMPLETED')),
  ADD CONSTRAINT "patient_conflict" EXCLUDE USING gist ("patientId" WITH =,
  tsrange("startsAt", "startsAt" + "duration" * interval '1 minute', '[)') WITH &&)
  WHERE ("status" IN ('PENDING','ACCEPTED','COMPLETED'));
ALTER TABLE "DoctorCredential" ENABLE ROW LEVEL SECURITY;
ALTER TABLE "DoctorSlot" ENABLE ROW LEVEL SECURITY;
ALTER TABLE "VisitMessage" ENABLE ROW LEVEL SECURITY;
ALTER TABLE "Notice" ENABLE ROW LEVEL SECURITY;

CREATE FUNCTION reset_doctor_review() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF OLD."role" = 'DOCTOR' AND (NEW."role" <> 'DOCTOR' OR
      NEW."fullName" IS DISTINCT FROM OLD."fullName" OR NEW."specialty" IS DISTINCT FROM OLD."specialty") THEN
    UPDATE "DoctorCredential" SET "status"='REVOKED', "reviewedBy"=NULL,
      "updatedAt"=CURRENT_TIMESTAMP WHERE "userId"=OLD.id;
  END IF;
  RETURN NEW;
END;
$$;
CREATE TRIGGER doctor_identity_change AFTER UPDATE ON "User"
FOR EACH ROW EXECUTE FUNCTION reset_doctor_review();
