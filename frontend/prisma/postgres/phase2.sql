-- CreateTable
CREATE TABLE "VideoVisit" (
    "id" TEXT NOT NULL,
    "visitId" TEXT NOT NULL,
    "startedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "expiresAt" TIMESTAMP(3) NOT NULL,
    "endedAt" TIMESTAMP(3),
    "offer" TEXT,
    "answer" TEXT,

    CONSTRAINT "VideoVisit_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "ClinicalRevision" (
    "visitId" TEXT NOT NULL,
    "authorId" TEXT NOT NULL,
    "version" INTEGER NOT NULL,
    "text" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "ClinicalRevision_pkey" PRIMARY KEY ("visitId","version")
);

-- CreateTable
CREATE TABLE "Prescription" (
    "visitId" TEXT NOT NULL,
    "code" TEXT NOT NULL,
    "approvedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "approvedBy" TEXT NOT NULL,
    "document" JSONB NOT NULL,

    CONSTRAINT "Prescription_pkey" PRIMARY KEY ("visitId")
);

-- CreateIndex
CREATE INDEX "VideoVisit_visitId_startedAt_idx" ON "VideoVisit"("visitId", "startedAt");

-- CreateIndex
CREATE UNIQUE INDEX "Prescription_code_key" ON "Prescription"("code");

-- AddForeignKey
ALTER TABLE "VideoVisit" ADD CONSTRAINT "VideoVisit_visitId_fkey" FOREIGN KEY ("visitId") REFERENCES "Appointment"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ClinicalRevision" ADD CONSTRAINT "ClinicalRevision_visitId_fkey" FOREIGN KEY ("visitId") REFERENCES "Appointment"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "Prescription" ADD CONSTRAINT "Prescription_visitId_fkey" FOREIGN KEY ("visitId") REFERENCES "Appointment"("id") ON DELETE RESTRICT ON UPDATE CASCADE;

CREATE UNIQUE INDEX "one_open_call" ON "VideoVisit" ("visitId") WHERE "endedAt" IS NULL;
CREATE INDEX "expired_calls" ON "VideoVisit" ("expiresAt") WHERE "endedAt" IS NULL;
ALTER TABLE "VideoVisit" ENABLE ROW LEVEL SECURITY;
ALTER TABLE "ClinicalRevision" ENABLE ROW LEVEL SECURITY;
ALTER TABLE "Prescription" ENABLE ROW LEVEL SECURITY;
